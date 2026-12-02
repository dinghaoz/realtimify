package realtimify

import (
	"context"
	"errors"
	"strings"
	"sync"
	"time"
	"unicode/utf8"
)

// Pipeline is the real backend behind the protocol: streaming ASR for the user
// side, a text LLM for the reply, streaming TTS for the voice.
//
// It is deliberately provider-agnostic — the three stages are interfaces — so a
// vendor can be swapped without touching the protocol server.
type Pipeline struct {
	cfg Config

	mu      sync.Mutex
	history []LLMMessage
	tools   []Tool
	// toolsSet records that UpdateTools replaced the configured Tools.
	toolsSet bool
	pending  []FunctionCall // tool calls awaiting client results

	asrMu sync.Mutex
	asr   ASRSessionHandle
	// spoken is the transcript already reported to the client, so running
	// transcripts are turned into deltas.
	spoken string
}

// NewPipeline builds a pipeline from its configuration.
func NewPipeline(cfg Config) *Pipeline {
	if cfg.MaxClauseRunes <= 0 {
		cfg.MaxClauseRunes = 40
	}
	return &Pipeline{cfg: cfg}
}

// PushAudio starts a recognition stream on the first frame of an utterance and
// forwards microphone audio into it. Partials are reported as transcript
// deltas, matching the Live API's input transcription fragments.
func (p *Pipeline) PushAudio(ctx context.Context, pcm16k []byte, sink Sink) error {
	if len(pcm16k) == 0 {
		return nil
	}
	p.asrMu.Lock()
	if p.asr == nil {
		if p.cfg.ASR == nil {
			p.asrMu.Unlock()
			return errors.New("realtimify: pipeline has no ASR configured")
		}
		session, err := p.cfg.ASR.Open(ctx, p.cfg.ASROptions, func(text string) error {
			return p.reportTranscript(ctx, sink, text)
		})
		if err != nil {
			p.asrMu.Unlock()
			return err
		}
		p.asr = session
		p.spoken = ""
	}
	session := p.asr
	p.asrMu.Unlock()
	if err := session.Push(ctx, pcm16k); err != nil {
		// A stream that failed mid-utterance (vendor error, socket death) would
		// fail every later push too; drop it so the next frame recognizes into a
		// fresh stream instead of a dead one.
		p.asrMu.Lock()
		if p.asr == session {
			p.asr = nil
		}
		p.asrMu.Unlock()
		_ = session.Close()
		return err
	}
	return nil
}

// CommitUserTurn ends the utterance and returns its final transcript.
func (p *Pipeline) CommitUserTurn(ctx context.Context, sink Sink) (string, error) {
	p.asrMu.Lock()
	session := p.asr
	p.asr = nil
	p.asrMu.Unlock()
	if session == nil {
		return "", nil
	}
	defer func() { _ = session.Close() }()

	text, err := session.Finish(ctx)
	text = strings.TrimSpace(text)
	if err != nil && text == "" {
		return "", err
	}
	// A recognizer's final pass may drop a leading fragment it already showed
	// as a partial (Volcengine does this when the utterance opens hot). The
	// caller already saw that text, so keep the fuller line rather than
	// silently rewriting the turn to its tail.
	p.asrMu.Lock()
	previous := p.spoken
	p.asrMu.Unlock()
	if text == "" || (previous != "" && strings.HasSuffix(previous, text) && len(text) < len(previous)) {
		text = previous
	}
	if text != "" {
		if err := p.reportTranscript(ctx, sink, text); err != nil {
			return "", err
		}
	}
	p.asrMu.Lock()
	p.spoken = ""
	p.asrMu.Unlock()
	return text, nil
}

// reportTranscript sends the part of a running transcript the client has not
// seen. Recognition text can be rewritten in the middle, not just extended; in
// that case the whole line is resent and the client's own accumulator wins.
func (p *Pipeline) reportTranscript(ctx context.Context, sink Sink, text string) error {
	p.asrMu.Lock()
	previous := p.spoken
	if strings.HasPrefix(text, previous) {
		delta := text[len(previous):]
		p.spoken = text
		p.asrMu.Unlock()
		if delta == "" {
			return nil
		}
		return sink.UserTranscription(ctx, delta, false)
	}
	// The recognizer revised a word it already reported; appending cannot
	// express that, so replace the line. Sinks without the capability get the
	// whole line through the normal channel.
	p.spoken = text
	p.asrMu.Unlock()
	if replacer, ok := sink.(TranscriptReplacer); ok {
		return replacer.UserTranscriptionReplace(ctx, text)
	}
	return sink.UserTranscription(ctx, text, false)
}

// Respond produces one assistant turn: text LLM → sentence split → TTS.
// Audio is emitted clause by clause, so the first sound does not wait for the
// whole reply.
func (p *Pipeline) Respond(ctx context.Context, userText string, sink Sink) error {
	p.mu.Lock()
	p.history = append(p.history, LLMMessage{Role: "user", Text: userText})
	history := append([]LLMMessage(nil), p.history...)
	tools := p.effectiveToolsLocked()
	instruction := p.cfg.LLMOptions.SystemInstruction
	p.mu.Unlock()

	return p.generate(ctx, LLMRequest{
		Model:             p.cfg.LLMOptions.Model,
		SystemInstruction: instruction,
		History:           history[:len(history)-1],
		Prompt:            userText,
		Tools:             tools,
		Temperature:       p.cfg.LLMOptions.Temperature,
		MaxOutputTokens:   p.cfg.LLMOptions.MaxOutputTokens,
	}, sink)
}

// SubmitToolResults resumes the turn after the client ran its functions.
func (p *Pipeline) SubmitToolResults(ctx context.Context, results []FunctionResponse, sink Sink) error {
	p.mu.Lock()
	results = fillToolResultIDs(results, p.pending)
	p.history = append(p.history, LLMMessage{Role: "user", ToolResults: results})
	history := append([]LLMMessage(nil), p.history...)
	tools := p.effectiveToolsLocked()
	instruction := p.cfg.LLMOptions.SystemInstruction
	p.pending = nil
	p.mu.Unlock()

	// The function results are the last history entry; there is no new prompt.
	return p.generate(ctx, LLMRequest{
		Model:             p.cfg.LLMOptions.Model,
		SystemInstruction: instruction,
		History:           history,
		Tools:             tools,
		Temperature:       p.cfg.LLMOptions.Temperature,
		MaxOutputTokens:   p.cfg.LLMOptions.MaxOutputTokens,
	}, sink)
}

// fillToolResultIDs gives each result without an id the id of the pending call
// it answers. Gemini clients are not required to echo the call id, while an
// OpenAI-compatible backend rejects a tool message that has no tool_call_id —
// so without this every function turn through those backends fails.
func fillToolResultIDs(results []FunctionResponse, pending []FunctionCall) []FunctionResponse {
	if len(pending) == 0 {
		return results
	}
	missing := false
	for _, result := range results {
		if result.ID == "" {
			missing = true
			break
		}
	}
	if !missing {
		return results
	}
	filled := make([]FunctionResponse, len(results))
	copy(filled, results)
	for i := range filled {
		if filled[i].ID != "" {
			continue
		}
		for _, call := range pending {
			if call.Name == filled[i].Name {
				filled[i].ID = call.ID
				break
			}
		}
	}
	return filled
}

// UpdateTools swaps the function set for later turns.
func (p *Pipeline) UpdateTools(_ context.Context, tools []Tool) error {
	p.mu.Lock()
	p.tools = tools
	p.toolsSet = true
	p.mu.Unlock()
	return nil
}

// UpdateSystemInstruction replaces the instruction used by later turns.
func (p *Pipeline) UpdateSystemInstruction(_ context.Context, instruction string) error {
	p.mu.Lock()
	p.cfg.LLMOptions.SystemInstruction = instruction
	p.mu.Unlock()
	return nil
}

// effectiveToolsLocked returns the tool set for the next request. A mid-session
// UpdateTools wins over the construction-time Tools field.
func (p *Pipeline) effectiveToolsLocked() []Tool {
	if p.toolsSet {
		return append([]Tool(nil), p.tools...)
	}
	return append([]Tool(nil), p.cfg.Tools...)
}

// Close releases the open recognition stream, if any.
func (p *Pipeline) Close() error {
	p.asrMu.Lock()
	session := p.asr
	p.asr = nil
	p.asrMu.Unlock()
	if session != nil {
		return session.Close()
	}
	return nil
}

func (p *Pipeline) generate(ctx context.Context, req LLMRequest, sink Sink) error {
	if p.cfg.LLM == nil {
		return errors.New("realtimify: pipeline has no LLM configured")
	}
	var buffered sentenceBuffer
	var spoken strings.Builder

	speak := func(clause string) error {
		clause = strings.TrimSpace(clause)
		if clause == "" {
			return nil
		}
		if err := sink.AssistantTranscription(ctx, clause); err != nil {
			return err
		}
		spoken.WriteString(clause)
		if p.cfg.TTS == nil {
			return nil
		}
		started := time.Now()
		var bytes int
		err := p.cfg.TTS.Speak(ctx, clause, p.cfg.TTSOptions, func(pcm []byte) error {
			bytes += len(pcm)
			return sink.Audio(ctx, pcm)
		})
		tracef("speak %q bytes=%d err=%v in %s", clause, bytes, err, time.Since(started).Round(time.Millisecond))
		return err
	}

	res, err := p.cfg.LLM.Stream(ctx, req, func(fragment string) error {
		for _, clause := range buffered.push(fragment, p.cfg.MaxClauseRunes) {
			if err := speak(clause); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		if ctx.Err() != nil {
			// A barged-in turn still has to be recorded. Without it the next
			// request carries two consecutive user messages, and the model
			// answers the abandoned one first — the caller hears the sentence
			// it just interrupted again, and its real question comes a minute
			// later.
			p.recordAssistant(spoken.String(), nil)
			return ctx.Err()
		}
		return err
	}
	if rest := buffered.flush(); rest != "" {
		if err := speak(rest); err != nil {
			if ctx.Err() != nil {
				p.recordAssistant(spoken.String(), nil)
				return ctx.Err()
			}
			return err
		}
	}

	// Record the assistant's words as history. With tool calls the text is
	// usually empty and the calls themselves are the model turn.
	p.recordAssistant(res.Text, res.ToolCalls)
	p.mu.Lock()
	p.pending = res.ToolCalls
	p.mu.Unlock()

	if len(res.ToolCalls) > 0 {
		return sink.ToolCall(ctx, res.ToolCalls)
	}
	if err := sink.Usage(ctx, res.Usage); err != nil {
		return err
	}
	return sink.TurnComplete(ctx)
}

// recordAssistant appends the assistant side of a turn. An empty reply is not
// recorded: nothing was said, so the user's message stays the newest one and
// the model answers it along with the next.
func (p *Pipeline) recordAssistant(text string, calls []FunctionCall) {
	if text == "" && len(calls) == 0 {
		return
	}
	p.mu.Lock()
	p.history = append(p.history, LLMMessage{Role: "assistant", Text: text, ToolCalls: calls})
	p.mu.Unlock()
}

// sentenceBuffer turns a token stream into clauses that are worth a TTS call.
// Punctuation ends a clause; a long run without punctuation is cut at the last
// word boundary so speech starts early.
type sentenceBuffer struct {
	b strings.Builder
}

var hardStops = map[rune]bool{
	'。': true, '！': true, '？': true, '；': true, '…': true,
	'.': true, '!': true, '?': true, ';': true, '\n': true,
}

var softStops = map[rune]bool{'，': true, ',': true, '、': true, '：': true, ':': true}

// push appends a fragment and returns every clause completed by it.
func (b *sentenceBuffer) push(fragment string, maxRunes int) []string {
	b.b.WriteString(fragment)
	var out []string
	for {
		text := b.b.String()
		cut := clauseEnd(text, maxRunes)
		if cut <= 0 {
			return out
		}
		out = append(out, strings.TrimSpace(text[:cut]))
		b.b.Reset()
		b.b.WriteString(text[cut:])
	}
}

// flush returns whatever is left.
func (b *sentenceBuffer) flush() string {
	rest := strings.TrimSpace(b.b.String())
	b.b.Reset()
	return rest
}

// clauseEnd returns the byte offset just past the clause boundary, or 0 when
// the buffer has no complete clause yet.
func clauseEnd(text string, maxRunes int) int {
	runes := 0
	lastSoft := 0
	for i, r := range text {
		runes++
		end := i + utf8.RuneLen(r)
		if hardStops[r] {
			return end
		}
		if softStops[r] {
			if runes >= 8 {
				return end
			}
			lastSoft = end
		}
		if runes >= maxRunes {
			if lastSoft > 0 {
				return lastSoft
			}
			return end
		}
	}
	return 0
}
