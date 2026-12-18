package realtimify

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"sync"
	"time"
	"unicode"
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
	asr   *asrTurn
}

// asrTurn is one utterance's recognition stream plus the part of its running
// transcript the client has already seen. The state belongs to the utterance,
// not the pipeline: an utterance can still be finalizing while the next one is
// already streaming, and the two must not overwrite each other's deltas.
type asrTurn struct {
	handle ASRSessionHandle
	spoken string
	// reportMu serializes transcript reports for this utterance and fences a
	// late partial off once the final line has been committed. Without it a
	// partial callback arriving after the final could replace the committed
	// line on the client or interleave an older delta behind the final.
	reportMu  sync.Mutex
	finalized bool
	// done is closed when the turn is committed, dropped, or the pipeline
	// closes, so the end-of-utterance watcher stops before it can report a
	// signal for a turn that is already over.
	done chan struct{}
	once sync.Once
}

func (t *asrTurn) finish() { t.once.Do(func() { close(t.done) }) }

// defaultMaxClauseRunes is the fallback cut cap for a run without a sentence
// stop. Sentence stops still cut immediately; this only bounds latency for
// unpunctuated text.
const defaultMaxClauseRunes = 200

// NewPipeline builds a pipeline from its configuration.
func NewPipeline(cfg Config) *Pipeline {
	if cfg.MaxClauseRunes <= 0 {
		// One clause is one TTS request, and the vendor ends each request with
		// sentence-final intonation. A cut mid-sentence (maxRunes reached
		// before a sentence stop) is therefore audible as a full stop, so the
		// cap has to be larger than a normal English sentence (~160 runes).
		cfg.MaxClauseRunes = defaultMaxClauseRunes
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
		turn := &asrTurn{done: make(chan struct{})}
		opts := p.cfg.ASROptions
		if bracketed, ok := sink.(ClientTurnSink); ok {
			// A client-bracketed turn is not the server's to end early, so the
			// recognizer must not endpoint on its own either: BytePlus stops
			// recognizing a stream after a definite result, which would drop
			// everything the caller says after a mid-sentence pause.
			opts.ClientBracketed = bracketed.ClientBracketedTurn()
		}
		session, err := p.cfg.ASR.Open(ctx, opts, func(text string) error {
			return p.reportTranscript(ctx, turn, sink, text)
		})
		if err != nil {
			p.asrMu.Unlock()
			return err
		}
		turn.handle = session
		p.asr = turn
		// A recognizer that decides the utterance is over on its own (BytePlus'
		// definite result) hands the turn back early. The watcher holds the sink
		// of the frame that opened the utterance, so the signal is bound to that
		// utterance and cannot close the next one.
		if ender, ok := session.(ASREndSignal); ok {
			go p.watchUtteranceEnd(ctx, turn, ender.Ended(), sink)
		}
	}
	turn := p.asr
	p.asrMu.Unlock()
	if err := turn.handle.Push(ctx, pcm16k); err != nil {
		// A stream that failed mid-utterance (vendor error, socket death) would
		// fail every later push too; drop it so the next frame recognizes into a
		// fresh stream instead of a dead one. If a commit already took the turn,
		// the commit owns it and will close it once; closing it here as well
		// would race the finalizer.
		p.asrMu.Lock()
		owned := p.asr == turn
		if owned {
			p.asr = nil
		}
		p.asrMu.Unlock()
		if owned {
			turn.finish()
			_ = turn.handle.Close()
		}
		return err
	}
	return nil
}

// CommitUserTurn ends the utterance and returns its final transcript.
//
// It may run on its own goroutine while the next utterance is already opening;
// it only touches the turn it took, so the next utterance's running transcript
// is never reset by a slow final.
func (p *Pipeline) CommitUserTurn(ctx context.Context, sink Sink) (string, error) {
	finalize := p.PrepareUserTurnCommit()
	if finalize == nil {
		return "", nil
	}
	return finalize(ctx, sink)
}

// PrepareUserTurnCommit detaches the open recognition stream before returning
// the finalizer, so a caller running that finalizer on another goroutine cannot
// let the next utterance's audio enter the stream being finalized.
func (p *Pipeline) PrepareUserTurnCommit() func(context.Context, Sink) (string, error) {
	p.asrMu.Lock()
	turn := p.asr
	p.asr = nil
	p.asrMu.Unlock()
	if turn == nil {
		return nil
	}
	return func(ctx context.Context, sink Sink) (string, error) {
		return p.commitUserTurn(ctx, turn, sink)
	}
}

func (p *Pipeline) commitUserTurn(ctx context.Context, turn *asrTurn, sink Sink) (string, error) {
	defer turn.finish()
	defer func() { _ = turn.handle.Close() }()

	text, finishErr := turn.handle.Finish(ctx)
	text = strings.TrimSpace(text)
	// Fence the final line and read the spoken fallback under the same report
	// lock. A late partial callback then lands either completely before this
	// final decision or is dropped by finalized, never between the fallback
	// snapshot and the committed line.
	turn.reportMu.Lock()
	defer turn.reportMu.Unlock()
	turn.finalized = true
	p.asrMu.Lock()
	previous := turn.spoken
	p.asrMu.Unlock()
	if finishErr != nil && text == "" {
		// The finalizer failed or ran out of time. What the caller already
		// heard is the best transcript available; answering it beats dropping
		// the turn as if nothing was said.
		if previous != "" {
			return previous, nil
		}
		return "", finishErr
	}
	// A recognizer's final pass may drop a leading fragment it already showed
	// as a partial (Volcengine does this when the utterance opens hot). The
	// caller already saw that text, so keep the fuller line rather than
	// silently rewriting the turn to its tail.
	if text == "" || (previous != "" && strings.HasSuffix(previous, text) && len(text) < len(previous)) {
		text = previous
	}
	var reportErr error
	if text != "" {
		reportErr = p.reportTranscriptLocked(ctx, turn, sink, text)
	}
	if reportErr != nil {
		// The final text is recognized even if the client-facing report could
		// not be delivered (usually the finalize deadline expired). Returning
		// it still lets the caller answer the turn the caller actually spoke.
		wrapped := reportErr
		if finishErr != nil {
			wrapped = errors.Join(finishErr, reportErr)
		}
		return text, wrapped
	}
	// A recognizer that produced a final line but still reported an error has
	// not completed cleanly: surface that to the caller instead of silently
	// discarding it once the text is non-empty.
	if finishErr != nil {
		return text, finishErr
	}
	return text, nil
}

// watchUtteranceEnd hands the recognizer's own end-of-utterance decision to the
// sink. It stops as soon as the turn is over, and re-checks ownership just
// before reporting: a commit may have taken the turn between the signal and
// this point. The sink still guards against a late signal itself (it belongs to
// one utterance), so the two together make a stale "end" harmless.
func (p *Pipeline) watchUtteranceEnd(ctx context.Context, turn *asrTurn, ended <-chan struct{}, sink Sink) {
	select {
	case <-ended:
	case <-turn.done:
		return
	case <-ctx.Done():
		return
	}
	p.asrMu.Lock()
	current := p.asr == turn
	p.asrMu.Unlock()
	if !current {
		return
	}
	if endSink, ok := sink.(UtteranceEndSink); ok {
		// Reporting only: the sink owns what to do with a signal for an
		// utterance it has already closed.
		_ = endSink.UserUtteranceEnded(ctx)
	}
}

// reportTranscript sends the part of a running transcript the client has not
// seen. Recognition text can be rewritten in the middle, not just extended; in
// that case the whole line is resent and the client's own accumulator wins.
func (p *Pipeline) reportTranscript(ctx context.Context, turn *asrTurn, sink Sink, text string) error {
	turn.reportMu.Lock()
	defer turn.reportMu.Unlock()
	if turn.finalized {
		return nil
	}
	return p.reportTranscriptLocked(ctx, turn, sink, text)
}

func (p *Pipeline) reportTranscriptLocked(ctx context.Context, turn *asrTurn, sink Sink, text string) error {
	p.asrMu.Lock()
	previous := turn.spoken
	if strings.HasPrefix(text, previous) {
		delta := text[len(previous):]
		turn.spoken = text
		p.asrMu.Unlock()
		if delta == "" {
			return nil
		}
		return sink.UserTranscription(ctx, delta, false)
	}
	// The recognizer revised a word it already reported; appending cannot
	// express that, so replace the line. Sinks without the capability get the
	// whole line through the normal channel.
	turn.spoken = text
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
	// The caller can speak again while a tool call is open (or while the client
	// executes it). Leaving the call unanswered puts an assistant message with
	// tool_calls directly before a user message, which every backend rejects as
	// malformed history, so the call is closed out as not executed.
	pending := p.pending
	p.pending = nil
	var results []FunctionResponse
	if len(pending) > 0 {
		results = unansweredToolResults(pending)
	}
	p.history = append(p.history, LLMMessage{Role: "user", Text: userText, ToolResults: results})
	history := append([]LLMMessage(nil), p.history...)
	tools := p.effectiveToolsLocked()
	instruction := p.cfg.LLMOptions.SystemInstruction
	p.mu.Unlock()

	req := LLMRequest{
		Model:             p.cfg.LLMOptions.Model,
		SystemInstruction: instruction,
		Tools:             tools,
		Temperature:       p.cfg.LLMOptions.Temperature,
		MaxOutputTokens:   p.cfg.LLMOptions.MaxOutputTokens,
	}
	if len(results) > 0 {
		// The call results and the caller's words are one history entry that
		// both backends render in order (tool messages, then the text).
		req.History = history
	} else {
		req.History = history[:len(history)-1]
		req.Prompt = userText
	}
	return p.generate(ctx, req, sink)
}

// ErrNoPendingToolCalls reports a tool response that answers no call: the
// caller already spoke (which closed the calls out as not executed) or the
// response is a duplicate.
var ErrNoPendingToolCalls = errors.New("realtimify: no tool call is waiting for a result")

// HasPendingToolCalls reports whether a function call emitted by this pipeline
// is still waiting for the client's results.
func (p *Pipeline) HasPendingToolCalls() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.pending) > 0
}

// ReportsPartials reports that a configured streaming recognizer reports words
// while the caller is still speaking, which is what lets the server confirm a
// barge-in by recognition instead of by energy.
func (p *Pipeline) ReportsPartials() bool {
	return p.cfg.ASR != nil
}

// SubmitToolResults resumes the turn after the client ran its functions.
func (p *Pipeline) SubmitToolResults(ctx context.Context, results []FunctionResponse, sink Sink) error {
	p.mu.Lock()
	if len(p.pending) == 0 {
		p.mu.Unlock()
		// No call is waiting: the caller already moved on (Respond closed the
		// calls out) or this is a duplicate response. Appending it would put
		// tool messages before any assistant tool_calls, which an
		// OpenAI-compatible backend rejects on every later request.
		return ErrNoPendingToolCalls
	}
	results = resolveToolResults(results, p.pending)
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

// resolveToolResults pairs the client's responses with the calls that are
// waiting for them, in call order.
//
// A protocol conversation needs exactly one response per call: an
// OpenAI-compatible backend rejects a tool message without a tool_call_id, and
// answers every later request with a 400 once a call is left unanswered. Gemini
// clients are not required to echo the id, so a response without one is matched
// by name — and consumed, so two parallel calls to the same function get
// distinct responses. A call the client skipped gets an explicit error result;
// a result that matches no call is dropped because it cannot be attached to
// anything.
func resolveToolResults(results []FunctionResponse, pending []FunctionCall) []FunctionResponse {
	if len(pending) == 0 {
		return results
	}
	out := make([]FunctionResponse, 0, len(pending))
	used := make([]bool, len(results))
	for _, call := range pending {
		matched := -1
		for i, result := range results {
			if used[i] {
				continue
			}
			if (result.ID != "" && result.ID == call.ID) ||
				(result.ID == "" && result.Name == call.Name) {
				matched = i
				break
			}
		}
		if matched < 0 {
			out = append(out, FunctionResponse{
				ID:       call.ID,
				Name:     call.Name,
				Response: json.RawMessage(`{"error":"tool did not return a result"}`),
			})
			continue
		}
		used[matched] = true
		result := results[matched]
		if result.ID == "" {
			result.ID = call.ID
		}
		if result.Name == "" {
			result.Name = call.Name
		}
		out = append(out, result)
	}
	return out
}

// unansweredToolResults closes out calls that will never run because the caller
// moved on. The model must see one response per call or the history is
// malformed for every later turn.
func unansweredToolResults(calls []FunctionCall) []FunctionResponse {
	out := make([]FunctionResponse, 0, len(calls))
	for _, call := range calls {
		out = append(out, FunctionResponse{
			ID:       call.ID,
			Name:     call.Name,
			Response: json.RawMessage(`{"error":"tool call was not executed"}`),
		})
	}
	return out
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

// Close releases the pipeline's resources: the open recognition stream and any
// stage that holds a connection (the TTS keeps a warm vendor socket). Stages in
// Config belong to the pipeline that wraps them.
func (p *Pipeline) Close() error {
	p.asrMu.Lock()
	turn := p.asr
	p.asr = nil
	p.asrMu.Unlock()
	var errs []error
	if turn != nil {
		turn.finish()
		errs = append(errs, turn.handle.Close())
	}
	if closer, ok := p.cfg.TTS.(io.Closer); ok {
		errs = append(errs, closer.Close())
	}
	return errors.Join(errs...)
}

func (p *Pipeline) generate(ctx context.Context, req LLMRequest, sink Sink) error {
	if p.cfg.LLM == nil {
		return errors.New("realtimify: pipeline has no LLM configured")
	}
	var buffered sentenceBuffer
	var spoken strings.Builder

	// Captions are emitted as soon as the clause is cut, while audio synthesis
	// runs on a bounded worker queue. That lets the LLM stream keep producing
	// the next clause while the vendor is still processing the previous one.
	// A mutex serializes the sink calls because the callback and the worker
	// now both write to the same sink.
	var sinkMu sync.Mutex
	transcribe := func(clause string) error {
		if clause == "" {
			return nil
		}
		// Keep the original whitespace in the caption stream: clauses are cut
		// between words and after punctuation, and trimming each one before
		// emitting it would concatenate them without the spaces ("NewYork",
		// "month.And"). Only the vendor TTS call gets the trimmed text.
		sinkMu.Lock()
		err := sink.AssistantTranscription(ctx, clause)
		sinkMu.Unlock()
		if err != nil {
			return err
		}
		spoken.WriteString(clause)
		return nil
	}

	const speechQueueSize = 16
	streamCtx, cancelStream := context.WithCancel(ctx)
	defer cancelStream()
	clauses := make(chan string, speechQueueSize)
	workerDone := make(chan struct{})
	var workerErr error
	go func() {
		defer close(workerDone)
		for {
			if err := ctx.Err(); err != nil {
				workerErr = err
				return
			}
			select {
			case <-ctx.Done():
				workerErr = ctx.Err()
				return
			case text, ok := <-clauses:
				if !ok {
					return
				}
				if err := ctx.Err(); err != nil {
					workerErr = err
					return
				}
				started := time.Now()
				var bytes int
				err := p.cfg.TTS.Speak(ctx, text, p.cfg.TTSOptions, func(pcm []byte) error {
					bytes += len(pcm)
					sinkMu.Lock()
					err := sink.Audio(ctx, pcm)
					sinkMu.Unlock()
					return err
				})
				tracef("speak %q bytes=%d err=%v in %s", text, bytes, err, time.Since(started).Round(time.Millisecond))
				if err != nil {
					workerErr = err
					cancelStream()
					return
				}
			}
		}
	}()
	enqueue := func(text string) error {
		select {
		case clauses <- text:
			return nil
		case <-workerDone:
			if workerErr != nil {
				return workerErr
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			return errors.New("realtimify: speech worker stopped before the reply ended")
		}
	}
	emit := func(clause string) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := transcribe(clause); err != nil {
			return err
		}
		text := strings.TrimSpace(clause)
		if text == "" || p.cfg.TTS == nil {
			return nil
		}
		return enqueue(text)
	}

	res, err := p.cfg.LLM.Stream(streamCtx, req, func(fragment string) error {
		for _, clause := range buffered.push(fragment, p.cfg.MaxClauseRunes) {
			if err := emit(clause); err != nil {
				return err
			}
		}
		return nil
	})
	if err == nil {
		if rest := buffered.flush(); rest != "" {
			err = emit(rest)
		}
	}
	close(clauses)
	<-workerDone
	if workerErr != nil {
		err = workerErr
	}
	if err != nil {
		// Whatever reached the caller is part of the conversation, even when
		// the vendor failed mid-turn. Dropping it leaves two user messages in a
		// row and makes every later request malformed.
		p.recordAssistant(spoken.String(), nil)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return err
	}

	// Record the assistant's words as history. With tool calls the text is
	// usually empty and the calls themselves are the model turn.
	p.recordAssistant(res.Text, res.ToolCalls)
	p.mu.Lock()
	p.pending = res.ToolCalls
	p.mu.Unlock()
	if len(res.ToolCalls) > 0 {
		if err := sink.ToolCall(ctx, res.ToolCalls); err != nil {
			// The client never received the call, so leaving it pending would
			// make the next request wait for a result that cannot arrive, and
			// leaving the assistant's tool_calls in history without results
			// makes every later request malformed. Keep any text already
			// spoken, drop the unsent calls.
			p.discardAssistantToolCalls(res.ToolCalls)
			return err
		}
		// The tool-call step is a model generation too; its continuation runs
		// another LLM call with its own usage.
		return sink.Usage(ctx, res.Usage)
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

// discardAssistantToolCalls rolls back the pending calls and the tool_calls
// recorded for them when the client-facing ToolCall frame could not be sent.
func (p *Pipeline) discardAssistantToolCalls(calls []FunctionCall) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pending = nil
	if n := len(p.history); n > 0 {
		last := &p.history[n-1]
		if last.Role == "assistant" && sameToolCalls(last.ToolCalls, calls) {
			last.ToolCalls = nil
			if last.Text == "" {
				p.history = p.history[:n-1]
			}
		}
	}
}

func sameToolCalls(a, b []FunctionCall) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].ID != b[i].ID || a[i].Name != b[i].Name {
			return false
		}
	}
	return true
}

// sentenceBuffer turns a token stream into clauses that are worth a TTS call.
// A sentence stop ends a clause; a long run without one is cut at the last
// word boundary so speech starts early.
type sentenceBuffer struct {
	b strings.Builder
}

var hardStops = map[rune]bool{
	'。': true, '！': true, '？': true, '；': true, '…': true,
	'.': true, '!': true, '?': true, ';': true, '\n': true,
}

// softStops do not end a clause: the vendor synthesizes each TTS call as a
// complete utterance, so cutting at a comma/colon drops the sentence-final
// intonation in the middle of the sentence and the listener hears a full stop.
// They are only remembered as a fallback cut point when maxRunes is reached.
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
		out = append(out, text[:cut])
		b.b.Reset()
		b.b.WriteString(text[cut:])
	}
}

// flush returns whatever is left.
func (b *sentenceBuffer) flush() string {
	rest := b.b.String()
	b.b.Reset()
	return rest
}

// clauseEnd returns the byte offset just past the clause boundary, or 0 when
// the buffer has no complete clause yet.
func clauseEnd(text string, maxRunes int) int {
	runes := 0
	lastSoft := 0
	lastSpace := 0
	for i, r := range text {
		runes++
		end := i + utf8.RuneLen(r)
		if hardStops[r] {
			return end
		}
		if softStops[r] {
			lastSoft = end
		}
		if unicode.IsSpace(r) && r != '\n' {
			lastSpace = end
		}
		if runes >= maxRunes {
			if lastSoft > lastSpace {
				return lastSoft
			}
			if lastSpace > 0 {
				return lastSpace
			}
			return end
		}
	}
	return 0
}
