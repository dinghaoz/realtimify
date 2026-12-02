package realtimify

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// fragmentSink records the user-transcription fragments a turn reports.
type fragmentSink struct {
	fragments []string
	replaced  []string
}

func (s *fragmentSink) UserTranscription(_ context.Context, text string, _ bool) error {
	s.fragments = append(s.fragments, text)
	return nil
}
func (s *fragmentSink) UserTranscriptionReplace(_ context.Context, text string) error {
	s.replaced = append(s.replaced, text)
	return nil
}
func (s *fragmentSink) AssistantTranscription(context.Context, string) error { return nil }
func (s *fragmentSink) Audio(context.Context, []byte) error                  { return nil }
func (s *fragmentSink) ToolCall(context.Context, []FunctionCall) error       { return nil }
func (s *fragmentSink) Usage(context.Context, UsageMetadata) error           { return nil }
func (s *fragmentSink) TurnComplete(context.Context) error                   { return nil }

// TestReportTranscriptSendsFragmentsNotRewrites: a client can only append, so
// every report — including a revised hypothesis — has to reach it as the tail
// the client has not seen yet. Resending the whole line made the page replace
// the bubble and lose the words it had already shown.
func TestReportTranscriptSendsFragmentsNotRewrites(t *testing.T) {
	p := &Pipeline{}
	sink := &fragmentSink{}
	ctx := context.Background()
	turn := &asrTurn{}

	for _, text := range []string{"你好", "你好，今天", "你好，今天天气", "你好，今天天气怎么样？"} {
		require.NoError(t, p.reportTranscript(ctx, turn, sink, text))
	}
	require.Equal(t, []string{"你好", "，今天", "天气", "怎么样？"}, sink.fragments)

	// A correction cannot be appended, so the sink is asked to replace the
	// line instead of resending it as a fragment (which the page used to
	// append, duplicating the old words).
	sink.fragments, sink.replaced = nil, nil
	turn.spoken = ""
	require.NoError(t, p.reportTranscript(ctx, turn, sink, "今天天汽"))
	require.Equal(t, []string{"今天天汽"}, sink.fragments)
	require.NoError(t, p.reportTranscript(ctx, turn, sink, "今天天气怎么样？"))
	require.Equal(t, []string{"今天天汽"}, sink.fragments)
	require.Equal(t, []string{"今天天气怎么样？"}, sink.replaced)
}

// TestTruncatedFinalKeepsThePartialTheUserSaw: Volcengine's final pass may drop
// the first fragment; the turn keeps the fuller line instead of silently
// rewriting the user's message to its tail.
func TestTruncatedFinalKeepsThePartialTheUserSaw(t *testing.T) {
	asr := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: asr})
	sink := &fragmentSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1, 2}, sink))
	// The partial the caller already saw before the final pass truncates it.
	require.NoError(t, asr.session.partial("你好，今天天气怎么样？"))
	asr.session.final = "，今天天气怎么样？"
	text, err := p.CommitUserTurn(ctx, sink)
	require.NoError(t, err)
	require.Equal(t, "你好，今天天气怎么样？", text)
	// The client already showed the full line, so nothing is resent.
	require.Equal(t, []string{"你好，今天天气怎么样？"}, sink.fragments)
}

// replaceEngine reports a fragment and then a corrected line.
type replaceEngine struct{}

func (replaceEngine) PushAudio(context.Context, []byte, Sink) error { return nil }
func (replaceEngine) CommitUserTurn(_ context.Context, sink Sink) (string, error) {
	if err := sink.UserTranscription(context.Background(), "今天天汽", false); err != nil {
		return "", err
	}
	replacer, ok := sink.(TranscriptReplacer)
	if !ok {
		return "", errors.New("sink does not replace")
	}
	if err := replacer.UserTranscriptionReplace(context.Background(), "今天天气怎么样？"); err != nil {
		return "", err
	}
	return "今天天气怎么样？", nil
}
func (replaceEngine) Respond(context.Context, string, Sink) error                       { return nil }
func (replaceEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error { return nil }
func (replaceEngine) UpdateTools(context.Context, []Tool) error                         { return nil }
func (replaceEngine) Close() error                                                      { return nil }

// TestReplaceFrameCarriesTheFlag: the client can only tell a correction from
// a fragment by the replace bit, so it has to survive the wire.
func TestReplaceFrameCarriesTheFlag(t *testing.T) {
	c := dial(t, serverWithEngine(t, replaceEngine{}), "", nil)
	setupSession(t, c)
	speakUtterance(t, c)

	require.NoError(t, c.SetReadDeadline(time.Now().Add(3*time.Second)))
	var texts []string
	var replaces []bool
	for len(texts) < 2 {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.InputTranscription != nil {
			texts = append(texts, sc.InputTranscription.Text)
			replaces = append(replaces, sc.InputTranscription.Replace)
		}
	}
	require.Equal(t, []string{"今天天汽", "今天天气怎么样？"}, texts)
	require.Equal(t, []bool{false, true}, replaces)
}
