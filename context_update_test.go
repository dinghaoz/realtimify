package realtimify

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// TestSendUnlessDropsFramesOfACancelledTurn: the liveness check lives inside
// the write lock, so a turn cancelled while it waited for another writer cannot
// push audio out behind "interrupted". With no connection on the session, a
// frame that got past the check would panic — returning the context error
// proves it stopped before the write.
func TestSendUnlessDropsFramesOfACancelledTurn(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	s := &session{}
	err := s.sendUnless(ctx, ServerEvent{ServerContent: &ServerContent{TurnComplete: true}})
	require.ErrorIs(t, err, context.Canceled)
}

// contextEngine records the mid-session updates the server applies.
type contextEngine struct {
	mu          sync.Mutex
	instruction string
	toolsUpdate bool
}

func (e *contextEngine) PushAudio(context.Context, []byte, Sink) error { return nil }
func (e *contextEngine) CommitUserTurn(context.Context, Sink) (string, error) {
	return "你好", nil
}
func (e *contextEngine) Respond(_ context.Context, _ string, sink Sink) error {
	return sink.TurnComplete(context.Background())
}
func (e *contextEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *contextEngine) UpdateTools(context.Context, []Tool) error {
	e.mu.Lock()
	e.toolsUpdate = true
	e.mu.Unlock()
	return nil
}
func (e *contextEngine) UpdateSystemInstruction(_ context.Context, instruction string) error {
	e.mu.Lock()
	e.instruction = instruction
	e.mu.Unlock()
	return nil
}
func (e *contextEngine) Close() error { return nil }

func (e *contextEngine) state() (string, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.instruction, e.toolsUpdate
}

// TestContextUpdateAppliesASystemInstructionWithoutTools: a frame that only
// carries an instruction used to be dropped because tools were nil, while the
// client believed the swap had taken effect.
func TestContextUpdateAppliesASystemInstructionWithoutTools(t *testing.T) {
	eng := &contextEngine{}
	c := dial(t, serverWithEngine(t, eng), "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{ContextUpdate: &ContextUpdate{
		SystemInstruction: &Content{Parts: []Part{{Text: "be terse"}}},
	}}))

	require.Eventually(t, func() bool {
		instruction, _ := eng.state()
		return instruction == "be terse"
	}, 2*time.Second, 10*time.Millisecond, "the instruction must reach the engine")

	instruction, toolsUpdate := eng.state()
	require.Equal(t, "be terse", instruction)
	require.False(t, toolsUpdate, "no tools were sent, so the tool set must not be touched")
}

// TestPipelineSystemInstructionUpdate: the pipeline applies the new instruction
// to later turns only.
func TestPipelineSystemInstructionUpdate(t *testing.T) {
	llm := &fakeLLM{fragments: []string{"好的。"}}
	p := NewPipeline(Config{LLM: llm, LLMOptions: LLMOptions{SystemInstruction: "old"}})
	sink := &recordingSink{}
	ctx := context.Background()

	require.NoError(t, p.Respond(ctx, "你好", sink))
	require.Equal(t, "old", llm.lastReq.SystemInstruction)

	require.NoError(t, p.UpdateSystemInstruction(ctx, "new"))
	require.NoError(t, p.Respond(ctx, "再说一次", sink))
	require.Equal(t, "new", llm.lastReq.SystemInstruction)
}
