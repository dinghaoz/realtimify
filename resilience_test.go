package realtimify

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// The resilience tests cover what a vendor-backed engine does to a session when
// it misbehaves: it blocks, it fails mid-turn, or the client vanishes. In every
// case the session must end cleanly and the engine must be released exactly
// once, because an orphaned ASR/TTS stream keeps billing and holding sockets.

// TestBlockedEngineCancelledOnBargeIn pins the cancellation path that a slow
// vendor depends on: the turn goroutine must observe ctx.Done, not wait for the
// vendor to finish on its own.
func TestBlockedEngineCancelledOnBargeIn(t *testing.T) {
	engine := &blockingEngine{
		started:   make(chan struct{}),
		cancelled: make(chan struct{}),
	}
	ts := newEngineServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
		Turns:        []Content{{Role: "user", Parts: []Part{{Text: "慢一点"}}}},
		TurnComplete: true,
	}}))
	select {
	case <-engine.started:
	case <-time.After(2 * time.Second):
		t.Fatal("engine never started the turn")
	}

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))

	var sawInterrupted bool
	for !sawInterrupted {
		ev := readEvent(t, c)
		sawInterrupted = ev.ServerContent != nil && ev.ServerContent.Interrupted
	}

	select {
	case <-engine.cancelled:
	case <-time.After(2 * time.Second):
		t.Fatal("engine was not cancelled after the barge-in")
	}
}

// TestEngineErrorMidTurnKeepsSession checks that a vendor error ends the turn,
// not the session: the next turn must still work.
func TestEngineErrorMidTurnKeepsSession(t *testing.T) {
	engine := &flakyEngine{ScriptedEngine: NewScriptedEngine(Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns:   []ScriptTurn{{AssistantText: "好的。", AudioMS: 20}},
	})}
	engine.fail.Store(true)
	ts := newEngineServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
		Turns:        []Content{{Role: "user", Parts: []Part{{Text: "第一轮"}}}},
		TurnComplete: true,
	}}))

	// The failed turn emits its first frame and then stops; no turnComplete.
	for {
		ev := readEvent(t, c)
		if ev.ServerContent != nil && ev.ServerContent.ModelTurn != nil {
			break
		}
	}

	// The session must still answer a second turn.
	require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
		Turns:        []Content{{Role: "user", Parts: []Part{{Text: "第二轮"}}}},
		TurnComplete: true,
	}}))
	for {
		ev := readEvent(t, c)
		if ev.ServerContent != nil && ev.ServerContent.TurnComplete {
			return
		}
	}
}

// TestDisconnectClosesEngineOnce checks the engine lifecycle: a client that
// drops the socket releases the vendor streams, and a double close does not
// call Close twice.
func TestDisconnectClosesEngineOnce(t *testing.T) {
	engine := &countingEngine{ScriptedEngine: NewScriptedEngine(Script{})}
	ts := newEngineServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.Close())

	require.Eventually(t, func() bool { return engine.closes.Load() == 1 },
		2*time.Second, 10*time.Millisecond, "the dropped connection must release the engine")
	// Give a duplicate close a chance to show up.
	time.Sleep(100 * time.Millisecond)
	require.EqualValues(t, 1, engine.closes.Load())
}

// TestEngineFailureAfterCloseIsSafe exercises the late-write path: a vendor
// that calls back after the session is gone must not panic or resurrect it.
func TestEngineFailureAfterCloseIsSafe(t *testing.T) {
	engine := &lateWriteEngine{
		ScriptedEngine: NewScriptedEngine(Script{}),
		entered:        make(chan struct{}),
		release:        make(chan struct{}),
		closed:         make(chan struct{}),
		done:           make(chan error, 1),
	}
	ts := newEngineServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
		Turns:        []Content{{Role: "user", Parts: []Part{{Text: "慢轮"}}}},
		TurnComplete: true,
	}}))
	select {
	case <-engine.entered:
	case <-time.After(2 * time.Second):
		t.Fatal("engine never entered")
	}

	require.NoError(t, c.Close())
	// Wait until the server has torn the session down; the write that follows is
	// then guaranteed to meet a cancelled turn rather than racing the teardown.
	select {
	case <-engine.closed:
	case <-time.After(2 * time.Second):
		t.Fatal("session did not release the engine after the disconnect")
	}
	close(engine.release)

	select {
	case err := <-engine.done:
		// close() cancels the session context before releasing the engine, so a
		// late write must surface as cancellation rather than reach the socket.
		require.ErrorIs(t, err, context.Canceled)
	case <-time.After(2 * time.Second):
		t.Fatal("late write hung after the session closed")
	}
}

// --- test engines ---

func newEngineServer(t *testing.T, engine Engine) *httptest.Server {
	t.Helper()
	srv := &Server{
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
		Engine: func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	return ts
}

type blockingEngine struct {
	started   chan struct{}
	cancelled chan struct{}
	once      sync.Once
}

func (e *blockingEngine) PushAudio(context.Context, []byte, Sink) error { return nil }
func (e *blockingEngine) CommitUserTurn(context.Context, Sink) (string, error) {
	return "", nil
}
func (e *blockingEngine) Respond(ctx context.Context, _ string, _ Sink) error {
	e.once.Do(func() { close(e.started) })
	<-ctx.Done()
	close(e.cancelled)
	return ctx.Err()
}
func (e *blockingEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *blockingEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *blockingEngine) Close() error                              { return nil }

type flakyEngine struct {
	*ScriptedEngine
	fail atomic.Bool
}

func (f *flakyEngine) Respond(ctx context.Context, userText string, sink Sink) error {
	if f.fail.Swap(false) {
		if err := sink.Audio(ctx, []byte{0, 0}); err != nil {
			return err
		}
		return errors.New("vendor failed")
	}
	return f.ScriptedEngine.Respond(ctx, userText, sink)
}

type countingEngine struct {
	*ScriptedEngine
	closes atomic.Int32
}

func (e *countingEngine) Close() error {
	e.closes.Add(1)
	return e.ScriptedEngine.Close()
}

type lateWriteEngine struct {
	*ScriptedEngine
	entered chan struct{}
	release chan struct{}
	closed  chan struct{}
	once    sync.Once
	closeMe sync.Once
	done    chan error
}

func (e *lateWriteEngine) Respond(ctx context.Context, _ string, sink Sink) error {
	e.once.Do(func() { close(e.entered) })
	<-e.release
	err := sink.Audio(ctx, []byte{1, 2})
	e.done <- err
	return err
}

func (e *lateWriteEngine) Close() error {
	e.closeMe.Do(func() { close(e.closed) })
	return nil
}
