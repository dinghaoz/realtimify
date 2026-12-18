package realtimify

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

// endSignalASR opens one fake recognition stream per utterance, each with its
// own final line and its own end-of-utterance channel — the shape BytePlus'
// definite result has: the vendor decides the caller finished while the audio
// stream is still open.
type endSignalASR struct {
	opened chan *fakeASRSession
	finals []string
	next   int
}

func newEndSignalASR(finals ...string) *endSignalASR {
	return &endSignalASR{opened: make(chan *fakeASRSession, 8), finals: finals}
}

func (a *endSignalASR) Open(_ context.Context, _ ASROptions, onPartial func(string) error) (ASRSessionHandle, error) {
	final := a.finals[len(a.finals)-1]
	if a.next < len(a.finals) {
		final = a.finals[a.next]
	}
	a.next++
	session := &fakeASRSession{onPartial: onPartial, final: final, ended: make(chan struct{})}
	a.opened <- session
	return session, nil
}

// endSignalServer runs the real pipeline (and therefore the real watcher that
// turns a recognizer's end into a sink report) behind the protocol server.
func endSignalServer(t *testing.T, asr ASR) *httptest.Server {
	t.Helper()
	pipeline := NewPipeline(Config{
		ASR: asr,
		LLM: &fakeLLM{fragments: []string{"好的。"}},
		TTS: &fakeTTS{},
	})
	return serverWithEngine(t, pipeline)
}

func openASRSession(t *testing.T, asr *endSignalASR) *fakeASRSession {
	t.Helper()
	select {
	case session := <-asr.opened:
		return session
	case <-time.After(2 * time.Second):
		t.Fatal("the recognizer never started")
		return nil
	}
}

// sinkCaptureEngine records the sink of every forwarded microphone frame and
// does nothing else. It lets a test hand the server a stale sink directly,
// without the pipeline's own watcher (which a separate test covers) standing in
// the way.
type sinkCaptureEngine struct {
	mu    sync.Mutex
	sinks []Sink
}

func (e *sinkCaptureEngine) PushAudio(_ context.Context, _ []byte, sink Sink) error {
	e.mu.Lock()
	e.sinks = append(e.sinks, sink)
	e.mu.Unlock()
	return nil
}

func (e *sinkCaptureEngine) sinkFor(t *testing.T, utterance uint64) Sink {
	t.Helper()
	var found Sink
	require.Eventually(t, func() bool {
		e.mu.Lock()
		defer e.mu.Unlock()
		for _, sink := range e.sinks {
			if ts, ok := sink.(*turnSink); ok && ts.utterance == utterance {
				found = sink
				return true
			}
		}
		return false
	}, 2*time.Second, 10*time.Millisecond, "no frame was forwarded for utterance %d", utterance)
	return found
}

func (e *sinkCaptureEngine) CommitUserTurn(context.Context, Sink) (string, error) { return "", nil }
func (e *sinkCaptureEngine) Respond(context.Context, string, Sink) error          { return nil }
func (e *sinkCaptureEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *sinkCaptureEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *sinkCaptureEngine) Close() error                              { return nil }

// holdFirstTTS emits audio immediately and then keeps its first streaming
// session open until released or cancelled, so a test has a live reply to barge
// in on. Later sessions finish at once.
type holdFirstTTS struct {
	mu      sync.Mutex
	calls   int
	release chan struct{}
}

func (h *holdFirstTTS) Open(ctx context.Context, _ TTSOptions, onPCM func([]byte) error) (TTSSession, error) {
	if err := onPCM([]byte{0, 0}); err != nil {
		return nil, err
	}
	h.mu.Lock()
	first := h.calls == 0
	h.calls++
	h.mu.Unlock()
	return &holdFirstSession{ctx: ctx, first: first, release: h.release}, nil
}

type holdFirstSession struct {
	ctx     context.Context
	first   bool
	release chan struct{}
}

func (s *holdFirstSession) Write(string) error { return nil }
func (s *holdFirstSession) Finish() error {
	if !s.first {
		return nil
	}
	select {
	case <-s.ctx.Done():
		return s.ctx.Err()
	case <-s.release:
		return nil
	}
}
func (s *holdFirstSession) Close() error { return nil }

// TestServerEndsTheTurnWhenTheRecognizerDoes: with server-side VAD the turn
// usually ends after 1.6 s of silence. A recognizer that reports its own end of
// utterance (BytePlus' definite result) must end it at once — the words are
// over, not merely the energy.
func TestServerEndsTheTurnWhenTheRecognizerDoes(t *testing.T) {
	asr := newEndSignalASR("把灯打开")
	c := dial(t, endSignalServer(t, asr), "", nil)
	setupSession(t, c)

	// 600 ms of speech opens the turn. No activityStart: hands-free.
	sendPCM(t, c, speechFrames(30, 0.1))
	session := openASRSession(t, asr)

	// The recognizer decides the caller finished.
	close(session.ended)

	// Let the engine's watcher hand the signal over, then send a handful of
	// silent chunks — far fewer than the 80 the hangover needs. A turnComplete
	// from here can only be the recognizer's end; no wall-clock bound is needed
	// to tell the two paths apart.
	time.Sleep(50 * time.Millisecond)
	for i := 0; i < 10; i++ {
		sendPCM(t, c, silenceFrames(1))
		time.Sleep(20 * time.Millisecond)
	}
	require.NoError(t, c.SetReadDeadline(time.Now().Add(5*time.Second)))

	var transcript strings.Builder
	for {
		ev := readEvent(t, c)
		sc := ev.ServerContent
		if sc == nil {
			continue
		}
		require.False(t, sc.Interrupted, "nobody barged in; the reply must not be cut")
		if sc.InputTranscription != nil {
			transcript.WriteString(sc.InputTranscription.Text)
		}
		if sc.TurnComplete {
			break
		}
	}
	require.Equal(t, "把灯打开", transcript.String(),
		"the early end commits the same transcript the hangover would have")
}

// TestServerIgnoresALateEndSignalForAnEarlierUtterance: utterance one ends
// through the hangover, utterance two is open, and then utterance one's sink
// reports its end. The signal must not cut utterance two short. The sink is
// called directly so this pins the server's own guard, not the pipeline's
// watcher (which TestPipelineDropsAnEndSignalAfterTheTurnWasCommitted covers).
func TestServerIgnoresALateEndSignalForAnEarlierUtterance(t *testing.T) {
	engine := &sinkCaptureEngine{}
	c := dial(t, serverWithEngine(t, engine), "", nil)
	setupSession(t, c)

	// Utterance one, ended by the ordinary hangover (80 silent frames).
	sendPCM(t, c, speechFrames(30, 0.1))
	first := engine.sinkFor(t, 1)
	sendPCM(t, c, silenceFrames(80))
	readUntilTurnComplete(t, c)

	// Utterance two, still being spoken.
	sendPCM(t, c, speechFrames(30, 0.1))
	second := engine.sinkFor(t, 2)
	require.NotSame(t, first, second)

	// Utterance one's recognizer reports its end now.
	firstEnd, ok := first.(UtteranceEndSink)
	require.True(t, ok, "the server's sink accepts end-of-utterance reports")
	require.NoError(t, firstEnd.UserUtteranceEnded(context.Background()))

	// Keep the microphone alive briefly so the stale signal is read and judged.
	for i := 0; i < 5; i++ {
		sendPCM(t, c, silenceFrames(1))
		time.Sleep(20 * time.Millisecond)
	}

	// No turn may complete: utterance two has not gone quiet for 1.6 s.
	require.NoError(t, c.SetReadDeadline(time.Now().Add(500*time.Millisecond)))
	for {
		var ev ServerEvent
		err := c.ReadJSON(&ev)
		if err != nil {
			var ne net.Error
			if errors.As(err, &ne) && ne.Timeout() {
				return // the turn stayed open, as it must
			}
			require.NoError(t, err)
		}
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			t.Fatal("a stale end-of-utterance closed the next turn")
		}
	}
}

// TestServerEndsABargeWhenTheRecognizerDoes: a caller talking over a live reply
// is a barge-in, and the recognizer's end of utterance must commit it. The
// reply is interrupted by the commit, and the caller's words get their own
// answer — the barge candidate path must not swallow the turn.
func TestServerEndsABargeWhenTheRecognizerDoes(t *testing.T) {
	asr := newEndSignalASR("把灯打开")
	tts := &holdFirstTTS{release: make(chan struct{})}
	pipeline := NewPipeline(Config{
		ASR: asr,
		LLM: &fakeLLM{fragments: []string{"灯打开了。"}},
		TTS: tts,
	})
	c := dial(t, serverWithEngine(t, pipeline), "", nil)
	setupSession(t, c)

	// A text turn starts the reply; the TTS holds it open so it is still
	// speaking when the caller talks over it.
	require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
		Turns:        []Content{{Role: "user", Parts: []Part{{Text: "开灯"}}}},
		TurnComplete: true,
	}}))
	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.ModelTurn != nil {
			break
		}
	}

	// Sustained speech over the reply opens a barge turn: 300 ms of speech at
	// an amplitude well above the learned echo.
	sendPCM(t, c, speechFrames(25, 0.3))
	session := openASRSession(t, asr)
	close(session.ended)
	time.Sleep(50 * time.Millisecond)
	for i := 0; i < 10; i++ {
		sendPCM(t, c, silenceFrames(1))
		time.Sleep(20 * time.Millisecond)
	}
	require.NoError(t, c.SetReadDeadline(time.Now().Add(5*time.Second)))

	var interrupted, completed bool
	var transcript strings.Builder
	for !completed {
		ev := readEvent(t, c)
		sc := ev.ServerContent
		if sc == nil {
			continue
		}
		if sc.Interrupted {
			interrupted = true
		}
		if sc.InputTranscription != nil {
			transcript.WriteString(sc.InputTranscription.Text)
		}
		if sc.TurnComplete {
			completed = true
		}
	}
	require.True(t, interrupted, "the barge-in must stop the reply that was playing")
	require.Equal(t, "把灯打开", transcript.String())
}

// TestSessionLeavesAClientOwnedTurnOpenWhenTheRecognizerEnds: the client opened
// the turn with activityStart, so the server may not close it even when the
// recognizer says the speech stopped. The client's activityEnd owns that
// boundary.
func TestSessionLeavesAClientOwnedTurnOpenWhenTheRecognizerEnds(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})
	ep.ClientTurnStarted()
	s := &session{
		log: slog.New(slog.NewTextHandler(io.Discard, nil)),
		ep:  ep,
	}

	pushFrames(ep, 3, 0.1, false)
	require.True(t, ep.ClientOwnedTurn())
	sink := &turnSink{s: s, utterance: ep.UtteranceSeq()}
	require.True(t, sink.ClientBracketedTurn(),
		"the pipeline must be told not to enable vendor endpointing for this turn")
	require.NoError(t, sink.UserUtteranceEnded(context.Background()))
	require.False(t, s.endUtteranceByRecognition(), "the client still owns the turn")
	require.Equal(t, []EndpointKind{EndpointAudio}, kinds(pushFrames(ep, 1, 0.1, false)),
		"audio keeps flowing into the open turn")
	require.True(t, ep.ClientTurnEnded(), "only the client's end closes the turn")
}

// TestSessionDropsAnEndSignalForAnEarlierUtterance exercises the guard where it
// lives: the sink records the utterance the signal belongs to, and the reader
// only acts while that utterance is still the open one.
func TestSessionDropsAnEndSignalForAnEarlierUtterance(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})
	s := &session{
		log: slog.New(slog.NewTextHandler(io.Discard, nil)),
		ep:  ep,
	}

	pushFrames(ep, 3, 0.1, false) // utterance 1 is open
	require.NoError(t, (&turnSink{s: s, utterance: 1}).UserUtteranceEnded(context.Background()))
	require.True(t, s.endUtteranceByRecognition(), "the open utterance closes")

	// The caller speaks again: utterance 2, after the mute window.
	pushFrames(ep, DefaultEndpointOptions().MuteFrames, 0, false)
	pushFrames(ep, 3, 0.1, false) // opens
	require.EqualValues(t, 2, ep.UtteranceSeq())

	// A signal captured for utterance 1 now arrives late.
	require.NoError(t, (&turnSink{s: s, utterance: 1}).UserUtteranceEnded(context.Background()))
	require.False(t, s.endUtteranceByRecognition(), "a signal for the previous utterance must not close this one")
	require.Equal(t, []EndpointKind{EndpointAudio}, kinds(pushFrames(ep, 1, 0.1, false)),
		"utterance 2 is still open")
}

func readUntilTurnComplete(t *testing.T, c *websocket.Conn) {
	t.Helper()
	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			return
		}
	}
}
