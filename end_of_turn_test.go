package realtimify

import (
	"context"
	"encoding/base64"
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
	started := time.Now()

	// The engine reports the end from its own goroutine; a live microphone
	// keeps sending, so the reader is guaranteed to see the signal. Every 20 ms
	// a silent chunk, exactly like the browser's audio worklet.
	silentChunk := base64.StdEncoding.EncodeToString(silenceFrames(1))
	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		tick := time.NewTicker(20 * time.Millisecond)
		defer tick.Stop()
		for {
			select {
			case <-stop:
				return
			case <-tick.C:
				// The connection may be closing; the read side owns failures.
				_ = c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{
					MediaChunks: []Blob{{
						MimeType: InputMIMEType,
						Data:     silentChunk,
					}},
				}})
			}
		}
	}()
	defer func() {
		close(stop)
		wg.Wait()
	}()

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
	require.Less(t, time.Since(started), time.Second,
		"the recognizer's end of utterance must not wait for the 1.6 s hangover")
	require.Equal(t, "把灯打开", transcript.String(),
		"the early end commits the same transcript the hangover would have")
}

// TestServerIgnoresALateEndSignalForAnEarlierUtterance: utterance one ends
// through the hangover, utterance two is open, and then the recognizer reports
// the end of utterance one. That stale decision must not cut utterance two
// short — the caller is still talking.
func TestServerIgnoresALateEndSignalForAnEarlierUtterance(t *testing.T) {
	asr := newEndSignalASR("第一句", "第二句")
	c := dial(t, endSignalServer(t, asr), "", nil)
	setupSession(t, c)

	// Utterance one, ended by the ordinary hangover (80 silent frames).
	sendPCM(t, c, speechFrames(30, 0.1))
	first := openASRSession(t, asr)
	sendPCM(t, c, silenceFrames(80))
	readUntilTurnComplete(t, c)

	// Utterance two, still being spoken.
	sendPCM(t, c, speechFrames(30, 0.1))
	second := openASRSession(t, asr)
	require.NotSame(t, first, second)

	close(first.ended) // the recognizer's late end for utterance one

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

	// The caller speaks again: utterance 2.
	pushFrames(ep, 15, 0, false)  // mute window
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
