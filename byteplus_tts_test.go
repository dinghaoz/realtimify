package realtimify

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

// fakeBytePlusServer speaks the bidirectional BytePlus TTS protocol. It records
// every frame so tests can assert the session shape, and streams one audio
// chunk per TaskRequest plus a final chunk on FinishSession, the way the vendor
// emits audio while text is still arriving.
type fakeBytePlusServer struct {
	mu               sync.Mutex
	headers          []http.Header
	reqParams        map[string]any
	tasks            []string
	events           []int32
	failOnTask       error
	closeOnTask      bool
	closeAfterFinish bool
	audioChunks      [][]byte
	closed           chan struct{}
	closeOnce        sync.Once
}

func (f *fakeBytePlusServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	upgrader := websocket.Upgrader{}
	c, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	defer func() {
		_ = c.Close()
		if f.closed != nil {
			f.closeOnce.Do(func() { close(f.closed) })
		}
	}()

	f.mu.Lock()
	f.headers = append(f.headers, r.Header.Clone())
	f.mu.Unlock()

	var sid string
	for {
		_, data, err := c.ReadMessage()
		if err != nil {
			return
		}
		msg, err := parseVolcMessage(data)
		if err != nil {
			return
		}
		f.mu.Lock()
		f.events = append(f.events, msg.event)
		f.mu.Unlock()
		switch msg.event {
		case volcEventStartConnection:
			if err := writeFakeTTSEvent(c, volcEventConnectionStart, "", nil); err != nil {
				return
			}
		case volcEventStartSession:
			sid = msg.sessionID
			var body struct {
				ReqParams map[string]any `json:"req_params"`
			}
			if err := json.Unmarshal(msg.payload, &body); err != nil {
				return
			}
			f.mu.Lock()
			f.reqParams = body.ReqParams
			f.mu.Unlock()
			if err := writeFakeTTSEvent(c, volcEventSessionStart, sid, nil); err != nil {
				return
			}
		case volcEventTaskRequest:
			var body struct {
				ReqParams struct {
					Text string `json:"text"`
				} `json:"req_params"`
			}
			if err := json.Unmarshal(msg.payload, &body); err != nil {
				return
			}
			f.mu.Lock()
			f.tasks = append(f.tasks, body.ReqParams.Text)
			failErr := f.failOnTask
			closeOnTask := f.closeOnTask
			f.mu.Unlock()
			if closeOnTask {
				return
			}
			if failErr != nil {
				_ = c.WriteMessage(websocket.BinaryMessage, volcErrorFrame(45000001, failErr.Error()))
				continue
			}
			chunk := append([]byte(nil), body.ReqParams.Text...)
			f.mu.Lock()
			f.audioChunks = append(f.audioChunks, chunk)
			f.mu.Unlock()
			if err := writeFakeTTSEvent(c, volcEventTTSResponse, sid, []byte{byte(len(body.ReqParams.Text))}); err != nil {
				return
			}
		case volcEventFinishSession:
			f.mu.Lock()
			f.audioChunks = append(f.audioChunks, []byte("final"))
			closeAfterFinish := f.closeAfterFinish
			f.mu.Unlock()
			if err := writeFakeTTSEvent(c, volcEventTTSResponse, sid, []byte{9}); err != nil {
				return
			}
			if err := writeFakeTTSEvent(c, volcEventSessionFinish, sid, nil); err != nil {
				return
			}
			if closeAfterFinish {
				return
			}
		case volcEventCancelSession:
			_ = writeFakeTTSEvent(c, volcEventSessionCancel, sid, nil)
		}
	}
}

func (f *fakeBytePlusServer) snapshot() (headers []http.Header, reqParams map[string]any, tasks []string, events []int32) {
	f.mu.Lock()
	defer f.mu.Unlock()
	cp := func(m map[string]any) map[string]any {
		if m == nil {
			return nil
		}
		out := map[string]any{}
		for k, v := range m {
			out[k] = v
		}
		return out
	}
	return append([]http.Header(nil), f.headers...), cp(f.reqParams), append([]string(nil), f.tasks...), append([]int32(nil), f.events...)
}

func newFakeBytePlus(t *testing.T) (*fakeBytePlusServer, *BytePlusTTS) {
	t.Helper()
	f := &fakeBytePlusServer{closed: make(chan struct{})}
	ts := httptest.NewServer(f)
	t.Cleanup(ts.Close)
	return f, &BytePlusTTS{APIKey: "test-key", URL: "ws" + strings.TrimPrefix(ts.URL, "http"), Speaker: "voice"}
}

// TestBytePlusTTSStreamsFragmentsInOneSession is the protocol-level guardrail:
// the whole reply is written as multiple TaskRequests in ONE StartSession, the
// vendor may emit audio before FinishSession, and FinishSession is sent once at
// the end. Opening a session per sentence is the inserted-full-stop bug.
func TestBytePlusTTSStreamsFragmentsInOneSession(t *testing.T) {
	f, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()

	var gotMu sync.Mutex
	var got [][]byte
	session, err := tts.Open(context.Background(), TTSOptions{}, func(pcm []byte) error {
		gotMu.Lock()
		got = append(got, append([]byte(nil), pcm...))
		gotMu.Unlock()
		return nil
	})
	require.NoError(t, err)
	require.NoError(t, session.Write("To broaden your matches, "))
	// Audio for the first fragment must be deliverable while text is still
	// streaming — before the sentence and the reply are complete.
	require.Eventually(t, func() bool {
		gotMu.Lock()
		defer gotMu.Unlock()
		return len(got) == 1
	}, 2*time.Second, 5*time.Millisecond)
	require.NoError(t, session.Write("we could open up fully remote roles."))
	require.NoError(t, session.Finish())

	headers, reqParams, tasks, events := f.snapshot()
	require.Len(t, headers, 1, "one connection")
	require.Equal(t, "test-key", headers[0].Get("X-Api-Key"))
	require.Equal(t, "seed-tts-2.0", headers[0].Get("X-Api-Resource-Id"))
	require.NotEmpty(t, headers[0].Get("X-Api-Connect-Id"))
	require.Equal(t, "voice", reqParams["speaker"])
	audio := reqParams["audio_params"].(map[string]any)
	require.Equal(t, "pcm", audio["format"])
	require.Equal(t, float64(OutputSampleRate), audio["sample_rate"])
	require.Equal(t, []string{"To broaden your matches, ", "we could open up fully remote roles."}, tasks)
	require.Equal(t, []int32{
		volcEventStartConnection,
		volcEventStartSession,
		volcEventTaskRequest,
		volcEventTaskRequest,
		volcEventFinishSession,
	}, events)
	gotMu.Lock()
	gotCopy := append([][]byte(nil), got...)
	gotMu.Unlock()
	require.Len(t, gotCopy, 3, "one chunk per TaskRequest plus the flush on Finish")
	require.Equal(t, []byte{byte(len("To broaden your matches, "))}, gotCopy[0])
	require.Equal(t, []byte{byte(len("we could open up fully remote roles."))}, gotCopy[1])
	require.Equal(t, []byte{9}, gotCopy[2])
}

func openRecordingBytePlus(t *testing.T, ctx context.Context, tts *BytePlusTTS) (TTSSession, chan []byte) {
	t.Helper()
	audio := make(chan []byte, 8)
	session, err := tts.Open(ctx, TTSOptions{}, func(pcm []byte) error {
		audio <- append([]byte(nil), pcm...)
		return nil
	})
	require.NoError(t, err)
	return session, audio
}

func waitAudio(t *testing.T, audio <-chan []byte, ctx context.Context) []byte {
	t.Helper()
	select {
	case pcm := <-audio:
		return pcm
	case <-ctx.Done():
		t.Fatalf("no audio before deadline: %v", ctx.Err())
		return nil
	}
}

func TestBytePlusTTSReusesWarmConnectionAfterCleanFinish(t *testing.T) {
	f, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	for i, text := range []string{"one", "two"} {
		session, audio := openRecordingBytePlus(t, ctx, tts)
		require.NoError(t, session.Write(text))
		require.Equal(t, []byte{byte(len(text))}, waitAudio(t, audio, ctx), "session %d", i)
		require.NoError(t, session.Finish())
		require.Equal(t, []byte{9}, waitAudio(t, audio, ctx), "session %d final", i)
	}
	headers, _, _, _ := f.snapshot()
	require.Len(t, headers, 1, "a cleanly finished reply leaves the connection warm for the next one")
}

// TestBytePlusTTSConcurrentSessionsUseSeparateConnections guards against
// serializing every reply behind one provider-wide connection lock: two live
// calls must be able to open and stream at the same time on their own vendor
// connections.
func TestBytePlusTTSConcurrentSessionsUseSeparateConnections(t *testing.T) {
	f, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	first, audio1 := openRecordingBytePlus(t, ctx, tts)
	require.NoError(t, first.Write("first"))
	require.Equal(t, []byte{5}, waitAudio(t, audio1, ctx))

	// The second reply must open and stream while the first is still open;
	// a provider-wide lock or a single shared connection would block here until
	// the first session finishes.
	second, audio2 := openRecordingBytePlus(t, ctx, tts)
	require.NoError(t, second.Write("second"))
	require.Equal(t, []byte{6}, waitAudio(t, audio2, ctx))

	require.NoError(t, first.Finish())
	require.Equal(t, []byte{9}, waitAudio(t, audio1, ctx))
	require.NoError(t, second.Finish())
	require.Equal(t, []byte{9}, waitAudio(t, audio2, ctx))

	headers, _, _, _ := f.snapshot()
	require.Len(t, headers, 2, "concurrent replies each need their own vendor connection")
}

// TestBytePlusTTSCloseDoesNotBlockActiveSession: when a provider is shared, one
// caller closing its pipeline must neither block on nor tear down another
// caller's in-flight reply. The closed pool still must not hand a later reply
// the connection that was active during Close.
func TestBytePlusTTSCloseDoesNotBlockActiveSession(t *testing.T) {
	f, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	active, audio := openRecordingBytePlus(t, ctx, tts)
	require.NoError(t, active.Write("first"))
	require.Equal(t, []byte{5}, waitAudio(t, audio, ctx))

	closed := make(chan error, 1)
	go func() { closed <- tts.Close() }()
	select {
	case err := <-closed:
		require.NoError(t, err)
	case <-ctx.Done():
		t.Fatal("Close blocked on an active session")
	}

	require.NoError(t, active.Write("still"))
	require.Equal(t, []byte{5}, waitAudio(t, audio, ctx))
	require.NoError(t, active.Finish())
	require.Equal(t, []byte{9}, waitAudio(t, audio, ctx))

	next, nextAudio := openRecordingBytePlus(t, ctx, tts)
	require.NoError(t, next.Write("next"))
	require.Equal(t, []byte{4}, waitAudio(t, nextAudio, ctx))
	require.NoError(t, next.Finish())
	require.Equal(t, []byte{9}, waitAudio(t, nextAudio, ctx))

	headers, _, _, _ := f.snapshot()
	require.Len(t, headers, 2, "the connection active during Close is closed, not returned to the pool")
}

// TestBytePlusTTSSessionFinishAfterAbortOrFailureDoesNotPoolConnection: a
// SessionFinished frame can race with a barge-in / Close (or a failed write).
// The handler must not turn the session clean once abort or failure owns the
// connection, or end() returns a connection that is being cancelled and closed
// to the idle pool; the next reply could then write concurrently with the old
// cancel and be torn down by the old Close.
func TestBytePlusTTSSessionFinishAfterAbortOrFailureDoesNotPoolConnection(t *testing.T) {
	cases := []struct {
		name      string
		interrupt func(*testing.T, *bidirSession) func()
	}{
		{
			name: "abort",
			interrupt: func(t *testing.T, s *bidirSession) func() {
				// Hold writeMu so abort() sets aborted/dropConn under s.mu and
				// then blocks before sendCancel/Close, leaving the connection
				// alive while the finish frame arrives.
				s.writeMu.Lock()
				var once sync.Once
				done := make(chan struct{})
				go func() {
					_ = s.Close()
					close(done)
				}()
				require.Eventually(t, func() bool {
					s.mu.Lock()
					defer s.mu.Unlock()
					return s.aborted
				}, time.Second, time.Millisecond)
				return func() {
					once.Do(func() {
						s.writeMu.Unlock()
						select {
						case <-done:
						case <-time.After(2 * time.Second):
							t.Fatal("abort did not finish")
						}
					})
				}
			},
		},
		{
			name: "write failure",
			interrupt: func(_ *testing.T, s *bidirSession) func() {
				s.fail(errors.New("write failed"))
				return func() {}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f, tts := newFakeBytePlus(t)
			defer func() { _ = tts.Close() }()
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()

			session, err := tts.Open(ctx, TTSOptions{}, func([]byte) error { return nil })
			require.NoError(t, err)
			s := session.(*bidirSession)
			release := tc.interrupt(t, s)
			defer release()

			// Send FinishSession directly: the normal writeFrame path refuses
			// writes once abort/failure has marked the session over.
			require.NoError(t, writeBidirFrame(s.conn, volcFrame(
				volcMsgFullClient, volcFlagWithEvent, volcEventFinishSession, s.sid, []byte("{}"))))
			select {
			case <-s.done:
			case <-ctx.Done():
				t.Fatal("read loop did not finish after SessionFinished")
			}
			release()

			tts.conn.mu.Lock()
			idle := len(tts.conn.idle)
			tts.conn.mu.Unlock()
			require.Zero(t, idle, "an aborted/failed session must not pool its connection")
			headers, _, _, _ := f.snapshot()
			require.Len(t, headers, 1)
		})
	}
}

// TestBytePlusTTSRedialsWhenVendorClosesWarmConnection: the vendor may close a
// pooled socket while it is idle. The next Open must drop the stale connection
// and redial once instead of failing the caller's reply.
func TestBytePlusTTSRedialsWhenVendorClosesWarmConnection(t *testing.T) {
	f, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()
	f.mu.Lock()
	f.closeAfterFinish = true
	f.mu.Unlock()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	first, audio := openRecordingBytePlus(t, ctx, tts)
	require.NoError(t, first.Write("one"))
	require.Equal(t, []byte{3}, waitAudio(t, audio, ctx))
	require.NoError(t, first.Finish())
	require.Equal(t, []byte{9}, waitAudio(t, audio, ctx))
	select {
	case <-f.closed:
	case <-ctx.Done():
		t.Fatal("the fake vendor did not close the warm connection")
	}

	second, audio2 := openRecordingBytePlus(t, ctx, tts)
	require.NoError(t, second.Write("two"))
	require.Equal(t, []byte{3}, waitAudio(t, audio2, ctx))
	require.NoError(t, second.Finish())
	require.Equal(t, []byte{9}, waitAudio(t, audio2, ctx))

	headers, _, _, _ := f.snapshot()
	require.Len(t, headers, 2, "a vendor-closed warm connection must be dropped and redialed once")
}

// TestBytePlusTTSRefusesWritesAfterSessionEnded: once a session finished or was
// aborted, further Write/Finish calls must fail instead of writing into a
// socket that may already belong to another reply.
func TestBytePlusTTSRefusesWritesAfterSessionEnded(t *testing.T) {
	_, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	finished, audio := openRecordingBytePlus(t, ctx, tts)
	require.NoError(t, finished.Write(""))
	require.NoError(t, finished.Write("hi"))
	require.Equal(t, []byte{2}, waitAudio(t, audio, ctx))
	require.NoError(t, finished.Finish())
	require.ErrorContains(t, finished.Write("late"), "closed")
	require.ErrorContains(t, finished.Finish(), "closed")
	require.NoError(t, finished.Close())

	aborted, _ := openRecordingBytePlus(t, ctx, tts)
	require.NoError(t, aborted.Close())
	require.ErrorContains(t, aborted.Write("late"), "closed")
	require.ErrorContains(t, aborted.Finish(), "closed")
	require.NoError(t, aborted.Close(), "Close is idempotent")
}

// TestBytePlusTTSOptionOverrides pins the layering: per-call options win over
// the provider defaults, and the provider defaults win over the vendor default.
func TestBytePlusTTSOptionOverrides(t *testing.T) {
	f, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()
	tts.Speaker = "provider-voice"
	tts.Language = "en"
	tts.SpeechRate = 60

	require.NoError(t, SpeakText(context.Background(), tts, "hi",
		TTSOptions{Voice: "call-voice", Language: "zh", Model: "m", SpeechRate: -20}, func([]byte) error { return nil }))
	_, params, _, _ := f.snapshot()
	require.Equal(t, "call-voice", params["speaker"])
	require.Equal(t, "m", params["model"])
	require.Equal(t, map[string]any{"explicit_language": "zh-cn"}, params["additions"])
	audio := params["audio_params"].(map[string]any)
	require.Equal(t, float64(-20), audio["speech_rate"])

	// No per-call options: the provider's own values apply.
	require.NoError(t, SpeakText(context.Background(), tts, "hi", TTSOptions{}, func([]byte) error { return nil }))
	_, params, _, _ = f.snapshot()
	require.Equal(t, "provider-voice", params["speaker"])
	require.Equal(t, map[string]any{"explicit_language": "en"}, params["additions"])
	require.NotContains(t, params, "model")
	audio = params["audio_params"].(map[string]any)
	require.Equal(t, float64(60), audio["speech_rate"])

	// Default speech rate is omitted, not sent as 0.
	f2, tts2 := newFakeBytePlus(t)
	defer func() { _ = tts2.Close() }()
	require.NoError(t, SpeakText(context.Background(), tts2, "hi", TTSOptions{}, func([]byte) error { return nil }))
	_, params, _, _ = f2.snapshot()
	audio = params["audio_params"].(map[string]any)
	require.NotContains(t, audio, "speech_rate")
}

func TestBytePlusTTSRequiresAPIKey(t *testing.T) {
	_, err := (&BytePlusTTS{}).Open(context.Background(), TTSOptions{}, func([]byte) error { return nil })
	require.ErrorIs(t, err, errEmptyBytePlusKey)
}

// TestBytePlusTTSSurfacesVendorErrorDuringStream: an error frame arriving while
// the text is streaming must surface from Finish (or Write), never be swallowed
// as a clean empty reply.
func TestBytePlusTTSSurfacesVendorErrorDuringStream(t *testing.T) {
	f, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()
	f.failOnTask = errors.New("quota exceeded")

	session, err := tts.Open(context.Background(), TTSOptions{}, func([]byte) error { return nil })
	require.NoError(t, err)
	// Write may observe the asynchronously delivered error; either it or Finish
	// must report it.
	writeErr := session.Write("hello")
	finishErr := session.Finish()
	err = finishErr
	if err == nil {
		err = writeErr
	}
	require.Error(t, err)
	require.ErrorContains(t, err, "45000001")
	require.ErrorContains(t, err, "quota exceeded")
}

// TestBytePlusTTSTruncatedStreamIsAnError: a connection that closes between
// TaskRequest and SessionFinish was cut short; reporting success would silently
// truncate the reply.
func TestBytePlusTTSTruncatedStreamIsAnError(t *testing.T) {
	f, tts := newFakeBytePlus(t)
	defer func() { _ = tts.Close() }()
	f.closeOnTask = true

	session, err := tts.Open(context.Background(), TTSOptions{}, func([]byte) error { return nil })
	require.NoError(t, err)
	writeErr := session.Write("hello")
	finishErr := session.Finish()
	err = finishErr
	if err == nil {
		err = writeErr
	}
	require.Error(t, err)
}

// TestTTSInterfaceHasNoOneShotSpeak guards the interface shape: a one-shot Speak
// on TTS invites a caller to synthesize per sentence or per clause, which ends
// each piece with sentence-final intonation and inserts an audible full stop
// mid-sentence. Streaming is the only shape.
func TestTTSInterfaceHasNoOneShotSpeak(t *testing.T) {
	ttsType := reflect.TypeOf((*TTS)(nil)).Elem()
	require.Equal(t, 1, ttsType.NumMethod(), "TTS must only expose Open")
	require.Equal(t, "Open", ttsType.Method(0).Name)

	sessionType := reflect.TypeOf((*TTSSession)(nil)).Elem()
	var names []string
	for i := 0; i < sessionType.NumMethod(); i++ {
		names = append(names, sessionType.Method(i).Name)
	}
	require.ElementsMatch(t, []string{"Write", "Finish", "Close"}, names)
}
