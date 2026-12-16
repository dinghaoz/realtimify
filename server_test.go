package realtimify

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

func newTestServer(t *testing.T, script Script, apiKey string) *httptest.Server {
	t.Helper()
	srv := &Server{
		APIKey: apiKey,
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
		Engine: func(context.Context, *Setup) (Engine, error) {
			return NewScriptedEngine(script), nil
		},
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	return ts
}

func wsURL(ts *httptest.Server) string {
	return "ws" + strings.TrimPrefix(ts.URL, "http")
}

func dial(t *testing.T, ts *httptest.Server, query string, header http.Header) *websocket.Conn {
	t.Helper()
	c, _, err := websocket.DefaultDialer.Dial(wsURL(ts)+query, header)
	require.NoError(t, err)
	t.Cleanup(func() { _ = c.Close() })
	return c
}

func setupSession(t *testing.T, c *websocket.Conn) {
	t.Helper()
	require.NoError(t, c.WriteJSON(ClientEvent{Setup: &Setup{Model: "models/gemini-3.8-live"}}))
	ev := readEvent(t, c)
	require.NotNil(t, ev.SetupComplete)
}

func readEvent(t *testing.T, c *websocket.Conn) ServerEvent {
	t.Helper()
	require.NoError(t, c.SetReadDeadline(time.Now().Add(5*time.Second)))
	var ev ServerEvent
	require.NoError(t, c.ReadJSON(&ev))
	return ev
}

func sendAudio(t *testing.T, c *websocket.Conn) {
	t.Helper()
	pcm := make([]byte, 640) // 20 ms at 16 kHz
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{
		MediaChunks: []Blob{{MimeType: InputMIMEType, Data: base64.StdEncoding.EncodeToString(pcm)}},
	}}))
}

func TestSessionAnswersAudioTurn(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns:   []ScriptTurn{{UserTranscript: "你好", AssistantText: "你好呀", AudioMS: 60}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	var userText, assistantText strings.Builder
	audioFrames := 0
	var usage *UsageMetadata
	sawTurnComplete := false

	for !sawTurnComplete {
		ev := readEvent(t, c)
		if ev.UsageMetadata != nil {
			require.False(t, sawTurnComplete, "usage must arrive before turnComplete")
			usage = ev.UsageMetadata
			continue
		}
		sc := ev.ServerContent
		require.NotNil(t, sc, "unexpected frame: %+v", ev)
		if sc.InputTranscription != nil {
			userText.WriteString(sc.InputTranscription.Text)
		}
		if sc.OutputTranscription != nil {
			assistantText.WriteString(sc.OutputTranscription.Text)
		}
		if sc.ModelTurn != nil {
			audioFrames++
			require.Len(t, sc.ModelTurn.Parts, 1)
			blob := sc.ModelTurn.Parts[0].InlineData
			require.NotNil(t, blob)
			require.Equal(t, OutputMIMEType, blob.MimeType)
			pcm, err := blob.PCM()
			require.NoError(t, err)
			require.NotEmpty(t, pcm)
		}
		if sc.TurnComplete {
			sawTurnComplete = true
		}
	}

	require.Equal(t, "你好", userText.String())
	require.Equal(t, "你好呀", assistantText.String())
	require.Greater(t, audioFrames, 0)
	require.NotNil(t, usage)
	require.Greater(t, usage.PromptTokenCount, 0)
	require.Equal(t, usage.PromptTokenCount+usage.CandidatesTokenCount, usage.TotalTokenCount)
}

func TestBargeInStopsAudio(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns:   []ScriptTurn{{UserTranscript: "u", AssistantText: "a long reply", AudioMS: 5000}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	// Wait for playback to start, then barge in.
	for {
		ev := readEvent(t, c)
		if ev.ServerContent != nil && ev.ServerContent.ModelTurn != nil {
			break
		}
	}
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))

	for {
		ev := readEvent(t, c)
		if ev.ServerContent != nil && ev.ServerContent.Interrupted {
			break
		}
	}

	// Nothing else may be written for this turn: a late audio frame would
	// restart playback after the client was told to stop.
	require.NoError(t, c.SetReadDeadline(time.Now().Add(300*time.Millisecond)))
	for {
		_, _, err := c.ReadMessage()
		if err != nil {
			break
		}
		t.Fatalf("received a frame after interruption")
	}
}

func TestToolCallRoundTrip(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns: []ScriptTurn{{
			UserTranscript: "book it",
			ToolCalls: []FunctionCall{{
				ID: "call-1", Name: "book", Args: json.RawMessage(`{"id":7}`),
			}},
			AfterToolText: "done",
			AfterToolMS:   40,
		}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	var call *ServerToolCall
	for call == nil {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil {
			// The user's transcription is expected; model audio is not, because
			// the turn stops at the tool call.
			require.Nil(t, sc.ModelTurn, "no audio before the tool call")
			require.Nil(t, sc.OutputTranscription, "no assistant text before the tool call")
			require.False(t, sc.TurnComplete, "a tool call is not a turn boundary")
		}
		call = ev.ToolCall
	}
	require.Len(t, call.FunctionCalls, 1)
	require.Equal(t, "book", call.FunctionCalls[0].Name)
	require.JSONEq(t, `{"id":7}`, string(call.FunctionCalls[0].Args))

	require.NoError(t, c.WriteJSON(ClientEvent{ToolResponse: &ToolResponse{
		FunctionResponses: []FunctionResponse{{
			ID: "call-1", Name: "book", Response: json.RawMessage(`{"ok":true}`),
		}},
	}}))

	var text strings.Builder
	audioFrames := 0
	for {
		ev := readEvent(t, c)
		if ev.ServerContent == nil {
			continue
		}
		if ev.ServerContent.OutputTranscription != nil {
			text.WriteString(ev.ServerContent.OutputTranscription.Text)
		}
		if ev.ServerContent.ModelTurn != nil {
			audioFrames++
		}
		if ev.ServerContent.TurnComplete {
			break
		}
	}
	require.Equal(t, "done", text.String())
	require.Greater(t, audioFrames, 0)
}

func TestTextTurn(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns:   []ScriptTurn{{AssistantText: "hi", AudioMS: 20}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
		Turns:        []Content{{Role: "user", Parts: []Part{{Text: "hello"}}}},
		TurnComplete: true,
	}}))

	for {
		ev := readEvent(t, c)
		if ev.UsageMetadata != nil {
			continue
		}
		require.NotNil(t, ev.ServerContent)
		if ev.ServerContent.TurnComplete {
			return
		}
	}
}

func TestAuth(t *testing.T) {
	ts := newTestServer(t, Script{}, "s3cret")

	_, _, err := websocket.DefaultDialer.Dial(wsURL(ts), nil)
	require.Error(t, err, "missing key must be rejected")

	_, _, err = websocket.DefaultDialer.Dial(wsURL(ts)+"?key=wrong", nil)
	require.Error(t, err)

	c := dial(t, ts, "?key=s3cret", nil)
	setupSession(t, c)

	c = dial(t, ts, "", http.Header{"Authorization": []string{"Bearer s3cret"}})
	setupSession(t, c)
}

func TestSetupMustBeFirst(t *testing.T) {
	ts := newTestServer(t, Script{}, "")
	c := dial(t, ts, "", nil)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	_, _, err := c.ReadMessage()
	require.Error(t, err, "a frame before setup must close the session")
}

func TestWireShapes(t *testing.T) {
	t.Run("server audio frame", func(t *testing.T) {
		data, err := json.Marshal(ServerEvent{ServerContent: &ServerContent{
			ModelTurn: NewAudioContent([]byte{1, 2}),
		}})
		require.NoError(t, err)
		require.JSONEq(t,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"AQI="}}]}}}`,
			string(data))
	})

	t.Run("legacy and current realtime input", func(t *testing.T) {
		var legacy ClientEvent
		require.NoError(t, json.Unmarshal([]byte(
			`{"realtimeInput":{"mediaChunks":[{"mimeType":"audio/pcm;rate=16000","data":"AAAA"}]}}`), &legacy))
		require.Len(t, legacy.RealtimeInput.MediaChunks, 1)

		var current ClientEvent
		require.NoError(t, json.Unmarshal([]byte(
			`{"realtimeInput":{"audio":{"mimeType":"audio/pcm;rate=16000","data":"AAAA"},"activityStart":{},"audioStreamEnd":true}}`), &current))
		require.NotNil(t, current.RealtimeInput.Audio)
		require.NotNil(t, current.RealtimeInput.ActivityStart)
		require.True(t, current.RealtimeInput.AudioStreamEnd)
	})

	t.Run("setup with tools and transcription", func(t *testing.T) {
		var ev ClientEvent
		require.NoError(t, json.Unmarshal([]byte(`{"setup":{
			"model":"models/gemini-3.8-live",
			"systemInstruction":{"parts":[{"text":"be brief"}]},
			"tools":[{"functionDeclarations":[{"name":"book","parameters":{"type":"object"}}]}],
			"inputAudioTranscription":{"languageCodes":["zh-CN","en"]},
			"outputAudioTranscription":{},
			"generationConfig":{"responseModalities":["AUDIO"],"speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":"Puck"}}}}
		}}`), &ev))
		require.Equal(t, "models/gemini-3.8-live", ev.Setup.Model)
		require.Equal(t, "be brief", ev.Setup.SystemInstruction.Parts[0].Text)
		require.Equal(t, "book", ev.Setup.Tools[0].FunctionDeclarations[0].Name)
		require.Equal(t, []string{"zh-CN", "en"}, ev.Setup.InputAudioTranscription.LanguageCodes)
		require.Equal(t, "Puck",
			ev.Setup.GenerationConfig.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName)
	})
}

// sendPCM writes one realtimeInput frame carrying raw 16 kHz PCM.
func sendPCM(t *testing.T, c *websocket.Conn, pcm []byte) {
	t.Helper()
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{
		MediaChunks: []Blob{{
			MimeType: InputMIMEType,
			Data:     base64.StdEncoding.EncodeToString(pcm),
		}},
	}}))
}

func speechFrames(n int, amp float64) []byte {
	var b []byte
	for i := 0; i < n; i++ {
		b = append(b, pcmFrame(amp)...)
	}
	return b
}

func silenceFrames(n int) []byte { return make([]byte, n*640) }

// TestServerAnswersWhenVADFindsTheUtterance: no activityStart/activityEnd. The
// endpointer opens the turn on speech and commits it after the hangover, the
// way Gemini's own server-side VAD behaves.
func TestServerAnswersWhenVADFindsTheUtterance(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns:   []ScriptTurn{{UserTranscript: "你好", AssistantText: "你好呀", AudioMS: 60}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	// 200 ms of speech, then 1.8 s of silence; the hangover is 1.6 s.
	sendPCM(t, c, append(speechFrames(10, 0.1), silenceFrames(90)...))

	var userText, assistantText strings.Builder
	sawAudio := false
	for {
		ev := readEvent(t, c)
		if ev.UsageMetadata != nil {
			continue
		}
		require.NotNil(t, ev.ServerContent, "unexpected frame: %+v", ev)
		sc := ev.ServerContent
		if sc.InputTranscription != nil {
			userText.WriteString(sc.InputTranscription.Text)
		}
		if sc.OutputTranscription != nil {
			assistantText.WriteString(sc.OutputTranscription.Text)
		}
		if sc.ModelTurn != nil {
			sawAudio = true
		}
		if sc.TurnComplete {
			break
		}
	}
	require.Equal(t, "你好", userText.String())
	require.Equal(t, "你好呀", assistantText.String())
	require.True(t, sawAudio, "the reply must carry audio")
}

// TestServerVADBargesInOnSpeech: while the assistant is speaking, speech over
// the learned echo interrupts the reply even though the client never sent
// activityStart.
func TestServerVADBargesInOnSpeech(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns:   []ScriptTurn{{UserTranscript: "u", AssistantText: "a long reply", AudioMS: 10000}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	sendPCM(t, c, append(speechFrames(10, 0.1), silenceFrames(90)...))

	// Wait until the reply is actually playing out.
	for {
		ev := readEvent(t, c)
		if ev.ServerContent != nil && ev.ServerContent.ModelTurn != nil {
			break
		}
	}

	// 400 ms of room noise calibrate the echo reference; then 400 ms of speech
	// is well over the 240 ms barge-in bar.
	sendPCM(t, c, append(silenceFrames(20), speechFrames(20, 0.1)...))

	for {
		ev := readEvent(t, c)
		if ev.ServerContent != nil && ev.ServerContent.Interrupted {
			return
		}
	}
}

// bargeVADEngine streams one long reply and reports a partial only after the
// test queues one, so the test controls when recognition "hears" the caller.
type bargeVADEngine struct {
	started   chan struct{}
	committed chan struct{}
	release   chan struct{}

	mu          sync.Mutex
	nextPartial string
	cancelled   bool
}

func newBargeVADEngine() *bargeVADEngine {
	return &bargeVADEngine{
		started:   make(chan struct{}),
		committed: make(chan struct{}, 2),
		release:   make(chan struct{}),
	}
}

func (e *bargeVADEngine) PushAudio(ctx context.Context, _ []byte, sink Sink) error {
	e.mu.Lock()
	text := e.nextPartial
	e.nextPartial = ""
	e.mu.Unlock()
	if text == "" {
		return nil
	}
	return sink.UserTranscription(ctx, text, false)
}

func (e *bargeVADEngine) CommitUserTurn(context.Context, Sink) (string, error) {
	select {
	case e.committed <- struct{}{}:
	default:
	}
	return "", nil
}

func (e *bargeVADEngine) Respond(ctx context.Context, _ string, sink Sink) error {
	close(e.started)
	if err := sink.Audio(ctx, make([]byte, 960)); err != nil {
		return err
	}
	select {
	case <-e.release:
		return sink.TurnComplete(ctx)
	case <-ctx.Done():
		e.mu.Lock()
		e.cancelled = true
		e.mu.Unlock()
		return ctx.Err()
	}
}

func (e *bargeVADEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *bargeVADEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *bargeVADEngine) Close() error                              { return nil }
func (e *bargeVADEngine) ReportsPartials() bool                     { return true }

func (e *bargeVADEngine) queuePartial(text string) {
	e.mu.Lock()
	e.nextPartial = text
	e.mu.Unlock()
}

func (e *bargeVADEngine) wasCancelled() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.cancelled
}

func newBargeServer(t *testing.T, engine Engine) *httptest.Server {
	t.Helper()
	srv := &Server{
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
		Engine: func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	return ts
}

// startHeldReply starts one assistant reply and waits until its first audio
// frame is audible, which is when the endpointer raises its barge-in bar.
func startHeldReply(t *testing.T, c *websocket.Conn, engine *bargeVADEngine) {
	t.Helper()
	require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
		Turns:        []Content{{Role: "user", Parts: []Part{{Text: "讲个故事"}}}},
		TurnComplete: true,
	}}))
	select {
	case <-engine.started:
	case <-time.After(2 * time.Second):
		t.Fatal("the reply never started")
	}
	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.ModelTurn != nil {
			return
		}
	}
}

// TestServerConfirmsBargeInByRecognition: energy opens a barge candidate over
// the reply, but the interruption waits for a recognized word. Until then the
// caller may still be a cough.
func TestServerConfirmsBargeInByRecognition(t *testing.T) {
	engine := newBargeVADEngine()
	c := dial(t, newBargeServer(t, engine), "", nil)
	setupSession(t, c)
	startHeldReply(t, c, engine)

	// 600 ms of speech: 15 frames of echo calibration, then the 12-frame bar.
	sendPCM(t, c, speechFrames(30, 0.1))
	time.Sleep(200 * time.Millisecond)
	require.False(t, engine.wasCancelled(), "energy alone must not interrupt the reply")

	engine.queuePartial("你好")
	sendPCM(t, c, speechFrames(1, 0.1))

	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "recognition never confirmed the barge-in")
		if sc := ev.ServerContent; sc != nil && sc.Interrupted {
			require.Eventually(t, engine.wasCancelled, time.Second, 10*time.Millisecond)
			return
		}
	}
}

// TestServerDropsABargeCandidateRecognitionNeverConfirmed: the candidate was
// room noise. The reply must keep playing, and the empty finalization must not
// close the turn with a stray turnComplete.
func TestServerDropsABargeCandidateRecognitionNeverConfirmed(t *testing.T) {
	engine := newBargeVADEngine()
	c := dial(t, newBargeServer(t, engine), "", nil)
	setupSession(t, c)
	startHeldReply(t, c, engine)

	// Speech opens the candidate; no partial ever follows. The 1.6 s hangover
	// then finalizes it.
	sendPCM(t, c, speechFrames(30, 0.1))
	sendPCM(t, c, silenceFrames(80))

	select {
	case <-engine.committed:
	case <-time.After(2 * time.Second):
		t.Fatal("the candidate was never finalized")
	}
	time.Sleep(100 * time.Millisecond)
	require.False(t, engine.wasCancelled(), "a noise candidate must not cancel the reply")

	close(engine.release)
	for {
		ev := readEvent(t, c)
		sc := ev.ServerContent
		if sc == nil {
			continue
		}
		require.False(t, sc.Interrupted, "a noise candidate must not interrupt the reply")
		if sc.TurnComplete {
			return
		}
	}
}

// TestServerIgnoresALateClientEnd: a client streaming without activity markers
// may still send audioStreamEnd. The VAD already committed and answered the
// utterance, so the late end must not commit an empty turn of its own — that
// writes a turnComplete into whatever the caller is doing next.
func TestServerIgnoresALateClientEnd(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns:   []ScriptTurn{{UserTranscript: "你好", AssistantText: "你好呀", AudioMS: 60}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	sendPCM(t, c, append(speechFrames(10, 0.1), silenceFrames(90)...))

	// Drain the whole VAD turn.
	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			break
		}
	}

	// The client's own stream end arrives long after the server ended the turn.
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{AudioStreamEnd: true}}))

	// A second, empty commit would answer immediately with a turnComplete.
	require.NoError(t, c.SetReadDeadline(time.Now().Add(300*time.Millisecond)))
	for {
		var ev ServerEvent
		if err := c.ReadJSON(&ev); err != nil {
			return
		}
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			t.Fatal("the late client end committed an empty turn")
		}
	}
}

// orderEngine records the order of a cancelled turn's history write and the
// next turn's request. The server must not let the next turn overtake the
// unwinding one.
type orderEngine struct {
	mu      sync.Mutex
	events  []string
	started chan struct{}
}

func (e *orderEngine) add(event string) {
	e.mu.Lock()
	e.events = append(e.events, event)
	e.mu.Unlock()
}

func (e *orderEngine) PushAudio(context.Context, []byte, Sink) error        { return nil }
func (e *orderEngine) CommitUserTurn(context.Context, Sink) (string, error) { return "", nil }
func (e *orderEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *orderEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *orderEngine) Close() error                              { return nil }

func (e *orderEngine) Respond(ctx context.Context, text string, sink Sink) error {
	if text == "first" {
		e.add("first entered")
		close(e.started)
		<-ctx.Done()
		// The real pipeline records the words it already spoke here, after the
		// barge-in cancelled it.
		time.Sleep(50 * time.Millisecond)
		e.add("first recorded")
		return ctx.Err()
	}
	e.add("second entered")
	return sink.TurnComplete(ctx)
}

func TestServerLetsACancelledTurnRecordBeforeTheNextStarts(t *testing.T) {
	engine := &orderEngine{started: make(chan struct{})}
	srv := &Server{
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
		Engine: func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	sendText := func(text string) {
		require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
			Turns:        []Content{{Role: "user", Parts: []Part{{Text: text}}}},
			TurnComplete: true,
		}}))
	}
	sendText("first")
	select {
	case <-engine.started:
	case <-time.After(2 * time.Second):
		t.Fatal("the first turn did not start")
	}
	sendText("second")

	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			break
		}
	}

	engine.mu.Lock()
	events := append([]string(nil), engine.events...)
	engine.mu.Unlock()
	require.Equal(t, []string{"first entered", "first recorded", "second entered"}, events,
		"the next turn must wait for the cancelled one to record what it said")
}

// slowCommitEngine blocks the recognizer's final pass and counts the audio that
// still reaches it while the final is stuck.
type slowCommitEngine struct {
	mu      sync.Mutex
	pushed  int
	started chan struct{}
	release chan struct{}
	// text is the final transcript the "recognizer" returns. Empty means it
	// found nothing, which commits an empty turn.
	text string
}

func (e *slowCommitEngine) PushAudio(context.Context, []byte, Sink) error {
	e.mu.Lock()
	e.pushed++
	e.mu.Unlock()
	return nil
}

func (e *slowCommitEngine) CommitUserTurn(ctx context.Context, sink Sink) (string, error) {
	close(e.started)
	<-e.release
	if e.text == "" {
		return "", nil
	}
	if err := sink.UserTranscription(ctx, e.text, true); err != nil {
		return "", err
	}
	return e.text, nil
}

func (e *slowCommitEngine) Respond(ctx context.Context, text string, sink Sink) error {
	if err := sink.AssistantTranscription(ctx, "回答:"+text); err != nil {
		return err
	}
	if err := sink.Audio(ctx, make([]byte, 480)); err != nil {
		return err
	}
	return sink.TurnComplete(ctx)
}

// scriptedCommitEngine scripts one transcript per commit and gates each final
// on its own channel, so a test can reproduce overlapping commits: a real
// utterance still finalizing while the page has already opened another turn on
// room noise.
type scriptedCommitEngine struct {
	mu      sync.Mutex
	lines   []string
	gates   []chan struct{}
	next    int
	entered chan int
	replies chan string
	// respondGate, when set, holds every reply before its first audio frame:
	// the LLM's think time, when the caller has heard nothing yet.
	respondGate chan struct{}
}

func newScriptedCommitEngine(lines ...string) *scriptedCommitEngine {
	e := &scriptedCommitEngine{
		lines:   lines,
		gates:   make([]chan struct{}, len(lines)),
		entered: make(chan int, len(lines)),
		replies: make(chan string, len(lines)+1),
	}
	for i := range e.gates {
		e.gates[i] = make(chan struct{})
	}
	return e
}

func (e *scriptedCommitEngine) CommitUserTurn(ctx context.Context, sink Sink) (string, error) {
	e.mu.Lock()
	i := e.next
	e.next++
	text := e.lines[i]
	gate := e.gates[i]
	e.mu.Unlock()

	e.entered <- i
	select {
	case <-gate:
	case <-ctx.Done():
		return "", ctx.Err()
	}
	if text != "" {
		if err := sink.UserTranscription(ctx, text, true); err != nil {
			return "", err
		}
	}
	return text, nil
}

// release lets commit i's recognizer final return.
func (e *scriptedCommitEngine) release(i int) { close(e.gates[i]) }

func (e *scriptedCommitEngine) PushAudio(context.Context, []byte, Sink) error { return nil }
func (e *scriptedCommitEngine) Respond(ctx context.Context, text string, sink Sink) error {
	e.replies <- text
	if e.respondGate != nil {
		select {
		case <-e.respondGate:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	if err := sink.AssistantTranscription(ctx, "回答:"+text); err != nil {
		return err
	}
	if err := sink.Audio(ctx, make([]byte, 480)); err != nil {
		return err
	}
	return sink.TurnComplete(ctx)
}
func (e *scriptedCommitEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *scriptedCommitEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *scriptedCommitEngine) Close() error                              { return nil }

func newScriptedServer(t *testing.T, engine Engine) *httptest.Server {
	t.Helper()
	srv := &Server{
		Logger:          slog.New(slog.NewTextHandler(io.Discard, nil)),
		DisableEndpoint: true,
		Engine:          func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	return ts
}

// speakOneUtterance brackets one caller turn the way the demo page does.
func speakOneUtterance(t *testing.T, c *websocket.Conn) {
	t.Helper()
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendPCM(t, c, make([]byte, 320))
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))
}

// TestServerAnswersATurnOvertakenByNoise reproduces the session where the
// caller asked "那他们退出了吗？" and the page immediately opened another turn on
// room noise: the noise turn recognized nothing, and the question went
// unanswered. An empty final is the proof that no caller turn existed, so the
// held answer has to be spoken.
func TestServerAnswersATurnOvertakenByNoise(t *testing.T) {
	engine := newScriptedCommitEngine("那他们退出了吗？", "")
	ts := newScriptedServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	speakOneUtterance(t, c)
	require.Equal(t, 0, <-engine.entered, "the question starts finalizing")
	speakOneUtterance(t, c)
	require.Equal(t, 1, <-engine.entered, "the noise turn starts finalizing")

	// The noise turn commits empty while the real final is still in flight.
	engine.release(1)
	engine.release(0)

	require.NoError(t, c.SetReadDeadline(time.Now().Add(3*time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "the held answer never arrived")
		if sc := ev.ServerContent; sc != nil && sc.OutputTranscription != nil &&
			sc.OutputTranscription.Text == "回答:那他们退出了吗？" {
			return
		}
	}
}

// TestServerAnswersATurnCancelledBeforeItsAudio: the reply is still being
// generated—the caller has heard nothing—when the page opens another turn on
// room noise, and that activityStart interrupts it. The noise recognizes
// nothing, so the question must be answered anyway.
func TestServerAnswersATurnCancelledBeforeItsAudio(t *testing.T) {
	engine := newScriptedCommitEngine("北京有什么旅游景点？", "")
	engine.respondGate = make(chan struct{})
	ts := newScriptedServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	speakOneUtterance(t, c)
	require.Equal(t, 0, <-engine.entered)
	engine.release(0)
	require.Equal(t, "北京有什么旅游景点？", <-engine.replies,
		"the reply starts before the noise turn opens")

	speakOneUtterance(t, c)
	require.Equal(t, 1, <-engine.entered)
	engine.release(1)
	close(engine.respondGate)

	require.NoError(t, c.SetReadDeadline(time.Now().Add(3*time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "the interrupted question was never answered")
		if sc := ev.ServerContent; sc != nil && sc.OutputTranscription != nil &&
			sc.OutputTranscription.Text == "回答:北京有什么旅游景点？" {
			return
		}
	}
}

// TestServerKeepsTheNewestHeldTranscriptWhenFinalizersFinishOutOfOrder: two
// voice finalizers are superseded by a newer noise utterance, and the newer one
// finishes first. The older final arriving later must not overwrite the newer
// held text and answer the wrong question.
func TestServerKeepsTheNewestHeldTranscriptWhenFinalizersFinishOutOfOrder(t *testing.T) {
	engine := newScriptedCommitEngine("第一个问题", "第二个问题", "")
	ts := newScriptedServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	speakOneUtterance(t, c)
	require.Equal(t, 0, <-engine.entered)
	speakOneUtterance(t, c)
	require.Equal(t, 1, <-engine.entered)
	speakOneUtterance(t, c)
	require.Equal(t, 2, <-engine.entered)

	// The newer utterance finalizes first and is held; the older one arrives
	// after it and must be dropped.
	engine.release(1)
	<-time.After(50 * time.Millisecond)
	engine.release(0)
	<-time.After(50 * time.Millisecond)
	// The third utterance was room noise: the held answer is spoken.
	engine.release(2)

	require.Equal(t, "第二个问题", <-engine.replies)
	select {
	case wrong := <-engine.replies:
		t.Fatalf("an older held question must not answer, got %q", wrong)
	case <-time.After(300 * time.Millisecond):
	}
}

// TestServerTypedTurnSupersedesAVoiceFinalizer: the caller sends text while a
// voice utterance is still finalizing. The typed turn owns the conversation, so
// the slow voice finalizer must not answer after it.
func TestServerTypedTurnSupersedesAVoiceFinalizer(t *testing.T) {
	engine := newScriptedCommitEngine("语音问题")
	ts := newScriptedServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	speakOneUtterance(t, c)
	require.Equal(t, 0, <-engine.entered)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{Text: "打字问题"}}))
	require.Equal(t, "打字问题", <-engine.replies)

	// Let the typed turn finish so a stale voice reply would have nowhere to wait.
	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			break
		}
	}

	engine.release(0)
	select {
	case late := <-engine.replies:
		t.Fatalf("a voice reply superseded by the typed turn must not answer, got %q", late)
	case <-time.After(300 * time.Millisecond):
	}
}

// preparingCommitEngine exposes the optional UserTurnCommitter capability so a
// server test can assert the recognizer is detached synchronously on commit.
type preparingCommitEngine struct {
	*scriptedCommitEngine
	prepared chan struct{}
}

func (e *preparingCommitEngine) PrepareUserTurnCommit() func(context.Context, Sink) (string, error) {
	e.prepared <- struct{}{}
	return e.scriptedCommitEngine.CommitUserTurn
}

func TestServerDetachesTheRecognizerBeforeFinalizingOffTheReader(t *testing.T) {
	base := newScriptedCommitEngine("你好")
	engine := &preparingCommitEngine{scriptedCommitEngine: base, prepared: make(chan struct{}, 1)}
	ts := newScriptedServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	speakOneUtterance(t, c)
	select {
	case <-engine.prepared:
	case <-time.After(2 * time.Second):
		t.Fatal("the server did not detach the recognition stream on commit")
	}
	base.release(0)
	require.Equal(t, "你好", <-base.replies)
}

// TestServerDropsAHeldTurnWhenTheNextOneSpeaks: if the utterance that overtook
// a commit really does hold speech, the held one is stale and must stay
// unspoken — only the caller's latest words are answered.
func TestServerDropsAHeldTurnWhenTheNextOneSpeaks(t *testing.T) {
	engine := newScriptedCommitEngine("第一个问题", "第二个问题")
	ts := newScriptedServer(t, engine)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	speakOneUtterance(t, c)
	require.Equal(t, 0, <-engine.entered)
	speakOneUtterance(t, c)
	require.Equal(t, 1, <-engine.entered)

	engine.release(1)
	require.Equal(t, "第二个问题", <-engine.replies, "the newer utterance answers")
	engine.release(0)

	// Nothing that answers the overtaken question may follow.
	require.NoError(t, c.SetReadDeadline(time.Now().Add(500*time.Millisecond)))
	for {
		var ev ServerEvent
		if err := c.ReadJSON(&ev); err != nil {
			return
		}
		if sc := ev.ServerContent; sc != nil && sc.OutputTranscription != nil {
			require.NotEqual(t, "回答:第一个问题", sc.OutputTranscription.Text,
				"a question overtaken by a real utterance must not be answered")
		}
	}
}

func (e *slowCommitEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *slowCommitEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *slowCommitEngine) Close() error                              { return nil }

func (e *slowCommitEngine) pushes() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.pushed
}

func newSlowCommitServer(t *testing.T) (*slowCommitEngine, *httptest.Server) {
	t.Helper()
	engine := &slowCommitEngine{started: make(chan struct{}), release: make(chan struct{}), text: "你说了什么"}
	srv := &Server{
		Logger:          slog.New(slog.NewTextHandler(io.Discard, nil)),
		DisableEndpoint: true,
		Engine:          func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	return engine, ts
}

// TestServerKeepsReadingWhileTheTurnFinalizes: a stalled recognizer final must
// not hold the microphone stream. The reader keeps feeding the engine, and the
// committed turn still answers once the vendor comes back.
func TestServerKeepsReadingWhileTheTurnFinalizes(t *testing.T) {
	engine, ts := newSlowCommitServer(t)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendPCM(t, c, make([]byte, 320))
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	select {
	case <-engine.started:
	case <-time.After(2 * time.Second):
		t.Fatal("the commit never started")
	}
	before := engine.pushes()

	// The caller keeps streaming while the final is stuck.
	sendPCM(t, c, make([]byte, 320))
	require.Eventually(t, func() bool { return engine.pushes() > before }, time.Second, 10*time.Millisecond,
		"audio must reach the engine while the recognizer finalizes")

	close(engine.release)
	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			return
		}
	}
}

// TestServerDropsTheReplyOfASupersededCommit: the caller starts a new utterance
// while the previous final is still in flight. The transcript is delivered, but
// the reply would answer an utterance the caller has already moved past.
func TestServerDropsTheReplyOfASupersededCommit(t *testing.T) {
	engine, ts := newSlowCommitServer(t)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendPCM(t, c, make([]byte, 320))
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))
	select {
	case <-engine.started:
	case <-time.After(2 * time.Second):
		t.Fatal("the commit never started")
	}
	before := engine.pushes()

	// The caller starts talking again. The frame after it proves the reader
	// processed the new utterance before we release the final.
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendPCM(t, c, make([]byte, 320))
	require.Eventually(t, func() bool { return engine.pushes() > before }, time.Second, 10*time.Millisecond)

	close(engine.release)

	// The late final is still reported as the user's transcript...
	sawTranscript := false
	require.NoError(t, c.SetReadDeadline(time.Now().Add(300*time.Millisecond)))
	for {
		var ev ServerEvent
		if err := c.ReadJSON(&ev); err != nil {
			break
		}
		if sc := ev.ServerContent; sc != nil {
			if sc.InputTranscription != nil && sc.InputTranscription.Text == "你说了什么" {
				sawTranscript = true
			}
			require.Nil(t, sc.OutputTranscription, "a superseded turn must not speak")
			require.Nil(t, sc.ModelTurn, "a superseded turn must not carry audio")
			require.False(t, sc.TurnComplete, "a superseded turn must not complete")
		}
	}
	require.True(t, sawTranscript, "the final transcript still belongs to the caller")
}

// TestServerDropsTheEmptyTurnOfASupersededCommit: an empty final that arrives
// after the caller already moved on must not emit a turnComplete either. A
// stray boundary frame would end the next turn on the client.
func TestServerDropsTheEmptyTurnOfASupersededCommit(t *testing.T) {
	engine, ts := newSlowCommitServer(t)
	engine.text = ""
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendPCM(t, c, make([]byte, 320))
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))
	select {
	case <-engine.started:
	case <-time.After(2 * time.Second):
		t.Fatal("the commit never started")
	}
	before := engine.pushes()

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendPCM(t, c, make([]byte, 320))
	require.Eventually(t, func() bool { return engine.pushes() > before }, time.Second, 10*time.Millisecond)
	close(engine.release)

	require.NoError(t, c.SetReadDeadline(time.Now().Add(300*time.Millisecond)))
	for {
		var ev ServerEvent
		if err := c.ReadJSON(&ev); err != nil {
			break
		}
		if sc := ev.ServerContent; sc != nil {
			require.False(t, sc.TurnComplete, "an abandoned empty turn must not complete")
			require.Nil(t, sc.OutputTranscription, "an abandoned empty turn must not speak")
		}
	}
}

// blockingFinalizeEngine never finishes its recognition pass on its own; it only
// returns when the context budget expires.
type blockingFinalizeEngine struct {
	started chan struct{}
	respond int
}

func (e *blockingFinalizeEngine) PushAudio(context.Context, []byte, Sink) error { return nil }

func (e *blockingFinalizeEngine) CommitUserTurn(ctx context.Context, _ Sink) (string, error) {
	close(e.started)
	<-ctx.Done()
	return "", ctx.Err()
}

func (e *blockingFinalizeEngine) Respond(context.Context, string, Sink) error {
	e.respond++
	return nil
}

func (e *blockingFinalizeEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *blockingFinalizeEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *blockingFinalizeEngine) Close() error                              { return nil }

// commitErrorEngine recognizes a final line but reports a client-facing
// transcript error, like a finalizer whose deadline expired after the
// recognizer had already returned words.
type commitErrorEngine struct {
	gotText string
}

func (e *commitErrorEngine) PushAudio(context.Context, []byte, Sink) error { return nil }

func (e *commitErrorEngine) CommitUserTurn(context.Context, Sink) (string, error) {
	return "你好", errors.New("final transcript report failed")
}

func (e *commitErrorEngine) Respond(ctx context.Context, userText string, sink Sink) error {
	e.gotText = userText
	if err := sink.AssistantTranscription(ctx, "你好呀"); err != nil {
		return err
	}
	return sink.TurnComplete(ctx)
}
func (e *commitErrorEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *commitErrorEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *commitErrorEngine) Close() error                              { return nil }

// TestServerAnswersAFinalTranscriptWhoseReportFailed: CommitUserTurn can return
// both words and an error (the client-facing transcript report failed after
// recognition). The server must still answer the recognized turn rather than
// close it as empty.
func TestServerAnswersAFinalTranscriptWhoseReportFailed(t *testing.T) {
	engine := &commitErrorEngine{}
	srv := &Server{
		Logger:          slog.New(slog.NewTextHandler(io.Discard, nil)),
		DisableEndpoint: true,
		Engine:          func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendPCM(t, c, make([]byte, 320))
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	sawReply := false
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev))
		if sc := ev.ServerContent; sc != nil {
			if sc.OutputTranscription != nil && sc.OutputTranscription.Text == "你好呀" {
				sawReply = true
			}
			if sc.TurnComplete {
				break
			}
		}
	}
	require.Equal(t, "你好", engine.gotText, "recognized words must reach Respond despite the report error")
	require.True(t, sawReply, "the client must receive the assistant reply")
}

// TestServerBoundsTheFinalizer: a recognizer that never returns must not leave
// the turn hanging. Once the budget expires the server closes the turn so the
// client can speak again.
func TestServerBoundsTheFinalizer(t *testing.T) {
	engine := &blockingFinalizeEngine{started: make(chan struct{})}
	srv := &Server{
		Logger:                  slog.New(slog.NewTextHandler(io.Discard, nil)),
		DisableEndpoint:         true,
		UserTurnFinalizeTimeout: 50 * time.Millisecond,
		Engine:                  func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendPCM(t, c, make([]byte, 320))
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))
	select {
	case <-engine.started:
	case <-time.After(2 * time.Second):
		t.Fatal("the commit never started")
	}

	// The budget is 50 ms; well inside a second the turn must be closed.
	require.NoError(t, c.SetReadDeadline(time.Now().Add(time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "a stalled finalizer must still close the turn")
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			require.Zero(t, engine.respond, "an empty turn has nothing to answer")
			return
		}
	}
}

// TestServerIgnoresThinkTimeNoise: between the caller's pause and the reply's
// first audio nothing is playing. A cough in that gap must not barge in and
// cancel an answer the caller has never heard.
func TestServerIgnoresThinkTimeNoise(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  1500,
		Turns:   []ScriptTurn{{UserTranscript: "你好", AssistantText: "你好呀", AudioMS: 60}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	// 200 ms of speech, then 1.8 s of silence: the hangover commits the turn.
	sendPCM(t, c, append(speechFrames(10, 0.1), silenceFrames(90)...))

	// The committed transcript arrives before Respond starts; wait for it, then
	// let the reply enter its think time.
	for {
		ev := readEvent(t, c)
		sc := ev.ServerContent
		require.NotNil(t, sc, "unexpected frame: %+v", ev)
		require.False(t, sc.Interrupted)
		if sc.InputTranscription != nil && sc.InputTranscription.Text == "你好" {
			break
		}
	}
	time.Sleep(100 * time.Millisecond)

	// A streaming microphone keeps sending frames: silence burns the 300 ms
	// post-turn mute window, leaving a 60 ms cough well inside the 1.5 s think
	// time to hit the ordinary onset gate.
	sendPCM(t, c, silenceFrames(20))
	sendPCM(t, c, speechFrames(3, 0.1))

	require.NoError(t, c.SetReadDeadline(time.Now().Add(5*time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "the reply never completed")
		sc := ev.ServerContent
		if sc == nil {
			continue
		}
		require.False(t, sc.Interrupted, "think-time noise must not barge in")
		if sc.TurnComplete {
			return
		}
	}
}

// noPendingToolEngine reports that no function call is waiting, and holds its
// only reply open until the test releases it.
type noPendingToolEngine struct {
	started chan struct{}
	release chan struct{}
}

func (e *noPendingToolEngine) PushAudio(context.Context, []byte, Sink) error { return nil }

func (e *noPendingToolEngine) CommitUserTurn(context.Context, Sink) (string, error) {
	return "", nil
}

func (e *noPendingToolEngine) Respond(ctx context.Context, _ string, sink Sink) error {
	close(e.started)
	select {
	case <-e.release:
	case <-ctx.Done():
		return ctx.Err()
	}
	return sink.TurnComplete(ctx)
}

func (e *noPendingToolEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return ErrNoPendingToolCalls
}
func (e *noPendingToolEngine) HasPendingToolCalls() bool                 { return false }
func (e *noPendingToolEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *noPendingToolEngine) Close() error                              { return nil }

// TestServerIgnoresAToolResponseWithNoPendingCall: a duplicate result, or one
// for a call already closed because the caller spoke, must not cancel the
// answer the caller is listening to.
func TestServerIgnoresAToolResponseWithNoPendingCall(t *testing.T) {
	engine := &noPendingToolEngine{started: make(chan struct{}), release: make(chan struct{})}
	srv := &Server{
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
		Engine: func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{ClientContent: &ClientContent{
		Turns:        []Content{{Role: "user", Parts: []Part{{Text: "订会议室"}}}},
		TurnComplete: true,
	}}))
	select {
	case <-engine.started:
	case <-time.After(2 * time.Second):
		t.Fatal("the reply never started")
	}

	require.NoError(t, c.WriteJSON(ClientEvent{ToolResponse: &ToolResponse{
		FunctionResponses: []FunctionResponse{{ID: "c1", Name: "book"}},
	}}))
	// Let the reader process the response while the reply is still running.
	time.Sleep(200 * time.Millisecond)
	close(engine.release)

	// The reply must finish without an interruption frame in between.
	for {
		ev := readEvent(t, c)
		sc := ev.ServerContent
		if sc == nil {
			continue
		}
		require.False(t, sc.Interrupted, "a stale tool response cancelled the reply")
		if sc.TurnComplete {
			return
		}
	}
}

// pendingToolEngine still reports a pending tool call while its response turn
// waits, so a duplicate response frame arrives during the window before the
// first turn consumes the pending calls.
type pendingToolEngine struct {
	mu      sync.Mutex
	pending bool
	calls   int
	started chan struct{}
	release chan struct{}
}

func (e *pendingToolEngine) PushAudio(context.Context, []byte, Sink) error { return nil }
func (e *pendingToolEngine) CommitUserTurn(context.Context, Sink) (string, error) {
	return "", nil
}
func (e *pendingToolEngine) Respond(context.Context, string, Sink) error { return nil }
func (e *pendingToolEngine) SubmitToolResults(ctx context.Context, _ []FunctionResponse, sink Sink) error {
	e.mu.Lock()
	e.calls++
	e.mu.Unlock()
	close(e.started)
	select {
	case <-e.release:
	case <-ctx.Done():
		return ctx.Err()
	}
	e.mu.Lock()
	e.pending = false
	e.mu.Unlock()
	return sink.TurnComplete(ctx)
}
func (e *pendingToolEngine) HasPendingToolCalls() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.pending
}
func (e *pendingToolEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *pendingToolEngine) Close() error                              { return nil }
func (e *pendingToolEngine) callCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.calls
}

// TestServerIgnoresADuplicateToolResponse: a second toolResponse arriving
// before the first turn has consumed the pending calls must be dropped instead
// of cancelling the valid reply.
func TestServerIgnoresADuplicateToolResponse(t *testing.T) {
	engine := &pendingToolEngine{
		pending: true,
		started: make(chan struct{}),
		release: make(chan struct{}),
	}
	srv := &Server{
		Logger:          slog.New(slog.NewTextHandler(io.Discard, nil)),
		DisableEndpoint: true,
		Engine:          func(context.Context, *Setup) (Engine, error) { return engine, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	for i := 0; i < 2; i++ {
		require.NoError(t, c.WriteJSON(ClientEvent{ToolResponse: &ToolResponse{
			FunctionResponses: []FunctionResponse{{ID: "c1", Name: "book"}},
		}}))
		if i == 0 {
			select {
			case <-engine.started:
			case <-time.After(2 * time.Second):
				t.Fatal("the tool response turn never started")
			}
		}
	}
	// Give the reader time to process the duplicate while the first is open.
	time.Sleep(200 * time.Millisecond)
	close(engine.release)

	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	for {
		ev := readEvent(t, c)
		sc := ev.ServerContent
		if sc == nil {
			continue
		}
		require.False(t, sc.Interrupted, "a duplicate tool response cancelled the reply")
		if sc.TurnComplete {
			break
		}
	}
	require.Equal(t, 1, engine.callCount(), "the duplicate response must not start a second turn")
	require.False(t, engine.HasPendingToolCalls())
}

// TestNewHandleIsURLSafeAndUnique: the handle travels in JSON as a tool-call
// label; two calls in one session must not share one.
func TestNewHandleIsURLSafeAndUnique(t *testing.T) {
	seen := make(map[string]bool)
	for i := 0; i < 64; i++ {
		h := newHandle()
		require.NotEmpty(t, h)
		require.NotContains(t, h, "=")
		require.NotContains(t, h, "+")
		require.NotContains(t, h, "/")
		require.False(t, seen[h], "handles must not repeat")
		seen[h] = true
	}
}
