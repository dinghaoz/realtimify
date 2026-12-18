package realtimify

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

// fakeTTSServer speaks the bidirection TTS protocol: one connection handshake,
// then any number of sessions on that connection.
type fakeTTSServer struct {
	upgrader websocket.Upgrader

	mu      sync.Mutex
	dials   int
	events  []int32
	cancels int
}

const fakeTTSChunk = 320

func (f *fakeTTSServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	c, err := f.upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	defer func() { _ = c.Close() }()

	f.mu.Lock()
	f.dials++
	f.mu.Unlock()

	var sid, prev string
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
			if err := writeFakeTTSEvent(c, volcEventSessionStart, sid, nil); err != nil {
				return
			}
		case volcEventFinishSession:
			// A frame the vendor sent for an earlier session must not be read as
			// this session's audio.
			if prev != "" && prev != sid {
				if err := writeFakeTTSEvent(c, volcEventTTSResponse, prev, []byte("stale")); err != nil {
					return
				}
			}
			for i := 0; i < 3; i++ {
				if err := writeFakeTTSEvent(c, volcEventTTSResponse, sid, bytes.Repeat([]byte{7}, fakeTTSChunk)); err != nil {
					return
				}
			}
			if err := writeFakeTTSEvent(c, volcEventSessionFinish, sid, nil); err != nil {
				return
			}
			prev = sid
		case volcEventCancelSession:
			f.mu.Lock()
			f.cancels++
			f.mu.Unlock()
		}
	}
}

func writeFakeTTSEvent(c *websocket.Conn, event int32, sid string, payload []byte) error {
	if payload == nil {
		payload = []byte("{}")
	}
	return c.WriteMessage(websocket.BinaryMessage,
		volcFrame(volcMsgFullServer, volcFlagWithEvent, event, sid, payload))
}

func newFakeTTS(t *testing.T) (*fakeTTSServer, *VolcTTS) {
	t.Helper()
	f := &fakeTTSServer{}
	ts := httptest.NewServer(f)
	t.Cleanup(ts.Close)
	endpoint := "ws" + strings.TrimPrefix(ts.URL, "http")
	return f, &VolcTTS{AppID: "app", AccessKey: "token", Voice: "voice", Endpoint: endpoint}
}

func (f *fakeTTSServer) snapshot() (dials int, events []int32, cancels int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.dials, append([]int32(nil), f.events...), f.cancels
}

// speakAll consumes one clause and returns the number of PCM bytes it got.
func speakAll(t *testing.T, tts *VolcTTS, ctx context.Context, text string) int {
	t.Helper()
	var n int
	require.NoError(t, SpeakText(ctx, tts, text, TTSOptions{SampleRate: 24000}, func(pcm []byte) error {
		n += len(pcm)
		return nil
	}))
	return n
}

// TestVolcTTSSpeaksClausesOnOneWarmConnection: a clean session leaves the
// connection usable, and the clauses are asked for in the vendor's order —
// text only after SessionStart, then FinishSession.
func TestVolcTTSSpeaksClausesOnOneWarmConnection(t *testing.T) {
	f, tts := newFakeTTS(t)
	defer func() { _ = tts.Close() }()

	require.Equal(t, 3*fakeTTSChunk, speakAll(t, tts, context.Background(), "第一句。"))
	// No close between clauses: the second clause reuses the connection but
	// still only hears its own audio (the fake sends a stale frame first).
	require.Equal(t, 3*fakeTTSChunk, speakAll(t, tts, context.Background(), "第二句。"))

	dials, events, _ := f.snapshot()
	require.Equal(t, 1, dials, "a clean session keeps the connection warm")
	require.Equal(t, []int32{
		volcEventStartConnection,
		volcEventStartSession, volcEventTaskRequest, volcEventFinishSession,
		volcEventStartSession, volcEventTaskRequest, volcEventFinishSession,
	}, events)
}

// TestVolcTTSStreamsMultipleTaskRequestsInOneSession is the protocol-level
// guardrail shared with BytePlus: one reply is one StartSession carrying all
// text fragments as TaskRequests, followed by one FinishSession.
func TestVolcTTSStreamsMultipleTaskRequestsInOneSession(t *testing.T) {
	f, tts := newFakeTTS(t)
	defer func() { _ = tts.Close() }()

	session, err := tts.Open(context.Background(), TTSOptions{SampleRate: 24000}, func([]byte) error { return nil })
	require.NoError(t, err)
	require.NoError(t, session.Write("To broaden your matches, "))
	require.NoError(t, session.Write("we could open up fully remote roles."))
	require.NoError(t, session.Finish())

	dials, events, _ := f.snapshot()
	require.Equal(t, 1, dials)
	require.Equal(t, []int32{
		volcEventStartConnection,
		volcEventStartSession,
		volcEventTaskRequest,
		volcEventTaskRequest,
		volcEventFinishSession,
	}, events, "the whole reply must be streamed in one session")
}

// TestVolcTTSBargeInDropsTheConnection: a callback that refuses audio (a
// barge-in) ends the session early. The vendor keeps sending frames nobody
// reads, so the connection cannot be reused — the next clause would see a stale
// SessionFinish and "speak" nothing. It has to reconnect instead.
func TestVolcTTSBargeInDropsTheConnection(t *testing.T) {
	f, tts := newFakeTTS(t)
	defer func() { _ = tts.Close() }()

	barged := errors.New("barged in")
	var first int
	err := SpeakText(context.Background(), tts, "很长的一句。", TTSOptions{SampleRate: 24000}, func(pcm []byte) error {
		first += len(pcm)
		if first >= fakeTTSChunk {
			return barged
		}
		return nil
	})
	require.ErrorIs(t, err, barged)

	require.Equal(t, 3*fakeTTSChunk, speakAll(t, tts, context.Background(), "第二句。"),
		"the clause after a barge-in has to speak")

	dials, _, cancels := f.snapshot()
	require.Equal(t, 2, dials, "the poisoned connection must not be reused")
	require.Equal(t, 1, cancels, "the cancelled session is released at the vendor")
}

// TestVolcTTSCancelledContextDropsTheConnection: the server-side barge-in path
// (the turn context dies while audio is streaming) must recover the same way.
func TestVolcTTSCancelledContextDropsTheConnection(t *testing.T) {
	f, tts := newFakeTTS(t)
	defer func() { _ = tts.Close() }()

	ctx, cancel := context.WithCancel(context.Background())
	err := SpeakText(ctx, tts, "很长的一句。", TTSOptions{SampleRate: 24000}, func([]byte) error {
		cancel()
		return ctx.Err()
	})
	require.Error(t, err)

	require.Equal(t, 3*fakeTTSChunk, speakAll(t, tts, context.Background(), "第二句。"))
	dials, _, _ := f.snapshot()
	require.Equal(t, 2, dials)
}

// TestVolcTTSSessionFailDropsTheConnection: a session-scope failure frame is an
// error, not a silent empty clause.
func TestVolcTTSSessionFailDropsTheConnection(t *testing.T) {
	f := &fakeTTSServer{upgrader: websocket.Upgrader{}}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := f.upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		for {
			_, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			msg, err := parseVolcMessage(data)
			if err != nil {
				return
			}
			switch msg.event {
			case volcEventStartConnection:
				_ = writeFakeTTSEvent(c, volcEventConnectionStart, "", nil)
			case volcEventStartSession:
				_ = c.WriteMessage(websocket.BinaryMessage,
					volcFrame(volcMsgFullServer, volcFlagWithEvent, volcEventSessionFail, msg.sessionID, []byte("quota exceeded")))
			}
		}
	}))
	defer ts.Close()

	tts := &VolcTTS{AppID: "app", AccessKey: "token", Voice: "voice",
		Endpoint: "ws" + strings.TrimPrefix(ts.URL, "http")}
	err := SpeakText(context.Background(), tts, "你好。", TTSOptions{}, func([]byte) error { return nil })
	require.ErrorContains(t, err, "quota exceeded")
}

func TestVolcTTSRequiresCredentials(t *testing.T) {
	err := SpeakText(context.Background(), &VolcTTS{}, "你好。", TTSOptions{}, func([]byte) error { return nil })
	require.ErrorContains(t, err, "appid/access token is empty")
}

// volcErrorFrame builds the vendor's error envelope: message type 0b1111, the
// code, the message length, then the message.
func volcErrorFrame(code uint32, message string) []byte {
	var buf bytes.Buffer
	buf.Write([]byte{0x11, volcMsgError << 4, 0x00, 0x00})
	_ = binary.Write(&buf, binary.BigEndian, code)
	_ = binary.Write(&buf, binary.BigEndian, uint32(len(message)))
	buf.WriteString(message)
	return buf.Bytes()
}

// TestParseVolcMessageKeepsTheErrorCodeAndMessage: the error envelope is
// code + length + message. Reading the message bytes as a payload length
// replaced every vendor error with a framing error.
func TestParseVolcMessageKeepsTheErrorCodeAndMessage(t *testing.T) {
	msg, err := parseVolcMessage(volcErrorFrame(45000001, "quota exceeded"))
	require.NoError(t, err)
	require.Equal(t, byte(volcMsgError), msg.msgType)
	require.Equal(t, uint32(45000001), msg.errorCode)
	require.Equal(t, "quota exceeded", string(msg.payload))
}

// TestVolcTTSSurfacesVendorError runs the same envelope through Speak: the
// caller must see the vendor's code and message.
func TestVolcTTSSurfacesVendorError(t *testing.T) {
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		for {
			_, data, err := c.ReadMessage()
			if err != nil {
				return
			}
			msg, err := parseVolcMessage(data)
			if err != nil {
				return
			}
			switch msg.event {
			case volcEventStartConnection:
				_ = writeFakeTTSEvent(c, volcEventConnectionStart, "", nil)
			case volcEventStartSession:
				_ = c.WriteMessage(websocket.BinaryMessage, volcErrorFrame(45000001, "quota exceeded"))
				return
			}
		}
	}))
	t.Cleanup(ts.Close)

	tts := &VolcTTS{AppID: "app", AccessKey: "token", Voice: "voice",
		Endpoint: "ws" + strings.TrimPrefix(ts.URL, "http")}
	err := SpeakText(context.Background(), tts, "你好。", TTSOptions{}, func([]byte) error { return nil })
	require.ErrorContains(t, err, "45000001")
	require.ErrorContains(t, err, "quota exceeded")
}

// TestVolcParsersRejectABadHeaderLength: the header word count is vendor input;
// a frame that declares more header than it carries used to panic on the slice.
func TestVolcParsersRejectABadHeaderLength(t *testing.T) {
	frame := []byte{0x1f, 0x90, 0x10, 0x00} // 15 header words in a 4-byte frame
	_, err := parseVolcMessage(frame)
	require.Error(t, err)
	_, _, _, _, err = parseVolcASRResponse(frame)
	require.Error(t, err)
}
