package realtimify

import (
	"context"
	"encoding/binary"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

// saucErrorFrame builds the vendor's error envelope: header, code, size,
// payload. The code sits where normal frames put the payload length.
func saucErrorFrame(code uint32, payload []byte) []byte {
	frame := []byte{saucVersion, saucTypeError << 4, saucSerialization << 4, 0x00}
	var fields [8]byte
	binary.BigEndian.PutUint32(fields[0:], code)
	binary.BigEndian.PutUint32(fields[4:], uint32(len(payload)))
	return append(append(frame, fields[:]...), payload...)
}

// fakeSAUCServer answers one ASR stream; send runs after the client's setup
// frame has been read.
func fakeSAUCServer(t *testing.T, send func(*websocket.Conn)) *BytePlusASR {
	t.Helper()
	upgrader := websocket.Upgrader{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		send(conn)
		// Keep the stream open like the vendor does until the client leaves.
		for {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
	}))
	t.Cleanup(srv.Close)
	return &BytePlusASR{APIKey: "k", URL: "ws" + strings.TrimPrefix(srv.URL, "http")}
}

// shortFinalWait makes the final-transcript timeout observable in tests.
func shortFinalWait(t *testing.T) {
	t.Helper()
	previous := bytePlusASRFinalTimeout
	bytePlusASRFinalTimeout = 250 * time.Millisecond
	t.Cleanup(func() { bytePlusASRFinalTimeout = previous })
}

// TestBytePlusASRFinishFallsBackToTheLastPartial: the vendor can go quiet after
// the last audio frame. Finish must not block the session's frame loop forever;
// the newest partial is the answer.
func TestBytePlusASRFinishFallsBackToTheLastPartial(t *testing.T) {
	shortFinalWait(t)
	asr := fakeSAUCServer(t, func(conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucFrame(saucTypeServer, 0, saucSerialization, 0, []byte(`{"result":{"text":"你好呀"}}`)))
	})

	session, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	t.Cleanup(func() { _ = session.Close() })
	require.NoError(t, session.Push(context.Background(), []byte("audio")))

	started := time.Now()
	text, err := session.Finish(context.Background())
	require.NoError(t, err)
	require.Equal(t, "你好呀", text)
	require.Less(t, time.Since(started), 2*time.Second, "Finish must not wait for a frame that never comes")
}

// TestBytePlusASRLastFrameWithoutTextEndsTheTurn: a silent final frame still
// ends the utterance with whatever was recognized before it.
func TestBytePlusASRLastFrameWithoutTextEndsTheTurn(t *testing.T) {
	shortFinalWait(t)
	asr := fakeSAUCServer(t, func(conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucFrame(saucTypeServer, 0, saucSerialization, 0, []byte(`{"result":{"text":"你好"}}`)))
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucFrame(saucTypeServer, saucFlagLast, saucSerialization, 0, []byte(`{"result":{"text":""}}`)))
	})

	session, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	t.Cleanup(func() { _ = session.Close() })
	require.NoError(t, session.Push(context.Background(), []byte("audio")))

	started := time.Now()
	text, err := session.Finish(context.Background())
	require.NoError(t, err)
	require.Equal(t, "你好", text)
	require.Less(t, time.Since(started), 200*time.Millisecond,
		"the final frame ends the turn instead of waiting for a partial that will not change")
}

// TestBytePlusASRSocketDeathMidUtteranceIsAnError: when the vendor drops the
// stream while the user is still speaking, Finish used to return the newest
// partial as a complete transcript with a nil error — the rest of the sentence
// vanished silently.
func TestBytePlusASRSocketDeathMidUtteranceIsAnError(t *testing.T) {
	asr := fakeSAUCServer(t, func(conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucFrame(saucTypeServer, 0, saucSerialization, 0, []byte(`{"result":{"text":"你好"}}`)))
		_ = conn.Close() // the vendor goes away before the definite frame
	})

	handle, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	session := handle.(*ASRSession)
	t.Cleanup(func() { _ = session.Close() })
	// The push may already fail on the closed socket; the transcript is what
	// this test is about.
	_ = session.Push(context.Background(), []byte("audio"))
	require.Eventually(t, func() bool { return session.Err() != nil }, 2*time.Second, 10*time.Millisecond)

	text, err := session.Finish(context.Background())
	require.Error(t, err, "a dead socket is not a transcript")
	require.Equal(t, "你好", text, "the newest partial is still the best answer")
}

// TestBytePlusASRSignalsTheEndOfAnUtterance: a definite utterance means the
// vendor heard the end of the caller's speech, before any final packet is sent.
// The session exposes it so the server can close the turn instead of waiting
// out its own silence hangover.
func TestBytePlusASRSignalsTheEndOfAnUtterance(t *testing.T) {
	asr := fakeSAUCServer(t, func(conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucFrame(saucTypeServer, 0, saucSerialization, 0,
				[]byte(`{"result":{"text":"把灯打开","utterances":[{"text":"把灯打开","definite":true}]}}`)))
	})

	handle, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	session := handle.(*ASRSession)
	t.Cleanup(func() { _ = session.Close() })
	require.NoError(t, session.Push(context.Background(), []byte("audio")))

	select {
	case <-session.Ended():
	case <-time.After(2 * time.Second):
		t.Fatal("a definite result must signal the end of the utterance")
	}
	require.Equal(t, "把灯打开", session.LastText())
}

// TestBytePlusASRSocketDeathIsNotAnEndOfUtterance: an utterance that failed is
// not one the vendor decided had ended. Reporting it as one would make the
// server commit a half-recognized sentence as if the caller had stopped.
func TestBytePlusASRSocketDeathIsNotAnEndOfUtterance(t *testing.T) {
	asr := fakeSAUCServer(t, func(conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucFrame(saucTypeServer, 0, saucSerialization, 0, []byte(`{"result":{"text":"你好"}}`)))
		_ = conn.Close()
	})

	handle, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	session := handle.(*ASRSession)
	t.Cleanup(func() { _ = session.Close() })
	_ = session.Push(context.Background(), []byte("audio"))
	require.Eventually(t, func() bool { return session.Err() != nil }, 2*time.Second, 10*time.Millisecond)

	select {
	case <-session.Ended():
		t.Fatal("a dead socket is not an end of utterance")
	case <-time.After(200 * time.Millisecond):
	}
}

// TestBytePlusASRANonDefiniteUtteranceIsNotAnEnd: a result frame can carry
// utterances that are still in progress. Only definite marks the end of the
// caller's speech; treating any utterance list as final would commit a
// sentence the caller is still saying.
func TestBytePlusASRANonDefiniteUtteranceIsNotAnEnd(t *testing.T) {
	asr := fakeSAUCServer(t, func(conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucFrame(saucTypeServer, 0, saucSerialization, 0,
				[]byte(`{"result":{"text":"你好","utterances":[{"text":"你好","definite":false}]}}`)))
	})

	handle, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	session := handle.(*ASRSession)
	t.Cleanup(func() { _ = session.Close() })
	require.NoError(t, session.Push(context.Background(), []byte("audio")))

	select {
	case <-session.Ended():
		t.Fatal("a non-definite utterance is not an end of utterance")
	case <-time.After(200 * time.Millisecond):
	}
	require.NoError(t, session.Err())
}

// TestBytePlusASRFinishAfterDefiniteReturnsTheTranscript: the early end commits
// the turn while the audio stream is still open, so Finish runs on a stream the
// vendor already finalized. It must return that transcript at once instead of
// waiting out the final-packet timeout.
func TestBytePlusASRFinishAfterDefiniteReturnsTheTranscript(t *testing.T) {
	asr := fakeSAUCServer(t, func(conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucFrame(saucTypeServer, 0, saucSerialization, 0,
				[]byte(`{"result":{"text":"把灯打开","utterances":[{"text":"把灯打开","definite":true}]}}`)))
	})

	handle, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	session := handle.(*ASRSession)
	t.Cleanup(func() { _ = session.Close() })
	require.NoError(t, session.Push(context.Background(), []byte("audio")))

	select {
	case <-session.Ended():
	case <-time.After(2 * time.Second):
		t.Fatal("the definite result must signal the end of the utterance")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	started := time.Now()
	text, err := session.Finish(ctx)
	require.NoError(t, err)
	require.Equal(t, "把灯打开", text)
	require.Less(t, time.Since(started), 500*time.Millisecond,
		"a definite transcript needs no second round trip")
}

// TestBytePlusASRErrorFrameKeepsTheVendorMessage: error frames carry a code
// before the payload length; reading the code as a length used to replace the
// vendor's message with a framing error.
func TestBytePlusASRErrorFrameKeepsTheVendorMessage(t *testing.T) {
	asr := fakeSAUCServer(t, func(conn *websocket.Conn) {
		_ = conn.WriteMessage(websocket.BinaryMessage,
			saucErrorFrame(45000001, []byte(`{"error":"requested resource not granted"}`)))
	})

	session, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	t.Cleanup(func() { _ = session.Close() })
	require.NoError(t, session.Push(context.Background(), []byte("audio")))

	_, err = session.Finish(context.Background())
	require.ErrorContains(t, err, "45000001")
	require.ErrorContains(t, err, "resource not granted")
}
