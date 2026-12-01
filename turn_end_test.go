package realtimify

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

// edgeEngine stands in for backends that have nothing to say: recognition
// returns an empty transcript, or the reply fails outright. Either way the
// turn must end, or a hands-free client waits in "thinking" forever.
type edgeEngine struct {
	transcript string
	respondErr error
}

func (e *edgeEngine) PushAudio(context.Context, []byte, Sink) error { return nil }
func (e *edgeEngine) CommitUserTurn(context.Context, Sink) (string, error) {
	return e.transcript, nil
}
func (e *edgeEngine) Respond(context.Context, string, Sink) error { return e.respondErr }
func (e *edgeEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}
func (e *edgeEngine) UpdateTools(context.Context, []Tool) error { return nil }
func (e *edgeEngine) Close() error                              { return nil }

func serverWithEngine(t *testing.T, eng Engine) *httptest.Server {
	t.Helper()
	srv := &Server{
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
		Engine: func(context.Context, *Setup) (Engine, error) { return eng, nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	return ts
}

// speakUtterance sends one complete caller turn: activityStart, audio, end.
func speakUtterance(t *testing.T, c *websocket.Conn) {
	t.Helper()
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))
}

// TestEmptyTranscriptStillCompletesTurn: the recognizer heard nothing, so no
// reply starts — but the client already ended its utterance, and the turn has
// to close or the UI stays in "thinking".
func TestEmptyTranscriptStillCompletesTurn(t *testing.T) {
	c := dial(t, serverWithEngine(t, &edgeEngine{transcript: "  "}), "", nil)
	setupSession(t, c)
	speakUtterance(t, c)

	require.NoError(t, c.SetReadDeadline(time.Now().Add(3*time.Second)))
	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil {
			require.Nil(t, sc.ModelTurn, "an empty utterance must not speak")
			if sc.TurnComplete {
				return
			}
		}
	}
}

// TestFailedReplyStillCompletesTurn: when the reply dies halfway (vendor error),
// the client must be told the turn is over instead of waiting for audio that
// will never arrive.
func TestFailedReplyStillCompletesTurn(t *testing.T) {
	eng := &edgeEngine{transcript: "你好", respondErr: errors.New("llm down")}
	c := dial(t, serverWithEngine(t, eng), "", nil)
	setupSession(t, c)
	speakUtterance(t, c)

	require.NoError(t, c.SetReadDeadline(time.Now().Add(3*time.Second)))
	for {
		ev := readEvent(t, c)
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			return
		}
	}
}
