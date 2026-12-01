package realtimify

import (
	"context"
	"errors"
	"net"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// TestVendorDialerBoundsTheHandshake: a vendor that accepts the TCP connection
// and then never answers the upgrade must not hold the session for gorilla's
// 45 s default. The dial happens inline with the caller's audio.
func TestVendorDialerBoundsTheHandshake(t *testing.T) {
	previous := vendorDialTimeout
	vendorDialTimeout = 200 * time.Millisecond
	t.Cleanup(func() { vendorDialTimeout = previous })

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			t.Cleanup(func() { _ = conn.Close() }) // accepted, never upgraded
		}
	}()

	started := time.Now()
	_, _, err = newVendorDialer().Dial("ws://"+ln.Addr().String(), nil)
	require.Error(t, err)
	require.Less(t, time.Since(started), 2*time.Second, "the stall must be bounded by the dialer")
}

// brokenPushEngine fails every audio push.
type brokenPushEngine struct {
	commits int
}

func (e *brokenPushEngine) PushAudio(context.Context, []byte, Sink) error {
	return errors.New("asr dial: context deadline exceeded")
}

func (e *brokenPushEngine) CommitUserTurn(context.Context, Sink) (string, error) {
	e.commits++
	return "", nil
}

func (e *brokenPushEngine) Respond(context.Context, string, Sink) error { return nil }

func (e *brokenPushEngine) SubmitToolResults(context.Context, []FunctionResponse, Sink) error {
	return nil
}

func (e *brokenPushEngine) UpdateTools(context.Context, []Tool) error { return nil }

func (e *brokenPushEngine) Close() error { return nil }

// TestPushFailureDoesNotEndTheSession: a transient recognition failure used to
// close the socket mid-utterance, which the caller reads as "no reply at all".
// The session must survive and answer the next utterance.
func TestPushFailureDoesNotEndTheSession(t *testing.T) {
	eng := &brokenPushEngine{}
	c := dial(t, serverWithEngine(t, eng), "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	// An empty transcript closes the turn; receiving it proves the socket is
	// still open after the failed push.
	ev := readEvent(t, c)
	require.NotNil(t, ev.ServerContent)
	require.True(t, ev.ServerContent.TurnComplete)
	require.Equal(t, 1, eng.commits)

	// The session still accepts audio.
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))
	ev = readEvent(t, c)
	require.True(t, ev.ServerContent.TurnComplete)
}
