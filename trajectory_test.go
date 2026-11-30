package realtimify

import (
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

// The trajectory tests pin the exact ordered frame stream a session produces.
// A protocol change that reorders frames — usage after turnComplete, audio
// before its transcription, an interrupted frame that does not end playback —
// fails here instead of in a client's playback queue.
//
// Audio payloads are normalized to a hash: the bytes are deterministic (the
// scripted engine renders a fixed tone), and pinning the hash catches a silent
// change to chunking or encoding without storing the PCM in git.
//
// Regenerate after an intentional protocol change:
//
//	go test -run Golden -update-golden
var updateGolden = flag.Bool("update-golden", false, "rewrite testdata/*.golden.jsonl")

func TestGoldenAudioTurnTrajectory(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns: []ScriptTurn{{
			UserTranscript: "你好",
			AssistantText:  "你好呀，",
			AudioMS:        40,
		}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	trace := collectTrace(t, c, func(ev ServerEvent) bool {
		return ev.ServerContent != nil && ev.ServerContent.TurnComplete
	})
	requireGolden(t, "audio_turn.golden.jsonl", trace)
}

func TestGoldenToolCallTrajectory(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns: []ScriptTurn{{
			UserTranscript: "订会议室",
			ToolCalls: []FunctionCall{{
				ID: "call-1", Name: "book", Args: json.RawMessage(`{"hour":15}`),
			}},
			AfterToolText: "订好了。",
			AfterToolMS:   20,
		}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	trace := collectTrace(t, c, func(ev ServerEvent) bool { return ev.ToolCall != nil })
	require.NoError(t, c.WriteJSON(ClientEvent{ToolResponse: &ToolResponse{
		FunctionResponses: []FunctionResponse{{
			ID: "call-1", Name: "book", Response: json.RawMessage(`{"ok":true}`),
		}},
	}}))
	trace = append(trace, collectTrace(t, c, func(ev ServerEvent) bool {
		return ev.ServerContent != nil && ev.ServerContent.TurnComplete
	})...)
	requireGolden(t, "tool_call.golden.jsonl", trace)
}

// TestTrajectoryInvariants checks the ordering rules that must hold for every
// session, including ones whose exact frames are free to change.
func TestTrajectoryInvariants(t *testing.T) {
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  5,
		Turns: []ScriptTurn{{
			UserTranscript: "你好",
			AssistantText:  "这是一段很长的回复，用来触发打断。",
			AudioMS:        2000,
		}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	var events []ServerEvent
	for {
		ev := readEvent(t, c)
		events = append(events, ev)
		if ev.ServerContent != nil && ev.ServerContent.ModelTurn != nil {
			break // playback has started; this is the moment a user barges in
		}
	}
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))

	// Drain until the interruption, then keep listening briefly: a frame sent
	// after "interrupted" would restart playback on a correct client.
	for {
		ev := readEvent(t, c)
		events = append(events, ev)
		if ev.ServerContent != nil && ev.ServerContent.Interrupted {
			break
		}
	}
	// 300 ms is long enough for a late frame to arrive and short enough not to
	// slow the suite.
	require.NoError(t, c.SetReadDeadline(time.Now().Add(300*time.Millisecond)))
	for {
		var ev ServerEvent
		if err := c.ReadJSON(&ev); err != nil {
			break
		}
		events = append(events, ev)
	}

	assertInvariants(t, events)
}

// assertInvariants encodes the protocol's ordering contract.
func assertInvariants(t *testing.T, events []ServerEvent) {
	t.Helper()
	interruptedAt := -1
	usageAt := -1
	for i, ev := range events {
		if ev.UsageMetadata != nil {
			usageAt = i
		}
		sc := ev.ServerContent
		if sc == nil {
			continue
		}
		if sc.Interrupted {
			require.Equal(t, -1, interruptedAt, "interrupted must be sent once per turn")
			interruptedAt = i
		}
		if sc.TurnComplete {
			require.Less(t, usageAt, i, "usage must precede turnComplete")
		}
		if interruptedAt >= 0 && sc.ModelTurn != nil {
			t.Fatalf("frame %d: audio after interrupted would restart playback", i)
		}
		if interruptedAt >= 0 && sc.TurnComplete {
			t.Fatalf("frame %d: turnComplete after interrupted", i)
		}
	}
	require.NotEqual(t, -1, interruptedAt, "the barge-in must produce an interrupted frame")
}

func readDeadline() time.Time { return time.Now().Add(5 * time.Second) }

// collectTrace reads frames until done and returns their normalized form.
func collectTrace(t *testing.T, c *websocket.Conn, done func(ServerEvent) bool) []string {
	t.Helper()
	var trace []string
	for {
		require.NoError(t, c.SetReadDeadline(readDeadline()))
		_, raw, err := c.ReadMessage()
		require.NoError(t, err)
		var ev ServerEvent
		require.NoError(t, json.Unmarshal(raw, &ev))
		trace = append(trace, normalizeFrame(t, raw))
		if done(ev) {
			return trace
		}
	}
}

func normalizeFrame(t *testing.T, raw []byte) string {
	t.Helper()
	var v any
	require.NoError(t, json.Unmarshal(raw, &v))
	out, err := json.Marshal(normalizeValue(v))
	require.NoError(t, err)
	return string(out)
}

// normalizeValue replaces audio bytes with a stable digest so a golden line
// records the payload's identity without embedding it.
func normalizeValue(v any) any {
	switch n := v.(type) {
	case map[string]any:
		if inline, ok := n["inlineData"].(map[string]any); ok {
			if data, ok := inline["data"].(string); ok {
				sum := sha256.Sum256([]byte(data))
				inline["data"] = fmt.Sprintf("sha256:%x", sum[:8])
			}
		}
		for k, child := range n {
			n[k] = normalizeValue(child)
		}
		return n
	case []any:
		for i := range n {
			n[i] = normalizeValue(n[i])
		}
		return n
	default:
		return v
	}
}

func requireGolden(t *testing.T, name string, trace []string) {
	t.Helper()
	path := filepath.Join("testdata", name)
	if *updateGolden {
		require.NoError(t, os.MkdirAll("testdata", 0o755))
		require.NoError(t, os.WriteFile(path, []byte(joinLines(trace)), 0o644))
		return
	}
	want, err := os.ReadFile(path)
	require.NoError(t, err, "missing golden file; run go test -run Golden -update-golden")
	require.Equal(t, string(want), joinLines(trace))
}

func joinLines(lines []string) string {
	out := ""
	for _, line := range lines {
		out += line + "\n"
	}
	return out
}
