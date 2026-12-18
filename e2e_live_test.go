//go:build livee2e

package realtimify

// Live end-to-end scenarios: a real WebSocket client, the real session code,
// and the real BytePlus ASR/TTS + Gemini stack. They cost money and depend on
// the vendor network, so they are opt-in.
//
//	VERTEX_API_KEY=... VERTEX_PROJECT_ID=... BYTEPLUS_API_KEY=... \
//	  go test -tags livee2e -run LiveBargeIn -v -timeout 10m

import (
	"context"
	"encoding/base64"
	"io"
	"log/slog"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

const liveVoice = "zh_female_vv_uranus_bigtts"

func liveConfig(t *testing.T) Config {
	t.Helper()
	asrKey := os.Getenv("BYTEPLUS_API_KEY")
	vertexKey := os.Getenv("VERTEX_API_KEY")
	project := os.Getenv("VERTEX_PROJECT_ID")
	if asrKey == "" || vertexKey == "" || project == "" {
		t.Skip("BYTEPLUS_API_KEY / VERTEX_API_KEY / VERTEX_PROJECT_ID not set; skipping live e2e")
	}
	budget := 0
	return Config{
		ASR: &BytePlusASR{APIKey: asrKey, Language: "zh-CN"},
		TTS: &BytePlusTTS{APIKey: asrKey, Speaker: liveVoice},
		LLM: &GeminiLLM{
			Project: project, Location: "global", Model: "gemini-2.5-flash",
			APIKey: vertexKey, ThinkingBudget: &budget,
		},
		ASROptions: ASROptions{Language: "zh-CN", SampleRate: 16000},
		TTSOptions: TTSOptions{Voice: liveVoice, SampleRate: OutputSampleRate},
		LLMOptions: LLMOptions{
			Model:             "gemini-2.5-flash",
			SystemInstruction: "你是一个实时语音助手。回答口语化，可以多说几句话。",
			Temperature:       0.6,
			MaxOutputTokens:   200,
		},
		MaxCaptionRunes: 24,
	}
}

func liveServer(t *testing.T, cfg Config) *httptest.Server {
	t.Helper()
	srv := &Server{
		Logger: slog.New(slog.NewTextHandler(io.Discard, nil)),
		// One pipeline per session, exactly as a real deployment wires it; the
		// pipeline holds per-turn ASR state and must not be shared.
		Engine: func(context.Context, *Setup) (Engine, error) { return NewPipeline(cfg), nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	return ts
}

// synthUserSpeech produces the caller's audio with the same vendor the server
// speaks through: 16 kHz PCM, the rate the pipeline's ASR expects.
func synthUserSpeech(t *testing.T, cfg Config) []byte {
	t.Helper()
	const text = "请用四五句话介绍一下北京的历史和景点"
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	var pcm []byte
	err := SpeakText(ctx, cfg.TTS, text, TTSOptions{Voice: liveVoice, SampleRate: 16000}, func(b []byte) error {
		pcm = append(pcm, b...)
		return nil
	})
	require.NoError(t, err)
	require.Greater(t, len(pcm), 6400, "synthesized speech is too short to be transcribed")
	return pcm
}

// streamUserAudio pushes PCM in 20 ms frames, paced like a microphone.
func streamUserAudio(t *testing.T, c *websocket.Conn, pcm []byte) {
	t.Helper()
	const frame = 640 // 20 ms at 16 kHz
	for len(pcm) > 0 {
		n := frame
		if n > len(pcm) {
			n = len(pcm)
		}
		require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{MediaChunks: []Blob{{
			MimeType: InputMIMEType,
			Data:     base64.StdEncoding.EncodeToString(pcm[:n]),
		}}}}))
		pcm = pcm[n:]
		time.Sleep(20 * time.Millisecond)
	}
}

func sendActivity(t *testing.T, c *websocket.Conn, start bool) {
	t.Helper()
	ri := &RealtimeInput{}
	if start {
		ri.ActivityStart = &struct{}{}
	} else {
		ri.ActivityEnd = &struct{}{}
	}
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: ri}))
}

func audioFrames(events []ServerEvent) int {
	n := 0
	for _, ev := range events {
		if sc := ev.ServerContent; sc != nil && sc.ModelTurn != nil {
			n++
		}
	}
	return n
}

func inputTranscript(events []ServerEvent) string {
	var b strings.Builder
	for _, ev := range events {
		if sc := ev.ServerContent; sc != nil && sc.InputTranscription != nil {
			b.WriteString(sc.InputTranscription.Text)
		}
	}
	return b.String()
}

// TestLiveBargeInStopsPlayback is the end-to-end interruption scenario: real
// speech in, real transcription, real LLM, real TTS audio playing, then the
// user talks over it. The client must get interrupted straight away and no
// further audio, because every frame after it restarts playback.
func TestLiveBargeInStopsPlayback(t *testing.T) {
	cfg := liveConfig(t)
	c := dial(t, liveServer(t, cfg), "", nil)
	setupSession(t, c)

	speech := synthUserSpeech(t, cfg)
	sendActivity(t, c, true)
	streamUserAudio(t, c, speech)
	sendActivity(t, c, false)
	turnStart := time.Now()

	var events []ServerEvent
	require.NoError(t, c.SetReadDeadline(time.Now().Add(40*time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "the live pipeline must produce an assistant turn")
		events = append(events, ev)
		if sc := ev.ServerContent; sc != nil && sc.ModelTurn != nil {
			break
		}
	}
	require.NotEmpty(t, inputTranscript(events), "ASR must transcribe the caller's speech before the reply is spoken")
	t.Logf("ASR: %q; first audio %.0f ms after activityEnd",
		inputTranscript(events), time.Since(turnStart).Seconds()*1000)

	// Talk over the assistant, exactly as a client does on voice activity.
	interruptSent := time.Now()
	sendActivity(t, c, true)
	require.NoError(t, c.SetReadDeadline(time.Now().Add(10*time.Second)))
	interrupted := -1
	for interrupted < 0 {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "a barge-in must be answered with interrupted")
		events = append(events, ev)
		if sc := ev.ServerContent; sc != nil && sc.Interrupted {
			interrupted = len(events) - 1
		}
	}
	interruptRTT := time.Since(interruptSent)
	require.Less(t, interruptRTT, 2*time.Second,
		"interrupted must be immediate, not wait for the cancelled vendor calls")
	t.Logf("interrupted %.0f ms after the barge-in, after %d audio frames",
		interruptRTT.Seconds()*1000, audioFrames(events[:interrupted]))

	// A late frame after interrupted would restart playback on a correct client.
	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	for {
		var ev ServerEvent
		if err := c.ReadJSON(&ev); err != nil {
			break
		}
		events = append(events, ev)
	}
	assertInvariants(t, events)
	for i := interrupted + 1; i < len(events); i++ {
		if sc := events[i].ServerContent; sc != nil {
			require.Nil(t, sc.ModelTurn, "frame %d: audio after interrupted restarts playback", i)
			require.False(t, sc.TurnComplete, "frame %d: a barged-in turn must not complete", i)
		}
	}
}

// TestLiveSessionSurvivesBargeIn checks the other half: after cancelling a live
// turn, the same session must still recognize and answer the next utterance —
// ASR session, LLM stream and TTS call all released, nothing stuck.
func TestLiveSessionSurvivesBargeIn(t *testing.T) {
	cfg := liveConfig(t)
	c := dial(t, liveServer(t, cfg), "", nil)
	setupSession(t, c)

	// First turn: barge in as soon as it starts speaking.
	speech := synthUserSpeech(t, cfg)
	sendActivity(t, c, true)
	streamUserAudio(t, c, speech)
	sendActivity(t, c, false)
	require.NoError(t, c.SetReadDeadline(time.Now().Add(40*time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev))
		if sc := ev.ServerContent; sc != nil && sc.ModelTurn != nil {
			break
		}
	}
	sendActivity(t, c, true)
	require.NoError(t, c.SetReadDeadline(time.Now().Add(10*time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "a barge-in must be answered with interrupted")
		if sc := ev.ServerContent; sc != nil && sc.Interrupted {
			break
		}
	}

	// Second turn: a complete user utterance on the same session.
	var events []ServerEvent
	sendActivity(t, c, true)
	streamUserAudio(t, c, speech)
	sendActivity(t, c, false)
	require.NoError(t, c.SetReadDeadline(time.Now().Add(40*time.Second)))
	completed := false
	for !completed {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "the session must answer after a barge-in")
		events = append(events, ev)
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			completed = true
		}
	}
	require.NotEmpty(t, inputTranscript(events), "the next utterance must be transcribed")
	require.Greater(t, audioFrames(events), 0, "the next turn must be spoken")
}

// TestLiveBargeInBeforeFirstAudio covers talking while the assistant is still
// transcribing or thinking: the turn must be abandoned before any audio.
func TestLiveBargeInBeforeFirstAudio(t *testing.T) {
	cfg := liveConfig(t)
	c := dial(t, liveServer(t, cfg), "", nil)
	setupSession(t, c)

	sendActivity(t, c, true)
	streamUserAudio(t, c, synthUserSpeech(t, cfg))
	sendActivity(t, c, false)

	// Well inside ASR finalization + first token; no vendor emits audio this
	// fast, so this lands before the assistant is audible.
	time.Sleep(300 * time.Millisecond)
	bargeIn := time.Now()
	sendActivity(t, c, true)

	require.NoError(t, c.SetReadDeadline(time.Now().Add(15*time.Second)))
	var events []ServerEvent
	interrupted := -1
	for interrupted < 0 {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "a barge-in before the first audio must be acknowledged")
		events = append(events, ev)
		if sc := ev.ServerContent; sc != nil && sc.Interrupted {
			interrupted = len(events) - 1
		}
	}
	t.Logf("interrupted %.0f ms after a barge-in before the first audio",
		time.Since(bargeIn).Seconds()*1000)
	require.NoError(t, c.SetReadDeadline(time.Now().Add(2*time.Second)))
	for {
		var ev ServerEvent
		if err := c.ReadJSON(&ev); err != nil {
			break
		}
		events = append(events, ev)
	}
	assertInvariants(t, events)
	for i := interrupted + 1; i < len(events); i++ {
		if sc := events[i].ServerContent; sc != nil {
			require.Nil(t, sc.ModelTurn, "frame %d: the abandoned turn must stay silent", i)
			require.False(t, sc.TurnComplete, "frame %d: the abandoned turn must not complete", i)
		}
	}
}
