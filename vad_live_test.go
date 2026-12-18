//go:build livee2e

package realtimify

// Server-side VAD against the real stack: real speech synthesized by the TTS
// vendor, streamed exactly like a microphone with no activityStart/activityEnd,
// then real silence. The server has to find the utterance boundaries itself and
// answer.
//
//	VERTEX_API_KEY=... VERTEX_PROJECT_ID=... BYTEPLUS_API_KEY=... \
//	  go test -tags livee2e -run LiveServerVAD -v -timeout 10m

import (
	"context"
	"log/slog"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestLiveServerVADAnswersWithoutActivityMarkers(t *testing.T) {
	asrKey := os.Getenv("BYTEPLUS_API_KEY")
	llmKey := os.Getenv("DEEPSEEK_API_KEY")
	if asrKey == "" || llmKey == "" {
		t.Skip("BYTEPLUS_API_KEY / DEEPSEEK_API_KEY not set; skipping live VAD probe")
	}
	cfg := Config{
		ASR:        &BytePlusASR{APIKey: asrKey, Language: "zh-CN"},
		TTS:        &BytePlusTTS{APIKey: asrKey, Speaker: liveVoice},
		LLM:        &OpenAILLM{APIKey: llmKey, Model: "deepseek-chat"},
		ASROptions: ASROptions{Language: "zh-CN", SampleRate: 16000},
		TTSOptions: TTSOptions{Voice: liveVoice, SampleRate: OutputSampleRate},
		LLMOptions: LLMOptions{
			Model:             "deepseek-chat",
			SystemInstruction: "你是一个实时语音助手。回答口语化、简短，最多两句话。",
			Temperature:       0.6,
			MaxOutputTokens:   120,
		},
		MaxCaptionRunes: 24,
	}
	// Server logs stay on during the probe: an empty reply is either an empty
	// commit or an engine failure, and the log says which.
	srv := &Server{
		Logger: slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelDebug})),
		Engine: func(context.Context, *Setup) (Engine, error) { return NewPipeline(cfg), nil },
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	const question = "我今天在超市买了两个苹果，请问我买了什么水果？"
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	var speech []byte
	require.NoError(t, SpeakText(ctx, cfg.TTS, question, TTSOptions{Voice: liveVoice, SampleRate: 16000},
		func(pcm []byte) error {
			speech = append(speech, pcm...)
			return nil
		}))
	require.Greater(t, len(speech), 6400, "synthesized speech is too short to be transcribed")

	// A microphone stream, punctuation-free: no activityStart, no activityEnd.
	streamUserAudio(t, c, speech)
	// The caller stops talking; the server's hangover (1.6 s) must close the
	// turn from this silence alone.
	streamUserAudio(t, c, make([]byte, 640*120))

	var events []ServerEvent
	require.NoError(t, c.SetReadDeadline(time.Now().Add(40*time.Second)))
	for {
		var ev ServerEvent
		require.NoError(t, c.ReadJSON(&ev), "the server-side VAD must commit the utterance and answer")
		events = append(events, ev)
		if sc := ev.ServerContent; sc != nil && sc.TurnComplete {
			break
		}
	}

	heard := inputTranscript(events)
	var reply strings.Builder
	for _, ev := range events {
		if sc := ev.ServerContent; sc != nil && sc.OutputTranscription != nil {
			reply.WriteString(sc.OutputTranscription.Text)
		}
	}
	t.Logf("VAD turn: heard %q, answered %q, %d events (%d audio frames)",
		heard, reply.String(), len(events), audioFrames(events))
	require.Contains(t, heard, "苹果", "the recognizer must hear the question")
	require.Contains(t, reply.String(), "苹果", "the reply must answer the question")
	require.Greater(t, audioFrames(events), 0, "the reply must carry audio")
	t.Logf("VAD turn: heard %q, answered %q, %d audio frames", heard, reply.String(), audioFrames(events))
}
