//go:build livee2e

package realtimify

// Temporary check against the deployed demo: a question whose final is still
// in flight when the page opens a second, silent turn. The deployed server must
// still answer the question. Run with:
//
//	DEPLOYED_WS=wss://... DEPLOYED_KEY=... BYTEPLUS_API_KEY=... \
//	  go test -tags livee2e -run TestDeployedAnswersAQuestionOvertakenByNoise -v -timeout 2m

import (
	"context"
	"encoding/base64"
	"net/url"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

func TestDeployedAnswersAQuestionOvertakenByNoise(t *testing.T) {
	target := os.Getenv("DEPLOYED_WS")
	key := os.Getenv("DEPLOYED_KEY")
	if target == "" || key == "" {
		t.Skip("DEPLOYED_WS / DEPLOYED_KEY not set")
	}
	asrKey := os.Getenv("BYTEPLUS_API_KEY")
	require.NotEmpty(t, asrKey, "BYTEPLUS_API_KEY is needed to synthesize the caller")

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	tts := &BytePlusTTS{APIKey: asrKey, Speaker: liveVoice}
	var pcm []byte
	require.NoError(t, SpeakText(ctx, tts, "北京有什么旅游景点？",
		TTSOptions{Voice: liveVoice, SampleRate: 16000}, func(b []byte) error {
			pcm = append(pcm, b...)
			return nil
		}))
	require.Greater(t, len(pcm), 6400)

	c, _, err := websocket.DefaultDialer.Dial(target+"?key="+url.QueryEscape(key), nil)
	require.NoError(t, err)
	t.Cleanup(func() { _ = c.Close() })
	require.NoError(t, c.WriteJSON(ClientEvent{Setup: &Setup{
		Model:                    "models/gemini-2.5-flash-live",
		GenerationConfig:         &GenerationConfig{ResponseModalities: []string{"AUDIO"}},
		InputAudioTranscription:  &TranscriptionConfig{},
		OutputAudioTranscription: &TranscriptionConfig{},
	}}))

	events := make(chan ServerEvent, 256)
	go func() {
		for {
			var ev ServerEvent
			if err := c.ReadJSON(&ev); err != nil {
				close(events)
				return
			}
			select {
			case events <- ev:
			default:
			}
		}
	}()

	deadline := time.After(10 * time.Second)
	for {
		select {
		case ev := <-events:
			if ev.SetupComplete != nil {
				goto setup
			}
		case <-deadline:
			t.Fatal("session never set up")
		}
	}

setup:
	sendActivity(t, c, true)
	streamUserAudio(t, c, pcm)
	sendActivity(t, c, false)

	// The page reopens a turn on room noise the moment the caller stops; the
	// vendor's final for the question is still in flight.
	time.Sleep(120 * time.Millisecond)
	sendActivity(t, c, true)
	noise := make([]byte, 640)
	for i := 0; i < 80; i++ { // 1.6 s of silence, the page's hangover
		require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{MediaChunks: []Blob{{
			MimeType: InputMIMEType,
			Data:     base64.StdEncoding.EncodeToString(noise),
		}}}}))
		time.Sleep(20 * time.Millisecond)
	}
	sendActivity(t, c, false)
	noiseClosed := time.Now()

	var answer strings.Builder
	timeout := time.After(20 * time.Second)
	for {
		select {
		case ev, ok := <-events:
			if !ok {
				t.Fatal("socket closed before the question was answered")
			}
			sc := ev.ServerContent
			if sc == nil {
				continue
			}
			if sc.OutputTranscription != nil {
				answer.WriteString(sc.OutputTranscription.Text)
			}
			if sc.ModelTurn != nil && answer.Len() > 0 {
				t.Logf("answered %s after the noise turn: %q",
					time.Since(noiseClosed).Round(time.Millisecond), answer.String())
				return
			}
		case <-timeout:
			t.Fatalf("the question went unanswered; transcript so far: %q", answer.String())
		}
	}
}
