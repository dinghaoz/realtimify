//go:build livee2e

package realtimify

// The end-of-turn feature depends on one vendor contract: BytePlus finalizes an
// utterance on its own after `end_window_size` of silence, before the client
// sends its last packet. This probe pins that contract with real audio — if the
// vendor stops signaling, the server silently falls back to its 1.6 s hangover
// and every turn loses ~0.8 s, which no unit test can see.
//
//	BYTEPLUS_API_KEY=... go test -tags livee2e -run LiveBytePlusEnds -v -timeout 2m

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestLiveBytePlusEndsTheUtteranceByItself(t *testing.T) {
	key := os.Getenv("BYTEPLUS_API_KEY")
	if key == "" {
		t.Skip("BYTEPLUS_API_KEY not set; skipping live end-of-utterance probe")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	const line = "今天晚上我们一起去吃饭吧"
	var speech []byte
	tts := &BytePlusTTS{APIKey: key, Speaker: liveVoice}
	require.NoError(t, SpeakText(ctx, tts, line, TTSOptions{Voice: liveVoice, SampleRate: 16000},
		func(pcm []byte) error {
			speech = append(speech, pcm...)
			return nil
		}))
	require.Greater(t, len(speech), 6400, "synthesized speech is too short to be transcribed")

	asr := &BytePlusASR{APIKey: key, Language: "zh-CN"}
	handle, err := asr.Open(ctx, ASROptions{Language: "zh-CN", SampleRate: 16000}, nil)
	require.NoError(t, err)
	session := handle.(*ASRSession)
	t.Cleanup(func() { _ = session.Close() })

	// Stream the sentence the way a microphone does: 100 ms chunks, realtime.
	chunk := 3200
	for off := 0; off < len(speech); off += chunk {
		end := off + chunk
		if end > len(speech) {
			end = len(speech)
		}
		require.NoError(t, session.Push(ctx, speech[off:end]), "push speech")
		time.Sleep(100 * time.Millisecond)
	}

	// Silence, and no last packet: only the vendor's own endpointing can end
	// this utterance.
	select {
	case <-session.Ended():
		t.Fatal("the vendor ended the utterance before the caller went quiet")
	default:
	}
	quietFrom := time.Now()
	silence := make([]byte, chunk)
	for i := 0; i < 20; i++ {
		require.NoError(t, session.Push(ctx, silence), "push silence")
		select {
		case <-session.Ended():
			elapsed := time.Since(quietFrom)
			t.Logf("vendor ended the utterance after %s of silence: %q", elapsed.Round(time.Millisecond), session.LastText())
			require.Less(t, elapsed, 1500*time.Millisecond,
				"the vendor must finalize inside its 800 ms window (plus push jitter), or the early end never fires")
			require.True(t, strings.Contains(session.LastText(), "吃饭"),
				"the definite result must carry the transcript, got %q", session.LastText())
			return
		case <-time.After(100 * time.Millisecond):
		}
	}
	t.Fatal("the vendor did not finalize the utterance after 2 s of silence; end_window_size is not in effect")
}
