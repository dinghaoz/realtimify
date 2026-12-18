//go:build livee2e

package realtimify

// What does a BytePlus SAUC stream do after the vendor endpoint-detects a
// definite result? The server opens one recognition stream per utterance, so if
// a definite mid-stream kills the stream, every audio chunk after the vendor's
// pause is silently lost. Measured 2026-12-02: the stream stops recognizing —
// audio pushed after the definite produces no transcript, and Finish returns the
// pre-pause text. That is why a client-bracketed turn must not enable vendor
// endpointing at all (ASROptions.ClientBracketed). This probe keeps that fact
// visible; if the vendor ever resumes after a definite, the log says so and the
// server-side decision can be revisited.
//
//	BYTEPLUS_API_KEY=... go test -tags livee2e -run LiveBytePlusStreamAfterDefinite -v -timeout 3m

import (
	"context"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestLiveBytePlusStreamAfterDefinite(t *testing.T) {
	key := os.Getenv("BYTEPLUS_API_KEY")
	if key == "" {
		t.Skip("BYTEPLUS_API_KEY not set; skipping live stream probe")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()

	const first, second = "今天的天气非常好", "我们下午去公园散步吧"
	tts := &BytePlusTTS{APIKey: key, Speaker: liveVoice}
	synth := func(text string) []byte {
		var pcm []byte
		require.NoError(t, SpeakText(ctx, tts, text, TTSOptions{Voice: liveVoice, SampleRate: 16000},
			func(b []byte) error { pcm = append(pcm, b...); return nil }))
		require.Greater(t, len(pcm), 6400)
		return pcm
	}
	speechA, speechB := synth(first), synth(second)

	var mu sync.Mutex
	var partials []string
	asr := &BytePlusASR{APIKey: key, Language: "zh-CN"}
	handle, err := asr.Open(ctx, ASROptions{Language: "zh-CN", SampleRate: 16000}, func(text string) error {
		mu.Lock()
		partials = append(partials, text)
		mu.Unlock()
		return nil
	})
	require.NoError(t, err)
	session := handle.(*ASRSession)
	t.Cleanup(func() { _ = session.Close() })

	stream := func(pcm []byte) {
		const chunk = 3200
		for off := 0; off < len(pcm); off += chunk {
			end := off + chunk
			if end > len(pcm) {
				end = len(pcm)
			}
			require.NoError(t, session.Push(ctx, pcm[off:end]))
			time.Sleep(100 * time.Millisecond)
		}
	}
	quiet := func(n int) time.Duration {
		started := time.Now()
		silence := make([]byte, 3200)
		for i := 0; i < n; i++ {
			require.NoError(t, session.Push(ctx, silence))
			time.Sleep(100 * time.Millisecond)
		}
		return time.Since(started)
	}

	// Segment A, then silence long enough for the vendor's 800 ms window.
	stream(speechA)
	select {
	case <-session.Ended():
		t.Logf("first definite arrived during speech (unexpected)")
	default:
	}
	quietStart := time.Now()
	for i := 0; i < 20; i++ {
		require.NoError(t, session.Push(ctx, make([]byte, 3200)))
		select {
		case <-session.Ended():
			t.Logf("first definite after %s; text=%q", time.Since(quietStart).Round(time.Millisecond), session.LastText())
			i = 20
		case <-time.After(100 * time.Millisecond):
		}
	}
	select {
	case <-session.Ended():
	default:
		t.Fatal("the vendor never produced a definite result; cannot probe after it")
	}
	firstText := session.LastText()

	// Segment B on the same stream: does it still work?
	stream(speechB)
	afterB := session.LastText()
	quiet(12)
	afterQuiet := session.LastText()
	mu.Lock()
	sawPartials := len(partials)
	mu.Unlock()
	t.Logf("after segment B: text=%q; after its silence: text=%q; partials=%d",
		afterB, afterQuiet, sawPartials)
	t.Logf("first definite text=%q; segment B recognized independently: %v", firstText,
		afterQuiet != firstText)

	// Finish after the definite: the server's early-end path calls it.
	finishCtx, finishCancel := context.WithTimeout(ctx, 5*time.Second)
	defer finishCancel()
	finishStart := time.Now()
	final, ferr := session.Finish(finishCtx)
	elapsed := time.Since(finishStart)
	t.Logf("Finish after definite: %q err=%v in %s (stream err=%v)",
		final, ferr, elapsed.Round(time.Millisecond), session.Err())
}
