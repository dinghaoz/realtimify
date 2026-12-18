//go:build livee2e

package realtimify

// Live probes for the 豆包语音 (Volcengine openspeech) stack and any
// OpenAI-compatible text model. They cost money and need vendor network, so
// they are opt-in and skip without credentials:
//
//	VOLC_APPID=... VOLC_ACCESS_TOKEN=... DEEPSEEK_API_KEY=... \
//	  go test -tags livee2e -run 'Volc|OpenAICompatible' -v

import (
	"context"
	"encoding/binary"
	"errors"
	"os"
	"strings"
	"testing"
)

func liveVolcTTS(t *testing.T) *VolcTTS {
	t.Helper()
	appID, token := os.Getenv("VOLC_APPID"), os.Getenv("VOLC_ACCESS_TOKEN")
	if appID == "" || token == "" {
		t.Skip("VOLC_APPID / VOLC_ACCESS_TOKEN not set; skipping live probe")
	}
	return &VolcTTS{AppID: appID, AccessKey: token, Voice: "zh_female_vv_uranus_bigtts"}
}

// TestLiveVolcTTSBargeInThenSpeak: a barge-in ends a session early and leaves
// frames nobody reads on the warm connection. Reusing it used to make the next
// clause read a stale SessionFinish and "speak" nothing (0 bytes, no error);
// the next clause must reconnect and produce audio.
func TestLiveVolcTTSBargeInThenSpeak(t *testing.T) {
	tts := liveVolcTTS(t)
	defer func() { _ = tts.Close() }()

	var first int
	err := SpeakText(context.Background(), tts, "这是一句比较长的话，用来测试打断之后连接还能不能继续使用。",
		TTSOptions{SampleRate: 24000}, func(pcm []byte) error {
			first += len(pcm)
			if first > 20000 {
				return errors.New("barged in")
			}
			return nil
		})
	if err == nil {
		t.Fatalf("the cancelled clause should report the callback error, got nil (%d bytes)", first)
	}

	var next int
	err = SpeakText(context.Background(), tts, "第二句话应该正常播放。", TTSOptions{SampleRate: 24000},
		func(pcm []byte) error {
			next += len(pcm)
			return nil
		})
	t.Logf("cancelled=%d bytes, next=%d bytes err=%v", first, next, err)
	if err != nil || next < 20000 {
		t.Fatalf("the clause after a barge-in did not speak: bytes=%d err=%v", next, err)
	}
}

// TestLiveVolcASRRoundTrip: synthesize a line, downsample it to 16 kHz and feed
// it through the ASR stream. Covers the one-packet-ahead push, the partial
// reports and the final-transcript parse against the real vendor.
func TestLiveVolcASRRoundTrip(t *testing.T) {
	tts := liveVolcTTS(t)
	var pcm24 []byte
	if err := SpeakText(context.Background(), tts, "你好，今天天气怎么样？", TTSOptions{SampleRate: 24000},
		func(pcm []byte) error {
			pcm24 = append(pcm24, pcm...)
			return nil
		}); err != nil {
		t.Fatalf("synthesize: %v", err)
	}
	_ = tts.Close()

	asr := &VolcASR{
		AppID: tts.AppID, AccessKey: tts.AccessKey,
		ResourceID: os.Getenv("VOLC_ASR_RESOURCE"),
		Language:   os.Getenv("VOLC_ASR_LANGUAGE"),
	}
	var partials []string
	session, err := asr.Open(context.Background(), ASROptions{SampleRate: 16000}, func(text string) error {
		partials = append(partials, text)
		return nil
	})
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer func() { _ = session.Close() }()

	pcm16 := downsample24kTo16k(pcm24)
	const chunk = 3200 // 100 ms
	for off := 0; off < len(pcm16); off += chunk {
		end := off + chunk
		if end > len(pcm16) {
			end = len(pcm16)
		}
		if err := session.Push(context.Background(), pcm16[off:end]); err != nil {
			t.Fatalf("push: %v", err)
		}
	}
	text, err := session.Finish(context.Background())
	if err != nil {
		t.Fatalf("finish: %v", err)
	}
	t.Logf("partials=%d final=%q", len(partials), text)
	if !strings.Contains(text, "天气") {
		t.Fatalf("transcript %q is missing 天气", text)
	}
}

// TestLiveOpenAICompatibleStream: the DeepSeek-style client must stream text
// and the usage totals the server reports to the client.
func TestLiveOpenAICompatibleStream(t *testing.T) {
	key := os.Getenv("DEEPSEEK_API_KEY")
	if key == "" {
		t.Skip("DEEPSEEK_API_KEY not set; skipping live probe")
	}
	model := os.Getenv("DEEPSEEK_MODEL")
	if model == "" {
		model = "deepseek-chat"
	}
	llm := &OpenAILLM{BaseURL: os.Getenv("DEEPSEEK_URL"), APIKey: key, Model: model}

	var fragments []string
	res, err := llm.Stream(context.Background(), LLMRequest{
		SystemInstruction: "只用一句话回答。",
		Prompt:            "用中文说一句问候。",
	}, func(text string) error {
		fragments = append(fragments, text)
		return nil
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	t.Logf("text=%q fragments=%d usage=%d", res.Text, len(fragments), res.Usage.TotalTokenCount)
	if res.Text == "" || len(fragments) == 0 || res.Usage.TotalTokenCount == 0 {
		t.Fatalf("incomplete result: %+v", res)
	}
}

// downsample24kTo16k keeps two of every three samples, which is enough for
// speech recognition.
func downsample24kTo16k(in []byte) []byte {
	samples := len(in) / 2
	read := func(i int) int16 {
		if i < 0 || i*2+1 >= len(in) {
			return 0
		}
		return int16(binary.LittleEndian.Uint16(in[i*2:]))
	}
	out := make([]byte, 0, samples*4/3)
	for i := 0; i*2/3 < samples; i++ {
		var buf [2]byte
		binary.LittleEndian.PutUint16(buf[:], uint16(read(i*3/2)))
		out = append(out, buf[:]...)
	}
	return out
}
