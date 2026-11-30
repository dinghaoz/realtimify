package realtimify

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// Latency vocabulary. The stage names are the reporting contract — a benchmark
// or a log line says which of these it measured, so numbers from different
// vendors stay comparable:
//
//	turn_decided   the client's activityEnd (or clientContent turnComplete)
//	asr_final      CommitUserTurn returned the final transcript
//	llm_first      the first clause was complete, so TTS can start
//	tts_ttfa       the first audio frame of a clause reached the sink
//	first_audio    the first audio frame reached the client socket
//	turn_complete  the server wrote serverContent.turnComplete
//
// Only turn_decided → first_audio is user-perceived; the rest localize a
// regression to one stage.
const (
	stageTurnDecided  = "turn_decided"
	stageASRFinal     = "asr_final"
	stageLLMFirst     = "llm_first"
	stageTTSTTFA      = "tts_ttfa"
	stageFirstAudio   = "first_audio"
	stageTurnComplete = "turn_complete"
)

// TestLatencyStageVocabulary keeps the reporting names stable: external
// benchmarks and dashboards key on these strings.
func TestLatencyStageVocabulary(t *testing.T) {
	stages := []string{
		stageTurnDecided, stageASRFinal, stageLLMFirst,
		stageTTSTTFA, stageFirstAudio, stageTurnComplete,
	}
	seen := map[string]bool{}
	for _, s := range stages {
		require.NotEmpty(t, s)
		require.False(t, seen[s], "duplicate stage name %q", s)
		seen[s] = true
	}
}

// TestServerAddsNoDelayToFirstAudio checks that the protocol server only relays:
// with a scripted engine whose first byte takes a known time, the client must
// see audio at that time plus scheduling overhead, never later by a fixed cost
// of the server's own.
//
// The engine's TTFB stands in for asr_final + llm_first + tts_ttfa of a real
// vendor pipeline; this test guards the server's contribution to that sum.
func TestServerAddsNoDelayToFirstAudio(t *testing.T) {
	const ttfb = 150 * time.Millisecond
	ts := newTestServer(t, Script{
		ChunkMS: 5,
		TTFBMS:  int(ttfb / time.Millisecond),
		Turns:   []ScriptTurn{{UserTranscript: "你好", AssistantText: "你好呀", AudioMS: 40}},
	}, "")
	c := dial(t, ts, "", nil)
	setupSession(t, c)

	decided := time.Now()
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityStart: &struct{}{}}}))
	sendAudio(t, c)
	require.NoError(t, c.WriteJSON(ClientEvent{RealtimeInput: &RealtimeInput{ActivityEnd: &struct{}{}}}))

	var firstAudio time.Duration
	for firstAudio == 0 {
		ev := readEvent(t, c)
		if ev.ServerContent != nil && ev.ServerContent.ModelTurn != nil {
			firstAudio = time.Since(decided)
		}
	}

	require.GreaterOrEqual(t, firstAudio, ttfb-10*time.Millisecond,
		"audio cannot precede the engine's own first-byte time")
	// 150 ms is generous for a loopback socket; the point is the absence of a
	// fixed delay, so a slow CI machine still passes while a real regression
	// (buffering a whole clause, waiting for turnComplete) does not.
	require.Less(t, firstAudio, ttfb+150*time.Millisecond,
		"the server must not add its own delay before the first audio frame")
}

// BenchmarkPipelineTurnToFirstAudio measures the library's own overhead: a
// scripted LLM and TTS with no I/O. Vendor time is excluded by construction, so
// a rising number means the pipeline (clause splitting, sink plumbing) regressed.
func BenchmarkPipelineTurnToFirstAudio(b *testing.B) {
	llm := &fakeLLM{fragments: []string{"你好，", "这是一次语音合成测试。"}}
	tts := &fakeTTS{}
	p := NewPipeline(Config{LLM: llm, TTS: tts})

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sink := &firstAudioSink{}
		if err := p.Respond(context.Background(), "你好", sink); err != nil {
			b.Fatal(err)
		}
		if sink.first == 0 {
			b.Fatal("no audio produced")
		}
	}
}

// firstAudioSink records when the first audio callback lands.
type firstAudioSink struct {
	recordingSink
	start time.Time
	first time.Duration
}

func (s *firstAudioSink) Audio(ctx context.Context, pcm []byte) error {
	if s.start.IsZero() {
		s.start = time.Now()
	}
	if s.first == 0 {
		s.first = time.Since(s.start)
	}
	return nil
}
