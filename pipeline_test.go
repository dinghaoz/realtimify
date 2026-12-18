package realtimify

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

func TestSentenceBufferSplits(t *testing.T) {
	var b sentenceBuffer
	got := b.push("你好，", 40)
	require.Empty(t, got, "a short clause after one comma waits for more")
	got = b.push("这是一次语音合成测试。后面还有", 40)
	require.Equal(t, []string{"你好，这是一次语音合成测试。"}, got)
	require.Equal(t, "后面还有", b.flush())
}

func TestSentenceBufferLongRun(t *testing.T) {
	var b sentenceBuffer
	got := b.push(strings.Repeat("a", 50), 20)
	require.Len(t, got, 2)
	for _, clause := range got {
		require.LessOrEqual(t, len(clause), 20)
	}
}

func TestSentenceBufferBreaksEnglishAtWordBoundary(t *testing.T) {
	// A long English clause without punctuation must be split between words,
	// not inside one: a vendor TTS given the tail "ut" reads the letters
	// separately from the word they belonged to.
	var b sentenceBuffer
	got := b.push("Please recommend a good running route for this weekend.", 20)
	require.Equal(t, []string{"Please recommend a ", "good running route ", "for this weekend."}, got)
	require.Empty(t, b.flush())

	// The same holds when the tokens arrive one fragment at a time.
	var streamed sentenceBuffer
	var clauses []string
	for _, fragment := range []string{"Please reco", "mmend a good run", "ning route for ", "this weekend."} {
		clauses = append(clauses, streamed.push(fragment, 20)...)
	}
	require.Empty(t, streamed.flush())
	require.Equal(t, "Please recommend a good running route for this weekend.", strings.Join(clauses, ""))
}

func TestSentenceBufferKeepsCommaClausesTogether(t *testing.T) {
	// A comma is not a sentence stop: cutting there makes the vendor speak two
	// separate utterances and the listener hears a full stop mid-sentence.
	var b sentenceBuffer
	got := b.push("Got that, 3000 RMB a month.", 40)
	require.Equal(t, []string{"Got that, 3000 RMB a month."}, got)
	require.Empty(t, b.flush())

	// A long comma clause belongs to the same sentence and waits for the stop.
	got = b.push("This is a long enough clause, and here is more.", 80)
	require.Equal(t, []string{"This is a long enough clause, and here is more."}, got)
	require.Empty(t, b.flush())

	// Chinese sentences have no spaces, so the comma is the whole natural pause.
	got = b.push("今天天气很好，我们一起去公园散步吧。", 80)
	require.Equal(t, []string{"今天天气很好，我们一起去公园散步吧。"}, got)
	require.Empty(t, b.flush())
}

func TestSentenceBufferDefaultMaxClauseRunesKeepsEnglishSentencesWhole(t *testing.T) {
	// English sentences run well past 40 runes. A default cap that small cut
	// them mid-sentence, and every cut is a separate TTS request, so the
	// listener heard a full stop in the middle of the sentence.
	p := NewPipeline(Config{})
	reply := "To broaden your matches, we could open up your work mode to include fully remote or on-site roles instead of just hybrid, or expand your location beyond Beijing. You could also add more skills or tech stack tools you know, or even consider contract roles alongside full-time. Let me know if you would like to adjust any of those!"
	var b sentenceBuffer
	got := b.push(reply, p.cfg.MaxClauseRunes)
	require.Equal(t, []string{
		"To broaden your matches, we could open up your work mode to include fully remote or on-site roles instead of just hybrid, or expand your location beyond Beijing.",
		" You could also add more skills or tech stack tools you know, or even consider contract roles alongside full-time.",
		" Let me know if you would like to adjust any of those!",
	}, got)
	require.Empty(t, b.flush())
}

func TestSentenceBufferCutsAtSoftStopWhenMaxRunesReached(t *testing.T) {
	// maxRunes still bounds latency: the last comma is preferred over cutting
	// inside a rune sequence that has no word boundary.
	var b sentenceBuffer
	got := b.push("这是一句很长很长的话，然后后面还有更多内容。", 20)
	require.Equal(t, []string{"这是一句很长很长的话，", "然后后面还有更多内容。"}, got)
	require.Empty(t, b.flush())
}

func TestPipelineAssistantTranscriptionPreservesClauseSpacing(t *testing.T) {
	reply := "Got that, 3000 RMB a month. And is this a full-time, part-time, internship, or contract role? I have all the details ready: you're hiring for a full-time, onsite product operation role in New York, requiring data analysis skills, with a salary of 3000 CNY per month. Does that look good to post?"
	fragments := []string{
		"Got that, ", "3000 RMB a month", ". And is this ",
		"a full-", "time, part-time, ", "internship, or contract role? ",
		"I have all the details ready: you're hiring for a full-time, ",
		"onsite product operation role in New York, requiring data ",
		"analysis skills, with a salary of 3000 CNY per month. ",
		"Does that look good to post?",
	}
	require.Equal(t, reply, strings.Join(fragments, ""))
	var spoken []string
	tts := &fakeTTS{onSpeak: func(text string) { spoken = append(spoken, text) }}
	p := NewPipeline(Config{LLM: &fakeLLM{fragments: fragments}, TTS: tts, MaxClauseRunes: 20})
	sink := &recordingSink{}

	require.NoError(t, p.Respond(context.Background(), "hello", sink))

	// The caption stream is what the client concatenates, so it must match the
	// reply exactly: spaces after punctuation and between the words a max-rune
	// split separated.
	require.Equal(t, reply, strings.Join(sink.assistantText, ""))
	// TTS still receives trimmed clauses, never whitespace-only fragments.
	require.NotEmpty(t, spoken)
	for _, clause := range spoken {
		require.NotEmpty(t, clause)
		require.Equal(t, strings.TrimSpace(clause), clause)
	}
}

func TestPipelineRespondStreamsClauseByClause(t *testing.T) {
	llm := &fakeLLM{fragments: []string{"第一句话。", "第二句", "话！"}}
	var spoken []string
	tts := &fakeTTS{onSpeak: func(text string) { spoken = append(spoken, text) }}
	p := NewPipeline(Config{LLM: llm, TTS: tts})
	sink := &recordingSink{}

	require.NoError(t, p.Respond(context.Background(), "你好", sink))

	require.Equal(t, []string{"第一句话。", "第二句话！"}, spoken)
	require.Equal(t, []string{"第一句话。", "第二句话！"}, sink.assistantText)
	require.True(t, sink.turnComplete)
	require.Equal(t, 1, len(sink.usageFrames))
	require.Equal(t, []LLMMessage{{Role: "user", Text: "你好"}, {Role: "assistant", Text: "第一句话。第二句话！"}}, p.history)
}

func TestPipelineToolCallResumesWithResults(t *testing.T) {
	llm := &fakeLLM{
		fragments: []string{"稍等。"},
		toolCalls: []FunctionCall{{ID: "c1", Name: "book", Args: json.RawMessage(`{"hour":15}`)}},
	}
	tts := &fakeTTS{}
	p := NewPipeline(Config{LLM: llm, TTS: tts})
	sink := &recordingSink{}

	require.NoError(t, p.Respond(context.Background(), "订会议室", sink))
	require.Len(t, sink.toolCalls, 1)
	require.True(t, sink.turnComplete == false, "a tool call is not a turn boundary")
	require.Len(t, sink.usageFrames, 1, "the tool-call generation reports its usage too")

	llm.toolCalls = nil
	llm.fragments = []string{"订好了。"}
	require.NoError(t, p.SubmitToolResults(context.Background(), []FunctionResponse{{
		ID: "c1", Name: "book", Response: json.RawMessage(`{"ok":true}`),
	}}, sink))

	require.True(t, sink.turnComplete)
	require.Len(t, sink.usageFrames, 2, "both generations in a tool turn report usage")
	require.Equal(t, 10, sink.usageFrames[0].TotalTokenCount+sink.usageFrames[1].TotalTokenCount)
	require.Equal(t, []string{"稍等。", "订好了。"}, sink.assistantText)
	// The function-call turn and the function-response turn are replayed to the
	// model on the next request.
	require.Equal(t, "订会议室", llm.lastReq.History[0].Text)
	require.Len(t, llm.lastReq.History[1].ToolCalls, 1)
	require.Len(t, llm.lastReq.History[2].ToolResults, 1)
	require.Empty(t, llm.lastReq.Prompt, "tool results carry the turn; there is no new prompt")
}

func TestPipelineBargeInStopsAudio(t *testing.T) {
	llm := &fakeLLM{fragments: []string{"第一句。", "第二句。", "第三句。"}}
	tts := &fakeTTS{onSpeak: func(string) { time.Sleep(10 * time.Millisecond) }}
	p := NewPipeline(Config{LLM: llm, TTS: tts})

	ctx, cancel := context.WithCancel(context.Background())
	sink := &recordingSink{onAudio: func() { cancel() }}
	err := p.Respond(ctx, "你好", sink)
	require.ErrorIs(t, err, context.Canceled)
	require.Len(t, sink.audio, 1, "no audio may follow the interruption")
}

func TestPipelineStopsWhenTheSpeechWorkerFails(t *testing.T) {
	tts := &fakeTTS{err: errors.New("tts down")}
	// The model keeps streaming until the worker cancels it, so the second
	// clause is never transcribed.
	llm := &interruptibleLLM{block: true, first: "第一句话。", spoken: make(chan struct{}), next: []string{"第二句话。"}}
	p := NewPipeline(Config{LLM: llm, TTS: tts})
	sink := &recordingSink{}

	err := p.Respond(context.Background(), "你好", sink)
	require.ErrorContains(t, err, "tts down")
	require.Equal(t, []string{"第一句话。"}, sink.assistantText)
	require.Empty(t, sink.audio)
	require.Equal(t, []LLMMessage{
		{Role: "user", Text: "你好"},
		{Role: "assistant", Text: "第一句话。"},
	}, p.history)
}

// TestPipelineStreamsLLMWhileTTSIsBusy: a blocked TTS call must not stop the
// LLM stream from finishing; otherwise every clause waits for the previous
// one's synthesis before the next one even exists.
func TestPipelineStreamsLLMWhileTTSIsBusy(t *testing.T) {
	started := make(chan string, 2)
	release := make(chan struct{})
	tts := &fakeTTS{onSpeak: func(text string) {
		started <- text
		if text == "第一句话。" {
			<-release
		}
	}}
	llm := &signallingLLM{
		fragments: []string{"第一句话。", "第二句话。"},
		streamed:  make(chan struct{}),
	}
	p := NewPipeline(Config{LLM: llm, TTS: tts})
	sink := &recordingSink{}
	done := make(chan error, 1)
	go func() { done <- p.Respond(context.Background(), "你好", sink) }()

	select {
	case <-llm.streamed:
	case <-time.After(time.Second):
		t.Fatal("LLM stream waited for the busy TTS worker")
	}
	select {
	case first := <-started:
		require.Equal(t, "第一句话。", first)
	case <-time.After(time.Second):
		t.Fatal("TTS never started")
	}
	close(release)
	require.NoError(t, <-done)
	require.Equal(t, []string{"第一句话。", "第二句话。"}, sink.assistantText)
}

func TestPipelineTranscriptionDeltas(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory})
	sink := &recordingSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1, 2}, sink))
	require.NoError(t, p.PushAudio(ctx, []byte{3, 4}, sink))
	require.True(t, factory.opened == 1, "one recognition stream per utterance")

	session := factory.session
	require.NoError(t, session.partial("你好"))
	require.NoError(t, session.partial("你好呀"))
	text, err := p.CommitUserTurn(ctx, sink)
	require.NoError(t, err)
	require.Equal(t, "你好呀", text)

	require.Equal(t, []string{"你好", "呀"}, sink.userText, "running transcripts are sent as deltas")
	require.Equal(t, 2, session.pushed, "two audio frames, one stream")
}

func TestPipelineSendsStaticTools(t *testing.T) {
	llm := &fakeLLM{fragments: []string{"好的。"}}
	p := NewPipeline(Config{LLM: llm, Tools: []Tool{{FunctionDeclarations: []FunctionDeclaration{{Name: "book"}}}}})

	sink := &recordingSink{}
	require.NoError(t, p.Respond(context.Background(), "订会议室", sink))
	require.Len(t, llm.lastReq.Tools, 1, "Tools set at construction must reach the model")

	// A mid-session swap replaces them.
	require.NoError(t, p.UpdateTools(context.Background(), nil))
	require.NoError(t, p.Respond(context.Background(), "再说一次", sink))
	require.Empty(t, llm.lastReq.Tools)
}

// TestPipelinePassesProviderOptions pins the abstraction: every knob in Config
// reaches the stage it belongs to, instead of being baked into a provider.
func TestPipelinePassesProviderOptions(t *testing.T) {
	factory := &fakeASRFactory{}
	tts := &fakeTTS{}
	llm := &fakeLLM{fragments: []string{"好的。"}}

	asrOpts := ASROptions{Language: "zh-CN", SampleRate: 16000}
	ttsOpts := TTSOptions{Voice: "zh_female_x", Language: "zh", Model: "tts-model", SampleRate: 24000}
	p := NewPipeline(Config{
		ASR:        factory,
		LLM:        llm,
		TTS:        tts,
		ASROptions: asrOpts,
		TTSOptions: ttsOpts,
		LLMOptions: LLMOptions{
			Model:             "gemini-requested",
			SystemInstruction: "be brief",
			Temperature:       0.3,
			MaxOutputTokens:   64,
		},
	})

	ctx := context.Background()
	sink := &recordingSink{}
	require.NoError(t, p.PushAudio(ctx, []byte{1, 2}, sink))
	require.Equal(t, asrOpts, factory.lastOpts)

	require.NoError(t, p.Respond(ctx, "你好", sink))
	require.Equal(t, ttsOpts, tts.lastOpts)
	require.Equal(t, "gemini-requested", llm.lastReq.Model)
	require.Equal(t, "be brief", llm.lastReq.SystemInstruction)
	require.Equal(t, 0.3, llm.lastReq.Temperature)
	require.Equal(t, 64, llm.lastReq.MaxOutputTokens)
}

func TestPipelineASRReopensPerUtterance(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory})
	sink := &recordingSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	_, err := p.CommitUserTurn(ctx, sink)
	require.NoError(t, err)
	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	require.Equal(t, 2, factory.opened)
}

// TestPipelineDropsABrokenASRStream: one failed push must not poison the rest
// of the session — the next frame opens a new recognizer.
func TestPipelineDropsABrokenASRStream(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory})
	sink := &recordingSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	broken := factory.session
	broken.pushErr = errors.New("stream died")
	require.ErrorContains(t, p.PushAudio(ctx, []byte{1}, sink), "stream died")
	require.True(t, broken.closed, "the dead stream is closed")

	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	require.Equal(t, 2, factory.opened)
}

// TestPipelineCloseReleasesTheRecognitionStream: a session teardown mid-utterance
// has to close the vendor socket, or the connection leaks for every dropped call.
func TestPipelineCloseReleasesTheRecognitionStream(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory})
	require.NoError(t, p.PushAudio(context.Background(), []byte{1}, &recordingSink{}))
	require.NotNil(t, factory.session)

	require.NoError(t, p.Close())
	require.True(t, factory.session.closed)
	require.NoError(t, p.Close(), "Close must be idempotent")

	// A pipeline with no recognizer has nothing to release.
	require.NoError(t, NewPipeline(Config{}).Close())
}

func TestBytePlusASRFraming(t *testing.T) {
	var (
		mu       sync.Mutex
		setup    map[string]any
		audio    int
		lastSeen bool
	)

	upgrader := websocket.Upgrader{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "test-key", r.Header.Get("X-Api-Key"))
		require.Equal(t, bytePlusASRDefaultResource, r.Header.Get("X-Api-Resource-Id"))
		require.NotEmpty(t, r.Header.Get("X-Api-Connect-Id"))

		conn, err := upgrader.Upgrade(w, r, nil)
		require.NoError(t, err)
		defer func() { _ = conn.Close() }()

		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			frame, err := parseSAUC(data)
			require.NoError(t, err)
			require.Equal(t, byte(saucVersion), data[0])
			switch frame.messageType {
			case saucTypeFullReq:
				require.NotZero(t, frame.flags&saucFlagSequence, "the setup frame carries a sequence number")
				// The sequence field sits between the header and the size.
				seq := binary.BigEndian.Uint32(data[4:8])
				require.Equal(t, uint32(1), seq)
				size := binary.BigEndian.Uint32(data[8:12])
				require.NoError(t, json.Unmarshal(data[12:12+size], &setup))
				mu.Lock()
				mu.Unlock()
			case saucTypeAudio:
				mu.Lock()
				audio++
				done := frame.flags&saucFlagLast != 0
				lastSeen = done
				mu.Unlock()
				if len(frame.payload) > 0 {
					writeSAUCServerFrame(conn, 0x1, "你好")
				}
				if done {
					writeSAUCServerFrame(conn, 0x3, "你好呀")
					return
				}
			}
		}
	}))
	t.Cleanup(srv.Close)

	asr := &BytePlusASR{APIKey: "test-key", URL: "ws" + strings.TrimPrefix(srv.URL, "http")}
	var partials []string
	session, err := asr.Open(context.Background(), ASROptions{Language: "zh-CN"}, func(text string) error {
		partials = append(partials, text)
		return nil
	})
	require.NoError(t, err)
	t.Cleanup(func() { _ = session.Close() })

	require.NoError(t, session.Push(context.Background(), make([]byte, 3200)))
	require.NoError(t, session.Push(context.Background(), make([]byte, 3200)))

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	final, err := session.Finish(ctx)
	require.NoError(t, err)
	require.Equal(t, "你好呀", final)
	require.Equal(t, []string{"你好"}, partials)

	mu.Lock()
	require.Equal(t, 3, audio, "two audio frames plus the empty last-frame marker")
	require.True(t, lastSeen, "Finish must send a last-frame marker")
	mu.Unlock()

	require.Equal(t, "bigmodel", setup["request"].(map[string]any)["model_name"])
	require.Equal(t, "zh-CN", setup["request"].(map[string]any)["language"], "ASROptions.Language must reach the vendor request")
	require.Equal(t, float64(bytePlusASRDefaultEndWindow), setup["request"].(map[string]any)["end_window_size"],
		"vendor-side endpointing is what makes the early end of turn fire")
	audioCfg := setup["audio"].(map[string]any)
	require.Equal(t, "pcm", audioCfg["format"])
	require.Equal(t, float64(InputSampleRate), audioCfg["sample_rate"])
}

// TestBytePlusASREndWindowRequest: the vendor only endpoint-detects when the
// setup frame carries end_window_size under request, and a client-bracketed
// turn must not ask for it at all (the vendor stops recognizing a stream after
// a definite result).
func TestBytePlusASREndWindowRequest(t *testing.T) {
	cases := []struct {
		name      string
		opts      ASROptions
		provider  int
		wantValue any // nil: the key must be absent
	}{
		{"server VAD default", ASROptions{}, 0, float64(bytePlusASRDefaultEndWindow)},
		{"server VAD override", ASROptions{}, 1500, float64(1500)},
		{"client bracketed", ASROptions{ClientBracketed: true}, 0, nil},
		{"client bracketed ignores the override", ASROptions{ClientBracketed: true}, 1500, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			setups := make(chan map[string]any, 1)
			upgrader := websocket.Upgrader{}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				conn, err := upgrader.Upgrade(w, r, nil)
				if err != nil {
					return
				}
				defer func() { _ = conn.Close() }()
				_, data, err := conn.ReadMessage()
				if err != nil {
					return
				}
				frame, err := parseSAUC(data)
				require.NoError(t, err)
				require.Equal(t, byte(saucTypeFullReq), frame.messageType)
				var setup map[string]any
				require.NoError(t, json.Unmarshal(frame.payload, &setup))
				setups <- setup
				_, _, _ = conn.ReadMessage()
			}))
			t.Cleanup(srv.Close)

			asr := &BytePlusASR{
				APIKey:      "test-key",
				URL:         "ws" + strings.TrimPrefix(srv.URL, "http"),
				EndWindowMS: tc.provider,
			}
			session, err := asr.Open(context.Background(), tc.opts, nil)
			require.NoError(t, err)
			t.Cleanup(func() { _ = session.Close() })

			setup := <-setups
			request, ok := setup["request"].(map[string]any)
			require.True(t, ok, "end_window_size belongs under request")
			got, present := request["end_window_size"]
			if tc.wantValue == nil {
				require.False(t, present, "a client-bracketed turn must not enable vendor endpointing")
				return
			}
			require.True(t, present, "server-side VAD needs the vendor to endpoint")
			require.Equal(t, tc.wantValue, got)
		})
	}
}

func TestBytePlusTTSSpeak(t *testing.T) {
	var gotPath string
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		require.Equal(t, "test-key", r.Header.Get("x-api-key"))
		require.Equal(t, bytePlusTTSEndpoint, r.Header.Get("X-Api-Resource-Id"))
		require.NoError(t, json.NewDecoder(r.Body).Decode(&gotBody))
		// Two documents, like the real endpoint: the decoder must read them in
		// sequence rather than parse one blob.
		_, _ = io.WriteString(w, `{"code":0,"message":"","data":"AQID"}`)
		_, _ = io.WriteString(w, `{"code":0,"message":"","data":"BAUG"}`)
		// The real endpoint ends the stream with this document.
		_, _ = io.WriteString(w, `{"code":20000000,"message":"OK"}`)
	}))
	t.Cleanup(srv.Close)

	tts := &BytePlusTTS{APIKey: "test-key", URL: srv.URL, Speaker: "voice"}
	var frames [][]byte
	require.NoError(t, tts.Speak(context.Background(), "你好。", TTSOptions{}, func(pcm []byte) error {
		frames = append(frames, append([]byte(nil), pcm...))
		return nil
	}))

	require.Equal(t, "/", gotPath)
	require.Equal(t, [][]byte{{1, 2, 3}, {4, 5, 6}}, frames)
	params := gotBody["req_params"].(map[string]any)
	require.Equal(t, "你好。", params["text"])
	require.Equal(t, "voice", params["speaker"])
	audio := params["audio_params"].(map[string]any)
	require.Equal(t, "pcm", audio["format"])
	require.Equal(t, float64(OutputSampleRate), audio["sample_rate"])
}

// TestBytePlusTTSOptionOverrides pins the layering: per-call options win over
// the provider defaults, and the provider defaults win over the vendor default.
func TestBytePlusTTSOptionOverrides(t *testing.T) {
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.NoError(t, json.NewDecoder(r.Body).Decode(&gotBody))
		_, _ = io.WriteString(w, `{"code":20000000,"message":"OK"}`)
	}))
	t.Cleanup(srv.Close)

	tts := &BytePlusTTS{APIKey: "k", URL: srv.URL, Speaker: "provider-voice", Language: "en"}
	require.NoError(t, tts.Speak(context.Background(), "hi", TTSOptions{Voice: "call-voice", Language: "zh", Model: "m"}, func([]byte) error {
		return nil
	}))

	params := gotBody["req_params"].(map[string]any)
	require.Equal(t, "call-voice", params["speaker"])
	require.Equal(t, "zh", params["language"])
	require.Equal(t, "m", params["model"])

	// No per-call options: the provider's own values apply.
	require.NoError(t, tts.Speak(context.Background(), "hi", TTSOptions{}, func([]byte) error {
		return nil
	}))
	params = gotBody["req_params"].(map[string]any)
	require.Equal(t, "provider-voice", params["speaker"])
	require.Equal(t, "en", params["language"])
	require.NotContains(t, params, "model")
}

func TestBytePlusTTSErrorChunk(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"code":0,"data":"AQID"}`)
		_, _ = io.WriteString(w, `{"code":55000000,"message":"quota exceeded"}`)
	}))
	t.Cleanup(srv.Close)

	tts := &BytePlusTTS{APIKey: "k", URL: srv.URL}
	err := tts.Speak(context.Background(), "你好", TTSOptions{}, func([]byte) error { return nil })
	require.ErrorContains(t, err, "quota exceeded")
}

// interruptibleLLM streams one clause and then blocks until its context dies,
// like a reply that is talked over.
type interruptibleLLM struct {
	block   bool
	first   string
	next    []string
	spoken  chan struct{}
	lastReq LLMRequest
}

func (l *interruptibleLLM) Stream(ctx context.Context, req LLMRequest, onText func(string) error) (LLMResult, error) {
	l.lastReq = req
	if err := ctx.Err(); err != nil {
		return LLMResult{}, err
	}
	if l.block {
		if err := onText(l.first); err != nil {
			return LLMResult{}, err
		}
		close(l.spoken)
		<-ctx.Done()
		return LLMResult{}, ctx.Err()
	}
	for _, fragment := range l.next {
		if err := onText(fragment); err != nil {
			return LLMResult{}, err
		}
	}
	return LLMResult{Text: strings.Join(l.next, ""), Usage: UsageMetadata{TotalTokenCount: 1}}, nil
}

// TestPipelineRecordsABargedInTurn: a cancelled turn still belongs to the
// conversation. Dropping it leaves two consecutive user messages in the next
// request, and the model answers the abandoned question before the new one —
// the caller hears the sentence it just interrupted, and its own answer comes
// a minute later.
func TestPipelineRecordsABargedInTurn(t *testing.T) {
	const firstClause = "北京的冬天很冷，记得多穿点衣服，"
	llm := &interruptibleLLM{block: true, first: firstClause, spoken: make(chan struct{}), next: []string{"今天是星期三。"}}
	p := NewPipeline(Config{LLM: llm})
	sink := &recordingSink{}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	// Cancel once the caller has actually received the first clause; cutting
	// before synthesis starts would mean nothing was spoken to record.
	sink.onAssistant = cancel
	require.ErrorIs(t, p.Respond(ctx, "介绍一下北京的冬天", sink), context.Canceled)
	require.Equal(t, []string{firstClause}, sink.assistantText)

	require.Len(t, p.history, 2, "the interrupted reply stays in the conversation")
	require.Equal(t, LLMMessage{Role: "assistant", Text: firstClause}, p.history[1])

	llm.block = false
	require.NoError(t, p.Respond(context.Background(), "今天星期几？", sink))
	require.Equal(t, []LLMMessage{
		{Role: "user", Text: "介绍一下北京的冬天"},
		{Role: "assistant", Text: firstClause},
	}, llm.lastReq.History, "the model must see that the previous question was answered")
	require.Equal(t, "今天星期几？", llm.lastReq.Prompt)
}

// TestPipelineDropsABargedInTurnThatSaidNothing: an interruption before any
// clause leaves only the user's message, so the model answers it with the next
// question instead of twice.
func TestPipelineDropsABargedInTurnThatSaidNothing(t *testing.T) {
	llm := &interruptibleLLM{block: true, first: "北京的冬天很冷，", spoken: make(chan struct{})}
	p := NewPipeline(Config{LLM: llm})
	sink := &recordingSink{}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	require.ErrorIs(t, p.Respond(ctx, "介绍一下北京的冬天", sink), context.Canceled)
	require.Len(t, p.history, 1, "nothing was said, so there is no assistant turn")
}

// TestBytePlusTTSTruncatedStreamIsAnError: a response that ends between JSON
// documents without the finish code was cut short; reporting success would
// truncate the clause silently.
func TestBytePlusTTSTruncatedStreamIsAnError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"code":0,"data":"AQID"}`)
		// No finish document: the connection simply ends.
	}))
	t.Cleanup(srv.Close)

	tts := &BytePlusTTS{APIKey: "k", URL: srv.URL}
	err := tts.Speak(context.Background(), "你好", TTSOptions{}, func([]byte) error { return nil })
	require.ErrorContains(t, err, "without a finish document")
}

// TestPipelineFillsMissingToolResultIDs: Gemini clients are not required to
// echo the function-call id, while an OpenAI-compatible backend rejects a tool
// message without tool_call_id.
func TestPipelineFillsMissingToolResultIDs(t *testing.T) {
	llm := &fakeLLM{
		fragments: []string{"稍等。"},
		toolCalls: []FunctionCall{{ID: "call_7", Name: "book", Args: json.RawMessage(`{"hour":15}`)}},
	}
	p := NewPipeline(Config{LLM: llm})
	sink := &recordingSink{}
	ctx := context.Background()

	require.NoError(t, p.Respond(ctx, "订会议室", sink))
	llm.toolCalls = nil
	llm.fragments = []string{"订好了。"}
	require.NoError(t, p.SubmitToolResults(ctx, []FunctionResponse{{
		Name: "book", Response: json.RawMessage(`{"ok":true}`),
	}}, sink))

	results := llm.lastReq.History[2].ToolResults
	require.Len(t, results, 1)
	require.Equal(t, "call_7", results[0].ID, "the id of the pending call must be restored")
}

// TestPipelineClosesOpenToolCallsWhenTheCallerSpeaks: a caller can talk again
// while a tool call is still open. The calls must be answered with an explicit
// error result in the same history entry as the new words, or every later
// request carries an assistant tool_calls message followed by a plain user
// message — the shape both backends reject.
func TestPipelineClosesOpenToolCallsWhenTheCallerSpeaks(t *testing.T) {
	llm := &fakeLLM{toolCalls: []FunctionCall{
		{ID: "c1", Name: "book"},
		{ID: "c2", Name: "book"},
	}}
	p := NewPipeline(Config{LLM: llm, TTS: &fakeTTS{}})
	sink := &recordingSink{}
	ctx := context.Background()

	require.NoError(t, p.Respond(ctx, "订两个会议室", sink))
	require.Len(t, sink.toolCalls, 2)

	llm.toolCalls = nil
	llm.fragments = []string{"好的。"}
	require.NoError(t, p.Respond(ctx, "算了", sink))

	req := llm.lastReq
	require.Empty(t, req.Prompt, "the tool results and the words travel in history")
	require.Len(t, req.History, 3)
	require.Equal(t, "user", req.History[0].Role)
	require.Len(t, req.History[1].ToolCalls, 2)
	results := req.History[2].ToolResults
	require.Len(t, results, 2, "one response per call")
	require.Equal(t, "c1", results[0].ID)
	require.Equal(t, "c2", results[1].ID)
	require.Contains(t, string(results[0].Response), "not executed")
	require.Equal(t, "算了", req.History[2].Text)
}

// TestPipelinePadsToolCallsTheClientSkipped: a client may return fewer results
// than calls. The missing calls still need a response.
func TestPipelinePadsToolCallsTheClientSkipped(t *testing.T) {
	llm := &fakeLLM{toolCalls: []FunctionCall{
		{ID: "c1", Name: "weather"},
		{ID: "c2", Name: "book"},
	}}
	p := NewPipeline(Config{LLM: llm, TTS: &fakeTTS{}})
	sink := &recordingSink{}
	ctx := context.Background()

	require.NoError(t, p.Respond(ctx, "查天气并订会议室", sink))
	llm.toolCalls = nil
	llm.fragments = []string{"好了。"}
	require.NoError(t, p.SubmitToolResults(ctx, []FunctionResponse{{
		ID: "c1", Name: "weather", Response: json.RawMessage(`{"temp":3}`),
	}}, sink))

	results := llm.lastReq.History[2].ToolResults
	require.Len(t, results, 2)
	require.Equal(t, "c1", results[0].ID)
	require.Equal(t, `{"temp":3}`, string(results[0].Response))
	require.Equal(t, "c2", results[1].ID)
	require.Contains(t, string(results[1].Response), "did not return")
}

// TestPipelinePairsParallelCallsOfTheSameFunction: two calls to the same
// function in one turn are two different operations. The id-less responses a
// Gemini client sends must be consumed one per call, not all bound to the first.
func TestPipelinePairsParallelCallsOfTheSameFunction(t *testing.T) {
	llm := &fakeLLM{toolCalls: []FunctionCall{
		{ID: "c1", Name: "book"},
		{ID: "c2", Name: "book"},
	}}
	p := NewPipeline(Config{LLM: llm, TTS: &fakeTTS{}})
	sink := &recordingSink{}
	ctx := context.Background()

	require.NoError(t, p.Respond(ctx, "订两个会议室", sink))
	llm.toolCalls = nil
	llm.fragments = []string{"订好了。"}
	require.NoError(t, p.SubmitToolResults(ctx, []FunctionResponse{
		{Name: "book", Response: json.RawMessage(`{"room":"A"}`)},
		{Name: "book", Response: json.RawMessage(`{"room":"B"}`)},
	}, sink))

	results := llm.lastReq.History[2].ToolResults
	require.Len(t, results, 2)
	require.Equal(t, "c1", results[0].ID)
	require.JSONEq(t, `{"room":"A"}`, string(results[0].Response))
	require.Equal(t, "c2", results[1].ID)
	require.JSONEq(t, `{"room":"B"}`, string(results[1].Response))
}

// TestPipelineRejectsToolResultsWithNoOpenCall: the caller spoke, which closed
// the calls out; a response arriving afterwards cannot be attached to anything
// and must not enter the history.
func TestPipelineRejectsToolResultsWithNoOpenCall(t *testing.T) {
	p := NewPipeline(Config{LLM: &fakeLLM{}, TTS: &fakeTTS{}})
	err := p.SubmitToolResults(context.Background(), []FunctionResponse{
		{ID: "c1", Name: "book", Response: json.RawMessage(`{"ok":true}`)},
	}, &recordingSink{})
	require.ErrorIs(t, err, ErrNoPendingToolCalls)
	require.Empty(t, p.history)
}

// TestPipelineRecordsASpokenReplyWhenTheVendorFails: text already reached the
// caller when the model stream died. It is part of the conversation even though
// the turn failed; dropping it leaves two user messages in a row.
func TestPipelineRecordsASpokenReplyWhenTheVendorFails(t *testing.T) {
	llm := &fakeLLM{fragments: []string{"第一句。"}, err: errors.New("upstream reset")}
	p := NewPipeline(Config{LLM: llm, TTS: &fakeTTS{}})
	sink := &recordingSink{}

	err := p.Respond(context.Background(), "你好", sink)
	require.ErrorContains(t, err, "upstream reset")
	require.Equal(t, []LLMMessage{
		{Role: "user", Text: "你好"},
		{Role: "assistant", Text: "第一句。"},
	}, p.history)
}

// TestPipelineCommitsThePartialWhenTheFinalizerFails: a final pass that errors
// or times out has one useful transcript left — the line the caller already saw.
// Committing it beats discarding a turn the caller knows they spoke.
func TestPipelineCommitsThePartialWhenTheFinalizerFails(t *testing.T) {
	asr := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: asr})
	sink := &fragmentSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	require.NoError(t, asr.session.partial("你好，今天"))
	asr.session.finish = func(context.Context) (string, error) {
		return "", errors.New("final timed out")
	}

	text, err := p.CommitUserTurn(ctx, sink)
	require.NoError(t, err)
	require.Equal(t, "你好，今天", text)
	require.Equal(t, []string{"你好，今天"}, sink.fragments, "the running line is not resent")
}

// TestPipelineReturnsTheFinalTranscriptWhenReportingFails: the finalizer can
// beat the deadline while a newer LastText is still unreported. The report
// fails on the expired context, but the recognized words must still reach the
// caller instead of turning the turn into an empty drop.
func TestPipelineReturnsTheFinalTranscriptWhenReportingFails(t *testing.T) {
	asr := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: asr})
	sink := &ctxCheckingSink{}
	require.NoError(t, p.PushAudio(context.Background(), []byte{1}, sink))
	asr.session.finish = func(context.Context) (string, error) {
		return "  你好，今天  ", nil
	}
	expired, cancel := context.WithCancel(context.Background())
	cancel()

	text, err := p.CommitUserTurn(expired, sink)
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, "你好，今天", text)
	require.Empty(t, sink.userText)
}

// TestPipelineKeepsTheFinalizerErrorWithNonEmptyFinal: a recognizer can return
// a usable final line together with an error. The transcript must still be
// delivered, and the error must not be silently swallowed once text is present.
func TestPipelineKeepsTheFinalizerErrorWithNonEmptyFinal(t *testing.T) {
	asr := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: asr})
	sink := &fragmentSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	asr.session.finish = func(context.Context) (string, error) {
		return " 你好，今天 ", errors.New("finalizer reported a warning")
	}
	text, err := p.CommitUserTurn(ctx, sink)
	require.ErrorContains(t, err, "finalizer reported a warning")
	require.Equal(t, "你好，今天", text)
	require.Equal(t, []string{"你好，今天"}, sink.fragments)
}

// TestPipelineDropsLatePartialsAfterTheFinal: a recognizer callback can arrive
// after CommitUserTurn already reported the final line. It must not append to
// or rewrite the transcript the turn settled on.
func TestPipelineDropsLatePartialsAfterTheFinal(t *testing.T) {
	asr := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: asr})
	sink := &fragmentSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	require.NoError(t, asr.session.partial("你"))
	asr.session.finish = func(context.Context) (string, error) { return "你好", nil }
	text, err := p.CommitUserTurn(ctx, sink)
	require.NoError(t, err)
	require.Equal(t, "你好", text)
	require.Equal(t, []string{"你", "好"}, sink.fragments)

	// A late extension and a late rewrite both lose to the committed final.
	require.NoError(t, asr.session.partial("你好呀"))
	require.NoError(t, asr.session.partial("你"))
	require.Equal(t, []string{"你", "好"}, sink.fragments)
	require.Empty(t, sink.replaced)
}

// TestPipelineKeepsTranscriptStatePerUtterance: the final of an utterance can
// arrive after the next one has already started streaming. The two transcripts
// need separate delta state, or the late final resets the new utterance's line
// and the client appends it twice.
func TestPipelineKeepsTranscriptStatePerUtterance(t *testing.T) {
	asr := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: asr})
	sink := &fragmentSink{}
	ctx := context.Background()

	// Utterance A opens, then starts finalizing on its own goroutine.
	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	first := asr.session
	finishing := make(chan struct{})
	release := make(chan struct{})
	first.finish = func(context.Context) (string, error) {
		close(finishing)
		<-release
		return "第一句", nil
	}
	type final struct {
		text string
		err  error
	}
	finalA := make(chan final, 1)
	go func() {
		text, err := p.CommitUserTurn(ctx, sink)
		finalA <- final{text: text, err: err}
	}()
	<-finishing

	// Utterance B is already streaming while A's final is in flight.
	require.NoError(t, p.PushAudio(ctx, []byte{2}, sink))
	second := asr.session
	require.NotSame(t, first, second)
	require.NoError(t, second.partial("第二"))

	close(release)
	got := <-finalA
	require.NoError(t, got.err)
	require.Equal(t, "第一句", got.text)

	require.NoError(t, second.partial("第二句"))
	require.Equal(t, []string{"第二", "第一句", "句"}, sink.fragments,
		"B's second partial is a delta of B's own line, not the whole line again")
}

// TestPipelinePrepareDetachesRecognitionStreamSynchronously: the server detaches
// the open utterance before running the finalizer off the reader goroutine, so
// the next utterance's first audio frames cannot enter the stream being
// finalized.
func TestPipelinePrepareDetachesRecognitionStreamSynchronously(t *testing.T) {
	asr := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: asr})
	sink := &fragmentSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	first := asr.session
	finalize := p.PrepareUserTurnCommit()
	require.NotNil(t, finalize)

	// The finalizer has not run yet, but the next utterance already opens its own
	// stream instead of pushing into the one waiting to be finalized.
	require.NoError(t, p.PushAudio(ctx, []byte{2}, sink))
	second := asr.session
	require.NotSame(t, first, second)

	first.finish = func(context.Context) (string, error) { return "第一句", nil }
	require.NoError(t, p.PushAudio(ctx, []byte{3}, sink))
	require.Equal(t, 1, first.pushed, "only the detached utterance's frame reached it")
	require.Equal(t, 2, second.pushed, "the next utterance's frames go to its own stream")

	text, err := finalize(ctx, sink)
	require.NoError(t, err)
	require.Equal(t, "第一句", text)
}

// TestPipelineClosesAFailedTurnOnce: a push error and a concurrent commit can
// both reach the same recognition stream. Only the owner may close it — two
// closes race on the vendor socket.
func TestPipelineClosesAFailedTurnOnce(t *testing.T) {
	asr := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: asr})
	sink := &fragmentSink{}
	ctx := context.Background()

	require.NoError(t, p.PushAudio(ctx, []byte{1}, sink))
	session := asr.session

	pushEntered := make(chan struct{})
	finishStarted := make(chan struct{})
	// The next push enters the stream, then fails while the commit finalizes it.
	session.pushHook = func() error {
		close(pushEntered)
		<-finishStarted
		return errors.New("socket died")
	}
	session.finish = func(context.Context) (string, error) {
		close(finishStarted)
		return "第一句", nil
	}

	pushErr := make(chan error, 1)
	go func() { pushErr <- p.PushAudio(ctx, []byte{2}, sink) }()
	<-pushEntered

	commitDone := make(chan struct{})
	go func() {
		_, _ = p.CommitUserTurn(ctx, sink)
		close(commitDone)
	}()
	<-commitDone
	require.Error(t, <-pushErr)

	require.Equal(t, 1, session.closes, "the turn must be closed exactly once")
}

// TestPipelineRevertsAnUnsentToolCall: if the client-facing ToolCall frame
// fails, the call was never received. It must not stay pending or remain in
// history as an assistant tool_calls entry with no matching result.
func TestPipelineRevertsAnUnsentToolCall(t *testing.T) {
	llm := &fakeLLM{
		fragments: []string{"好的。"},
		toolCalls: []FunctionCall{{ID: "c1", Name: "book"}},
	}
	p := NewPipeline(Config{LLM: llm, TTS: &fakeTTS{}})
	sink := &toolFailSink{
		recordingSink: &recordingSink{},
		err:           errors.New("write failed"),
	}

	err := p.Respond(context.Background(), "订会议室", sink)
	require.ErrorContains(t, err, "write failed")
	require.False(t, p.HasPendingToolCalls())
	require.Empty(t, sink.usageFrames, "a tool call the client never received reports no usage")
	require.Equal(t, []LLMMessage{
		{Role: "user", Text: "订会议室"},
		{Role: "assistant", Text: "好的。"},
	}, p.history)
	err = p.SubmitToolResults(context.Background(), []FunctionResponse{{ID: "c1", Name: "book"}}, &recordingSink{})
	require.ErrorIs(t, err, ErrNoPendingToolCalls)
}

type toolFailSink struct {
	*recordingSink
	err error
}

func (s *toolFailSink) ToolCall(context.Context, []FunctionCall) error { return s.err }

// TestPipelineReportsPendingToolCalls: the server asks before starting a turn
// on a toolResponse, so the answer must flip exactly when the calls are opened
// and consumed.
func TestPipelineReportsPendingToolCalls(t *testing.T) {
	llm := &fakeLLM{toolCalls: []FunctionCall{{ID: "c1", Name: "book"}}}
	p := NewPipeline(Config{LLM: llm, TTS: &fakeTTS{}})
	sink := &recordingSink{}
	ctx := context.Background()

	require.False(t, p.HasPendingToolCalls())
	require.NoError(t, p.Respond(ctx, "订会议室", sink))
	require.True(t, p.HasPendingToolCalls(), "the emitted call is waiting for its result")

	llm.toolCalls = nil
	results := []FunctionResponse{{ID: "c1", Name: "book", Response: json.RawMessage(`{"ok":true}`)}}
	require.NoError(t, p.SubmitToolResults(ctx, results, sink))
	require.False(t, p.HasPendingToolCalls(), "consumed results close the call")
}

// TestPipelineReportsPartialsOnlyWithASTreamingRecognizer: the barge gate
// depends on the ASR stage actually streaming words; without one the server
// must keep the energy-only interruption.
func TestPipelineReportsPartialsOnlyWithASTreamingRecognizer(t *testing.T) {
	require.False(t, NewPipeline(Config{}).ReportsPartials())
	require.True(t, NewPipeline(Config{ASR: &fakeASRFactory{}}).ReportsPartials())
}

// TestPipelineReportsTheRecognizersEndOfUtterance: a recognizer that decides on
// its own that the caller has finished (BytePlus' definite result) hands that
// decision to the sink, which is what lets the server close the turn without
// waiting out its silence hangover.
func TestPipelineReportsTheRecognizersEndOfUtterance(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory, LLM: &fakeLLM{fragments: []string{"好。"}}, TTS: &fakeTTS{}})
	sink := &recordingSink{utteranceEnded: make(chan struct{}, 1)}
	ctx := context.Background()
	t.Cleanup(func() { _ = p.Close() })

	require.NoError(t, p.PushAudio(ctx, []byte("audio"), sink))
	session := factory.session
	require.NotNil(t, session)
	close(session.ended)

	select {
	case <-sink.utteranceEnded:
	case <-time.After(2 * time.Second):
		t.Fatal("the pipeline did not report the recognizer's end of utterance")
	}
}

// TestPipelineDropsAnEndSignalAfterTheTurnWasCommitted: the recognizer can
// report its end just as the session commits the utterance. The signal must not
// reach the sink for a turn that is already over — the next utterance would be
// closed by it.
func TestPipelineDropsAnEndSignalAfterTheTurnWasCommitted(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory, LLM: &fakeLLM{fragments: []string{"好。"}}, TTS: &fakeTTS{}})
	sink := &recordingSink{utteranceEnded: make(chan struct{}, 1)}
	ctx := context.Background()
	t.Cleanup(func() { _ = p.Close() })

	require.NoError(t, p.PushAudio(ctx, []byte("audio"), sink))
	session := factory.session
	_, err := p.CommitUserTurn(ctx, sink)
	require.NoError(t, err)
	close(session.ended)

	select {
	case <-sink.utteranceEnded:
		t.Fatal("an end signal for a committed turn reached the sink")
	case <-time.After(200 * time.Millisecond):
	}
}

// TestPipelineStopsWatchingForTheEndWhenClosed: closing the session must not
// leave a watcher that reports into a torn-down connection.
func TestPipelineStopsWatchingForTheEndWhenClosed(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory, LLM: &fakeLLM{fragments: []string{"好。"}}})
	sink := &recordingSink{utteranceEnded: make(chan struct{}, 1)}

	require.NoError(t, p.PushAudio(context.Background(), []byte("audio"), sink))
	session := factory.session
	require.NoError(t, p.Close())
	close(session.ended)

	select {
	case <-sink.utteranceEnded:
		t.Fatal("the end signal was reported after the pipeline closed")
	case <-time.After(200 * time.Millisecond):
	}
}

// TestPipelineIgnoresTheEndSignalForAPlainSink: the sink is not required to
// accept end-of-utterance reports. A watcher with nowhere to report must not
// stall the next push or the commit.
func TestPipelineIgnoresTheEndSignalForAPlainSink(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory})
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	t.Cleanup(func() { _ = p.Close() })

	require.NoError(t, p.PushAudio(ctx, []byte("audio"), plainSink{}))
	close(factory.session.ended)

	require.NoError(t, p.PushAudio(ctx, []byte("audio"), plainSink{}))
	_, err := p.CommitUserTurn(ctx, plainSink{})
	require.NoError(t, err)
}

// TestPipelineTellsTheRecognizerWhenTheClientBracketsTheTurn: the server may
// not end a turn the client still holds, so a client-bracketed turn must not
// turn on vendor endpointing — BytePlus stops recognizing the stream after a
// definite result, which would drop everything said after a pause.
func TestPipelineTellsTheRecognizerWhenTheClientBracketsTheTurn(t *testing.T) {
	factory := &fakeASRFactory{}
	p := NewPipeline(Config{ASR: factory})
	ctx := context.Background()
	t.Cleanup(func() { _ = p.Close() })

	bracketed := &clientBracketedSink{recordingSink: &recordingSink{}}
	require.NoError(t, p.PushAudio(ctx, []byte("audio"), bracketed))
	require.True(t, factory.lastOpts.ClientBracketed,
		"a client-bracketed turn must not enable vendor endpointing")

	_, err := p.CommitUserTurn(ctx, bracketed)
	require.NoError(t, err)
	require.NoError(t, p.PushAudio(ctx, []byte("audio"), &recordingSink{}))
	require.False(t, factory.lastOpts.ClientBracketed,
		"a server-VAD turn wants the recognizer's own end of utterance")
}

// TestPipelineCloseClosesTheTTS: a provider may hold a warm vendor connection
// (Volcengine TTS does); the session's engine close has to release it.
func TestPipelineCloseClosesTheTTS(t *testing.T) {
	tts := &closeTTS{}
	p := NewPipeline(Config{TTS: tts})
	require.NoError(t, p.Close())
	require.True(t, tts.closed)
}

type closeTTS struct{ closed bool }

func (c *closeTTS) Speak(context.Context, string, TTSOptions, func([]byte) error) error { return nil }
func (c *closeTTS) Close() error                                                        { c.closed = true; return nil }

// --- fakes ---

// plainSink implements Sink and nothing else: no transcript replacement and no
// end-of-utterance reports.
type plainSink struct{}

func (plainSink) UserTranscription(context.Context, string, bool) error { return nil }
func (plainSink) AssistantTranscription(context.Context, string) error  { return nil }
func (plainSink) Audio(context.Context, []byte) error                   { return nil }
func (plainSink) ToolCall(context.Context, []FunctionCall) error        { return nil }
func (plainSink) Usage(context.Context, UsageMetadata) error            { return nil }
func (plainSink) TurnComplete(context.Context) error                    { return nil }

// clientBracketedSink is a recordingSink that says the client owns the turn.
type clientBracketedSink struct {
	*recordingSink
}

func (clientBracketedSink) ClientBracketedTurn() bool { return true }

// ctxCheckingSink behaves like turnSink on a dead finalize context: the
// client-facing report fails with the context error.
type ctxCheckingSink struct {
	recordingSink
}

func (s *ctxCheckingSink) UserTranscription(ctx context.Context, text string, final bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return s.recordingSink.UserTranscription(ctx, text, final)
}

type recordingSink struct {
	userText      []string
	assistantText []string
	audio         [][]byte
	toolCalls     []FunctionCall
	usageFrames   []UsageMetadata
	turnComplete  bool
	onAudio       func()
	onAssistant   func()
	// utteranceEnded receives one value per end-of-utterance report from the
	// recognizer. A nil channel means reports are ignored, which is also what a
	// sink that does not implement UtteranceEndSink does.
	utteranceEnded chan struct{}
}

func (r *recordingSink) UserTranscription(_ context.Context, text string, _ bool) error {
	r.userText = append(r.userText, text)
	return nil
}

func (r *recordingSink) AssistantTranscription(_ context.Context, text string) error {
	r.assistantText = append(r.assistantText, text)
	if r.onAssistant != nil {
		r.onAssistant()
	}
	return nil
}

func (r *recordingSink) Audio(ctx context.Context, pcm []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	r.audio = append(r.audio, pcm)
	if r.onAudio != nil {
		r.onAudio()
	}
	return nil
}

func (r *recordingSink) ToolCall(_ context.Context, calls []FunctionCall) error {
	r.toolCalls = append(r.toolCalls, calls...)
	return nil
}

func (r *recordingSink) Usage(_ context.Context, usage UsageMetadata) error {
	r.usageFrames = append(r.usageFrames, usage)
	return nil
}

func (r *recordingSink) TurnComplete(context.Context) error {
	r.turnComplete = true
	return nil
}

func (r *recordingSink) UserUtteranceEnded(context.Context) error {
	if r.utteranceEnded != nil {
		select {
		case r.utteranceEnded <- struct{}{}:
		default:
		}
	}
	return nil
}

type signallingLLM struct {
	fragments []string
	streamed  chan struct{}
}

func (l *signallingLLM) Stream(_ context.Context, _ LLMRequest, onText func(string) error) (LLMResult, error) {
	for _, fragment := range l.fragments {
		if err := onText(fragment); err != nil {
			return LLMResult{}, err
		}
	}
	close(l.streamed)
	return LLMResult{
		Text:  strings.Join(l.fragments, ""),
		Usage: UsageMetadata{TotalTokenCount: 1},
	}, nil
}

type fakeLLM struct {
	fragments []string
	toolCalls []FunctionCall
	err       error // returned after the fragments, to simulate a vendor failure
	lastReq   LLMRequest
}

func (f *fakeLLM) Stream(_ context.Context, req LLMRequest, onText func(string) error) (LLMResult, error) {
	f.lastReq = req
	for _, fragment := range f.fragments {
		if err := onText(fragment); err != nil {
			return LLMResult{}, err
		}
	}
	if f.err != nil {
		return LLMResult{}, f.err
	}
	text := strings.Join(f.fragments, "")
	return LLMResult{
		Text:      text,
		ToolCalls: f.toolCalls,
		Usage:     UsageMetadata{PromptTokenCount: 3, CandidatesTokenCount: 2, TotalTokenCount: 5},
	}, nil
}

type fakeTTS struct {
	onSpeak  func(text string)
	err      error
	lastOpts TTSOptions
}

func (f *fakeTTS) Speak(_ context.Context, text string, opts TTSOptions, onPCM func([]byte) error) error {
	f.lastOpts = opts
	if f.onSpeak != nil {
		f.onSpeak(text)
	}
	if f.err != nil {
		return f.err
	}
	return onPCM([]byte{0, 0})
}

type fakeASRFactory struct {
	opened   int
	session  *fakeASRSession
	sessions []*fakeASRSession
	lastOpts ASROptions
}

func (f *fakeASRFactory) Open(_ context.Context, opts ASROptions, onPartial func(string) error) (ASRSessionHandle, error) {
	f.opened++
	f.lastOpts = opts
	f.session = &fakeASRSession{onPartial: onPartial, ended: make(chan struct{})}
	f.sessions = append(f.sessions, f.session)
	return f.session, nil
}

type fakeASRSession struct {
	onPartial func(string) error
	final     string // Finish transcript; empty means "你好呀"
	finish    func(context.Context) (string, error)
	pushHook  func() error
	pushErr   error // Push failure, to simulate a broken stream
	pushed    int
	closed    bool
	closes    int
	// ended is the recognizer's own end-of-utterance signal (ASREndSignal).
	ended chan struct{}
}

func (s *fakeASRSession) Ended() <-chan struct{} { return s.ended }

func (s *fakeASRSession) Push(_ context.Context, pcm []byte) error {
	if s.pushHook != nil {
		if err := s.pushHook(); err != nil {
			return err
		}
	}
	if s.pushErr != nil {
		return s.pushErr
	}
	s.pushed++
	return nil
}

func (s *fakeASRSession) Finish(ctx context.Context) (string, error) {
	if s.finish != nil {
		return s.finish(ctx)
	}
	if s.final != "" {
		return s.final, nil
	}
	return "你好呀", nil
}

func (s *fakeASRSession) Close() error {
	s.closed = true
	s.closes++
	return nil
}

func (s *fakeASRSession) partial(text string) error { return s.onPartial(text) }

func writeSAUCServerFrame(conn *websocket.Conn, flags byte, text string) {
	payload, _ := json.Marshal(map[string]any{
		"result": map[string]any{"text": text},
	})
	_ = conn.WriteMessage(websocket.BinaryMessage, saucFrame(saucTypeServer, flags, saucSerialization, 0, payload))
}
