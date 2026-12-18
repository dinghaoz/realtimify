// Command voice-server serves the Gemini Live (BidiGenerateContent)
// WebSocket protocol backed by a scripted pipeline.
//
// It is the protocol conformance harness for the STT + text-LLM + TTS
// pipeline: a client that works against Gemini should connect unchanged and
// complete a turn, receive audio and transcripts, barge in, and round-trip a
// tool call. Swap ScriptedEngine for a real pipeline later; the wire behavior
// is already pinned by tests.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/dinghaoz/realtimify"
	"github.com/dinghaoz/realtimify/web"
)

func main() {
	var (
		listen     = flag.String("listen", ":8090", "listen address")
		apiKey     = flag.String("api-key", "", "require this ?key= / Bearer token (empty = accept any)")
		reply      = flag.String("reply", "This is the scripted mock replying.", "assistant reply text")
		userText   = flag.String("user-transcript", "Hello, this is the user.", "transcript reported for the user's turn")
		audioMS    = flag.Int("audio-ms", 1200, "reply audio duration in milliseconds")
		chunkMS    = flag.Int("chunk-ms", 20, "audio frame size in milliseconds")
		ttfbMS     = flag.Int("ttfb-ms", 250, "delay before the first assistant output")
		scriptPath = flag.String("script", "", "JSON script file (overrides -reply/-user-transcript)")
		loop       = flag.Bool("loop", false, "replay the script instead of repeating its last turn")
		vad        = flag.Bool("vad", true, "detect utterance boundaries server-side (hands-free)")
		verbose    = flag.Bool("v", false, "debug logging")

		llmKey       = flag.String("llm-key", os.Getenv("VERTEX_API_KEY"), "Gemini API key; with -asr-key enables the live pipeline")
		llmProject   = flag.String("llm-project", os.Getenv("VERTEX_PROJECT_ID"), "Vertex project id")
		llmModel     = flag.String("llm-model", "gemini-2.5-flash", "text LLM model")
		asrKey       = flag.String("asr-key", os.Getenv("BYTEPLUS_API_KEY"), "BytePlus Seed Speech API key (ASR + TTS)")
		ttsKey       = flag.String("tts-key", "", "BytePlus TTS key; defaults to -asr-key")
		voice        = flag.String("voice", "zh_female_vv_uranus_bigtts", "BytePlus voice type (音色)")
		asrLanguage  = flag.String("asr-language", "", "ASR language hint (empty = auto)")
		ttsLanguage  = flag.String("tts-language", "", "TTS language hint (empty = auto)")
		ttsModel     = flag.String("tts-model", "", "TTS model (empty = account default)")
		temperature  = flag.Float64("temperature", 0.6, "LLM sampling temperature")
		maxTokens    = flag.Int("max-tokens", 0, "LLM max output tokens (0 = provider default)")
		captionRunes = flag.Int("caption-runes", 200, "max runes per assistant transcription delta")
		system       = flag.String("system", "你是一个实时语音助手。回答口语化、简短，最多两句话。", "fallback system instruction")

		provider        = flag.String("provider", "gemini", "default backend bundle: gemini | doubao")
		bingURL         = flag.String("bing-url", "https://cn.bing.com/search", "Bing endpoint for the demo web_search tool")
		braveKey        = flag.String("brave-key", os.Getenv("BRAVE_SEARCH_API_KEY"), "Brave Search key; when set, web_search tries Brave before Bing")
		braveURL        = flag.String("brave-url", "https://api.search.brave.com/res/v1/web/search", "Brave Search endpoint")
		openaiKey       = flag.String("openai-key", os.Getenv("DEEPSEEK_API_KEY"), "OpenAI-compatible LLM key (DeepSeek / Ark)")
		openaiURL       = flag.String("openai-url", os.Getenv("DEEPSEEK_URL"), "OpenAI-compatible base URL (empty = https://api.deepseek.com)")
		openaiModel     = flag.String("openai-model", "deepseek-chat", "OpenAI-compatible model name")
		volcAppID       = flag.String("volc-appid", os.Getenv("VOLC_APPID"), "Volcengine speech appid (豆包 ASR + TTS)")
		volcToken       = flag.String("volc-token", os.Getenv("VOLC_ACCESS_TOKEN"), "Volcengine speech access token")
		volcVoice       = flag.String("volc-voice", "zh_female_vv_uranus_bigtts", "Volcengine speaker (音色)")
		volcTTSResource = flag.String("volc-tts-resource", "seed-tts-2.0", "Volcengine TTS resource id")
		volcASRResource = flag.String("volc-asr-resource", "volc.seedasr.sauc.duration", "Volcengine ASR resource id")
	)
	flag.Parse()

	level := slog.LevelInfo
	if *verbose {
		level = slog.LevelDebug
	}
	logger := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level}))

	script, err := loadScript(*scriptPath, *userText, *reply, *audioMS, *chunkMS, *ttfbMS, *loop)
	if err != nil {
		logger.Error("load script", "err", err)
		os.Exit(2)
	}

	if *ttsKey == "" {
		*ttsKey = *asrKey
	}
	if *llmKey != "" && *asrKey != "" && *llmProject == "" {
		logger.Error("the gemini pipeline needs -llm-project (or VERTEX_PROJECT_ID)")
		os.Exit(2)
	}

	providers := map[string]providerDef{}
	if *llmKey != "" && *asrKey != "" && *llmProject != "" {
		providers["gemini"] = providerDef{
			id: "gemini", label: "Gemini",
			build: func(instruction string, tools []realtimify.Tool) realtimify.Config {
				return realtimify.Config{
					ASR:        &realtimify.BytePlusASR{APIKey: *asrKey, Language: *asrLanguage},
					LLM:        &realtimify.GeminiLLM{Project: *llmProject, Location: "global", APIKey: *llmKey, ThinkingBudget: new(int)},
					TTS:        &realtimify.BytePlusTTS{APIKey: *ttsKey},
					ASROptions: realtimify.ASROptions{Language: *asrLanguage},
					TTSOptions: realtimify.TTSOptions{Voice: *voice, Language: *ttsLanguage, Model: *ttsModel},
					LLMOptions: realtimify.LLMOptions{
						Model: *llmModel, SystemInstruction: instruction,
						Temperature: *temperature, MaxOutputTokens: *maxTokens,
					},
					Tools: tools, MaxCaptionRunes: *captionRunes,
				}
			},
		}
	}
	if *volcAppID != "" && *volcToken != "" && *openaiKey != "" {
		// 豆包语音 (ASR + TTS) with DeepSeek (or any OpenAI-compatible) text.
		providers["doubao"] = providerDef{
			id: "doubao", label: "豆包 + DeepSeek",
			build: func(instruction string, tools []realtimify.Tool) realtimify.Config {
				return realtimify.Config{
					ASR: &realtimify.VolcASR{AppID: *volcAppID, AccessKey: *volcToken,
						ResourceID: *volcASRResource, Language: *asrLanguage},
					LLM: &realtimify.OpenAILLM{BaseURL: *openaiURL, APIKey: *openaiKey, Model: *openaiModel},
					TTS: &realtimify.VolcTTS{AppID: *volcAppID, AccessKey: *volcToken,
						ResourceID: *volcTTSResource, Voice: *volcVoice},
					ASROptions: realtimify.ASROptions{Language: *asrLanguage},
					TTSOptions: realtimify.TTSOptions{Voice: *volcVoice, SampleRate: 24000},
					LLMOptions: realtimify.LLMOptions{
						Model: *openaiModel, SystemInstruction: instruction,
						Temperature: *temperature, MaxOutputTokens: *maxTokens,
					},
					Tools: tools, MaxCaptionRunes: *captionRunes,
				}
			},
		}
	}
	defaultProvider := pickDefaultProvider(providers, *provider)
	live := defaultProvider != ""
	if !live {
		logger.Warn("no provider configured; serving the scripted reply engine")
	}

	srv := &realtimify.Server{
		APIKey: *apiKey,
		Logger: logger,
		// Hands-free by default: a client may stream microphone audio without
		// bracketing it with activityStart/activityEnd, exactly like Gemini.
		DisableEndpoint: !*vad,
		Engine: func(_ context.Context, setup *realtimify.Setup) (realtimify.Engine, error) {
			voiceName := ""
			if setup.GenerationConfig != nil && setup.GenerationConfig.SpeechConfig != nil &&
				setup.GenerationConfig.SpeechConfig.VoiceConfig != nil &&
				setup.GenerationConfig.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig != nil {
				voiceName = setup.GenerationConfig.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName
			}
			name := setup.Provider
			if name == "" {
				name = defaultProvider
			}
			chosen, ok := providers[name]
			if !ok {
				// A page that remembers a provider this deployment no longer has
				// must still get a working session; the fallback is logged.
				logger.Warn("unknown or unconfigured provider; using default", "requested", setup.Provider, "default", defaultProvider)
				chosen, ok = providers[defaultProvider]
			}
			logger.Info("session setup", "model", setup.Model, "gemini_voice", voiceName,
				"tools", len(setup.Tools), "provider", name, "live", ok)
			if !ok {
				return realtimify.NewScriptedEngine(script), nil
			}

			instruction := *system
			if setup.SystemInstruction != nil {
				var b strings.Builder
				for _, part := range setup.SystemInstruction.Parts {
					b.WriteString(part.Text)
				}
				if text := strings.TrimSpace(b.String()); text != "" {
					instruction = text
				}
			}
			return realtimify.NewPipeline(chosen.build(instruction, setup.Tools)), nil
		},
	}

	mux := http.NewServeMux()
	// Vertex AI path (production uses this one).
	mux.Handle("/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent", srv)
	// AI Studio (generativelanguage) path.
	mux.Handle("/ws/google.ai.generativelanguage.v1beta1.GenerativeService/BidiGenerateContent", srv)
	// The browser test page: press to talk, stream PCM, play the reply. It
	// defaults to the Vertex WebSocket path on the same origin.
	mux.Handle("/", web.Handler())
	// Which bundles this deployment can actually build; the page renders one
	// chip per entry instead of guessing.
	mux.HandleFunc("/providers", func(w http.ResponseWriter, r *http.Request) {
		if !srv.Authorized(r) {
			// The list itself is harmless, but gating it gives the page a way
			// to check a password before asking for the microphone.
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(`{"error":"unauthorized"}`))
			return
		}
		type entry struct {
			ID    string `json:"id"`
			Label string `json:"label"`
		}
		out := struct {
			Default   string  `json:"default"`
			Providers []entry `json:"providers"`
		}{Default: defaultProvider}
		for _, id := range []string{"gemini", "doubao"} {
			if p, ok := providers[id]; ok {
				out.Providers = append(out.Providers, entry{ID: p.id, Label: p.label})
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(out)
	})
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok\n"))
	})

	// Demo tools the page cannot run by itself: the browser has no way around
	// CORS and must not hold search keys, so the same origin runs them behind
	// the same access key.
	toolClient := newToolClient()
	mux.Handle("/tools/web_search", authorized(srv, webSearch(searchBackend{
		Client: toolClient, BraveKey: *braveKey, BraveURL: *braveURL, BingURL: *bingURL,
	})))
	mux.Handle("/tools/fetch_url", authorized(srv, fetchURL(toolClient)))

	httpSrv := &http.Server{
		Addr:              *listen,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		logger.Info("voice-server listening", "addr", *listen,
			"turns", len(script.Turns), "api_key_required", *apiKey != "",
			"brave_search", *braveKey != "")
		if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			logger.Error("listen", "err", err)
			os.Exit(1)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = httpSrv.Shutdown(ctx)
}

func loadScript(path, userText, reply string, audioMS, chunkMS, ttfbMS int, loop bool) (realtimify.Script, error) {
	if path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			return realtimify.Script{}, err
		}
		var script realtimify.Script
		if err := json.Unmarshal(data, &script); err != nil {
			return realtimify.Script{}, err
		}
		if script.ChunkMS == 0 {
			script.ChunkMS = chunkMS
		}
		if script.TTFBMS == 0 {
			script.TTFBMS = ttfbMS
		}
		// The flag is the only way to ask the file's script to loop; the JSON
		// field alone would make "-loop -script x.json" silently do nothing.
		if loop {
			script.Loop = true
		}
		return script, nil
	}
	return realtimify.Script{
		ChunkMS: chunkMS,
		TTFBMS:  ttfbMS,
		Loop:    loop,
		Turns: []realtimify.ScriptTurn{{
			UserTranscript: userText,
			AssistantText:  reply,
			AudioMS:        audioMS,
		}},
	}, nil
}

// providerDef is one selectable backend bundle. The page picks it by id in the
// setup frame; the server builds a fresh pipeline per session.
type providerDef struct {
	id    string
	label string
	build func(systemInstruction string, tools []realtimify.Tool) realtimify.Config
}

// pickDefaultProvider decides which bundle a session gets when the page asks
// for none. Map iteration order is randomized, so the fallback walks the same
// fixed order /providers lists — otherwise the same deployment reports a
// different default from one process start to the next.
func pickDefaultProvider(providers map[string]providerDef, requested string) string {
	if _, ok := providers[requested]; ok {
		return requested
	}
	for _, id := range []string{"gemini", "doubao"} {
		if _, ok := providers[id]; ok {
			return id
		}
	}
	return ""
}
