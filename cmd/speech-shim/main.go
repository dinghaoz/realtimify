// Command speech-shim exposes BytePlus Seed Speech behind the two OpenAI
// speech endpoints that pipeline frameworks expect:
//
//	POST /v1/audio/transcriptions   multipart WAV in, {"text": ...} out
//	POST /v1/audio/speech           {"input": ...} in, raw PCM out
//
// It exists so a mature realtime framework (huggingface/speech-to-speech,
// pipecat, ...) can drive BytePlus ASR and TTS as generic OpenAI-compatible
// providers instead of reimplementing the SAUC protocol and the TTS stream
// format in another language.
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/dinghaoz/realtimify"
)

func main() {
	listen := flag.String("listen", "127.0.0.1:8099", "listen address")
	asrKey := flag.String("asr-key", os.Getenv("BYTEPLUS_API_KEY"), "BytePlus Seed Speech API key (ASR)")
	ttsKey := flag.String("tts-key", "", "BytePlus TTS key; defaults to -asr-key")
	voice := flag.String("voice", "zh_female_vv_uranus_bigtts", "default voice when the request names none")
	ttsModel := flag.String("tts-model", "", "BytePlus TTS model; empty uses the account default")
	language := flag.String("asr-language", "", "ASR language hint (empty = auto)")
	sampleRate := flag.Int("sample-rate", 24000, "TTS output sample rate")
	llmKey := flag.String("llm-key", os.Getenv("VERTEX_API_KEY"), "Gemini API key for /v1/chat/completions (empty disables it)")
	llmProject := flag.String("llm-project", os.Getenv("VERTEX_PROJECT_ID"), "Vertex project id")
	llmModel := flag.String("llm-model", "gemini-2.5-flash", "default text model")
	verbose := flag.Bool("v", false, "debug logging")
	flag.Parse()

	level := slog.LevelInfo
	if *verbose {
		level = slog.LevelDebug
	}
	logger := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level}))

	if *asrKey == "" {
		logger.Error("missing -asr-key (or BYTEPLUS_API_KEY)")
		os.Exit(2)
	}
	if *ttsKey == "" {
		*ttsKey = *asrKey
	}

	asr := &realtimify.BytePlusASR{APIKey: *asrKey}
	tts := &realtimify.BytePlusTTS{APIKey: *ttsKey}

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		text, err := transcribe(r, asr, *language)
		if err != nil {
			logger.Warn("transcription failed", "err", err)
			writeAPIError(w, http.StatusBadGateway, err)
			return
		}
		logger.Info("transcribed", "chars", len([]rune(text)))
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"text": text})
	})

	mux.HandleFunc("/v1/audio/speech", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req struct {
			Input          string `json:"input"`
			Voice          string `json:"voice"`
			Model          string `json:"model"`
			ResponseFormat string `json:"response_format"`
			Speed          any    `json:"speed"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
			writeAPIError(w, http.StatusBadRequest, fmt.Errorf("decode request: %w", err))
			return
		}
		speaker := req.Voice
		if speaker == "" {
			speaker = *voice
		}
		// Frameworks send their own placeholder model name; forwarding it makes
		// BytePlus reject the request with InvalidModel, so the shim owns the
		// model unless the caller names a Seed Speech one explicitly.
		model := *ttsModel
		if strings.HasPrefix(req.Model, "seed") {
			model = req.Model
		}
		format := strings.ToLower(req.ResponseFormat)
		if format == "" {
			format = "pcm"
		}
		if format != "pcm" && format != "wav" {
			writeAPIError(w, http.StatusBadRequest, fmt.Errorf("unsupported response_format %q (want pcm or wav)", format))
			return
		}

		w.Header().Set("Content-Type", "audio/L16")
		if format == "wav" {
			w.Header().Set("Content-Type", "audio/wav")
		}
		w.WriteHeader(http.StatusOK)
		if format == "wav" {
			// Unknown length: the framework reads until the body closes, so the
			// RIFF sizes are left at a value larger than any real clip.
			if _, err := w.Write(wavHeader(*sampleRate, 1, 0x7FFFFFFF)); err != nil {
				return
			}
		}
		flusher, _ := w.(http.Flusher)
		err := realtimify.SpeakText(r.Context(), tts, req.Input, realtimify.TTSOptions{
			Voice:      speaker,
			Model:      model,
			SampleRate: *sampleRate,
		}, func(pcm []byte) error {
			if _, err := w.Write(pcm); err != nil {
				return err
			}
			if flusher != nil {
				flusher.Flush()
			}
			return nil
		})
		if err != nil && r.Context().Err() == nil {
			// The status line is already sent; the truncated body is the signal.
			logger.Warn("synthesis failed mid-stream", "err", err)
		}
	})

	var llm *realtimify.GeminiLLM
	if *llmKey != "" && *llmProject != "" {
		budget := 0
		llm = &realtimify.GeminiLLM{
			Project: *llmProject, Location: "global", APIKey: *llmKey,
			ThinkingBudget: &budget,
		}
		mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
				return
			}
			chatCompletion(w, r, llm, *llmModel)
		})
	} else {
		logger.Warn("no -llm-key/-llm-project: /v1/chat/completions is disabled")
	}

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok\n"))
	})

	srv := &http.Server{Addr: *listen, Handler: mux, ReadHeaderTimeout: 10 * time.Second}
	go func() {
		logger.Info("speech-shim listening", "addr", *listen, "sample_rate", *sampleRate)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			logger.Error("listen", "err", err)
			os.Exit(1)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}

// transcribe accepts the OpenAI transcription request: one audio file, usually
// a 16 kHz mono WAV, and returns the whole utterance's text.
func transcribe(r *http.Request, asr *realtimify.BytePlusASR, language string) (string, error) {
	if err := r.ParseMultipartForm(64 << 20); err != nil {
		return "", fmt.Errorf("parse multipart: %w", err)
	}
	file, _, err := r.FormFile("file")
	if err != nil {
		return "", fmt.Errorf("missing file field: %w", err)
	}
	defer func() { _ = file.Close() }()

	raw, err := io.ReadAll(io.LimitReader(file, 64<<20))
	if err != nil {
		return "", fmt.Errorf("read upload: %w", err)
	}
	pcm, sampleRate, err := pcmFromAudio(raw)
	if err != nil {
		return "", err
	}
	if sampleRate != realtimify.InputSampleRate {
		return "", fmt.Errorf("upload is %d Hz; BytePlus ASR needs %d Hz here (the pipeline resamples before calling)", sampleRate, realtimify.InputSampleRate)
	}

	ctx := r.Context()
	// One recognition stream covers the whole upload, and the caller decides when
	// it ends, so the vendor must not endpoint at a pause inside the file: it
	// stops recognizing the stream after a definite result.
	session, err := asr.Open(ctx, realtimify.ASROptions{Language: language, SampleRate: sampleRate, ClientBracketed: true}, nil)
	if err != nil {
		return "", err
	}
	defer func() { _ = session.Close() }()

	// The vendor wants 100-200 ms chunks; larger frames are rejected.
	const chunk = 3200 // 100 ms of 16 kHz mono int16
	for off := 0; off < len(pcm); off += chunk {
		end := off + chunk
		if end > len(pcm) {
			end = len(pcm)
		}
		if err := session.Push(ctx, pcm[off:end]); err != nil {
			return "", err
		}
	}
	return session.Finish(ctx)
}

// pcmFromAudio strips a RIFF/WAVE header or accepts bare PCM. The rate is
// required for bare PCM by the caller's contract, so bare input is assumed to
// be 16 kHz, which is what every pipeline framework sends.
func pcmFromAudio(data []byte) ([]byte, int, error) {
	if len(data) < 12 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return data, realtimify.InputSampleRate, nil
	}
	rate := realtimify.InputSampleRate
	off := 12
	for off+8 <= len(data) {
		id := string(data[off : off+4])
		size := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		body := off + 8
		switch id {
		case "fmt ":
			if size >= 16 && body+16 <= len(data) {
				rate = int(binary.LittleEndian.Uint32(data[body+4 : body+8]))
				channels := int(binary.LittleEndian.Uint16(data[body+2 : body+4]))
				bits := int(binary.LittleEndian.Uint16(data[body+14 : body+16]))
				if channels != 1 || bits != 16 {
					return nil, 0, fmt.Errorf("upload is %d channel(s) of %d-bit audio; want mono int16", channels, bits)
				}
			}
		case "data":
			if body+size > len(data) {
				size = len(data) - body
			}
			return data[body : body+size], rate, nil
		}
		off = body + size + size%2
	}
	return nil, 0, fmt.Errorf("WAV has no data chunk")
}

func wavHeader(rate, channels, dataLen int) []byte {
	h := make([]byte, 44)
	copy(h[0:4], "RIFF")
	binary.LittleEndian.PutUint32(h[4:8], uint32(36+dataLen))
	copy(h[8:12], "WAVE")
	copy(h[12:16], "fmt ")
	binary.LittleEndian.PutUint32(h[16:20], 16)
	binary.LittleEndian.PutUint16(h[20:22], 1) // PCM
	binary.LittleEndian.PutUint16(h[22:24], uint16(channels))
	binary.LittleEndian.PutUint32(h[24:28], uint32(rate))
	binary.LittleEndian.PutUint32(h[28:32], uint32(rate*channels*2))
	binary.LittleEndian.PutUint16(h[32:34], uint16(channels*2))
	binary.LittleEndian.PutUint16(h[34:36], 16)
	copy(h[36:40], "data")
	binary.LittleEndian.PutUint32(h[40:44], uint32(dataLen))
	return h
}

// chatCompletion adapts the OpenAI chat-completions shape onto the Gemini text
// model, so a pipeline framework can use one base URL for all three stages.
func chatCompletion(w http.ResponseWriter, r *http.Request, llm *realtimify.GeminiLLM, defaultModel string) {
	var req struct {
		Model       string  `json:"model"`
		Stream      bool    `json:"stream"`
		Temperature float64 `json:"temperature"`
		MaxTokens   int     `json:"max_tokens"`
		Messages    []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 4<<20)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, fmt.Errorf("decode request: %w", err))
		return
	}
	if len(req.Messages) == 0 {
		writeAPIError(w, http.StatusBadRequest, fmt.Errorf("messages is empty"))
		return
	}
	// Frameworks often send their own placeholder model name; the shim owns the
	// real one unless the caller names a Gemini model explicitly.
	model := defaultModel
	if strings.HasPrefix(req.Model, "gemini") {
		model = req.Model
	}

	var system strings.Builder
	var history []realtimify.LLMMessage
	last := req.Messages[len(req.Messages)-1]
	prompt := last.Content
	for _, m := range req.Messages[:len(req.Messages)-1] {
		switch m.Role {
		case "system", "developer":
			system.WriteString(m.Content)
		case "assistant":
			history = append(history, realtimify.LLMMessage{Role: "assistant", Text: m.Content})
		default:
			history = append(history, realtimify.LLMMessage{Role: "user", Text: m.Content})
		}
	}
	if last.Role == "system" || last.Role == "developer" {
		system.WriteString(last.Content)
		prompt = ""
	} else if last.Role == "assistant" {
		history = append(history, realtimify.LLMMessage{Role: "assistant", Text: last.Content})
		prompt = ""
	}

	llmReq := realtimify.LLMRequest{
		Model:             model,
		SystemInstruction: system.String(),
		History:           history,
		Prompt:            prompt,
		Temperature:       req.Temperature,
		MaxOutputTokens:   req.MaxTokens,
	}

	if !req.Stream {
		res, err := llm.Stream(r.Context(), llmReq, nil)
		if err != nil {
			writeAPIError(w, http.StatusBadGateway, err)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-shim",
			"object":  "chat.completion",
			"model":   model,
			"choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": res.Text}, "finish_reason": "stop"}},
		})
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	emit := func(delta map[string]any, finish any) error {
		chunk := map[string]any{
			"id":      "chatcmpl-shim",
			"object":  "chat.completion.chunk",
			"model":   model,
			"choices": []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}},
		}
		data, err := json.Marshal(chunk)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
			return err
		}
		if flusher != nil {
			flusher.Flush()
		}
		return nil
	}
	if err := emit(map[string]any{"role": "assistant", "content": ""}, nil); err != nil {
		return
	}
	_, err := llm.Stream(r.Context(), llmReq, func(text string) error {
		return emit(map[string]any{"content": text}, nil)
	})
	if err != nil {
		if r.Context().Err() == nil {
			_ = emit(map[string]any{"content": ""}, "stop")
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		}
		return
	}
	_ = emit(map[string]any{}, "stop")
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
}

func writeAPIError(w http.ResponseWriter, status int, err error) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{"message": err.Error(), "type": "upstream_error"},
	})
}
