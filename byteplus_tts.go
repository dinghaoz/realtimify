package realtimify

import (
	"context"
	"errors"
	"net/http"
)

// BytePlus Seed TTS 2.0 over the international bidirectional streaming
// WebSocket endpoint. One reply is one streaming session: the LLM's fragments
// are written into the same session (TaskRequest frames) while audio comes back
// (TTSResponse frames), and the vendor segments the fragments into sentences
// and keeps prosody continuous across the reply.
//
// This is deliberately NOT the unidirectional HTTP endpoint. That one accepts
// complete text per request, so a caller that splits a reply into clauses ends
// each clause with sentence-final intonation — audible as a full stop dropped
// into the middle of an English sentence. Sending the whole LLM stream into one
// bidirectional session is the vendor's documented recommendation ("不要额外
// 增加切句或者攒句的逻辑"); see TTS / TTSSession in config.go.
const (
	bytePlusTTSDefaultEndpoint = "wss://voice.ap-southeast-1.bytepluses.com/api/v3/tts/bidirection"
	bytePlusTTSEndpoint        = "seed-tts-2.0"
	defaultBytePlusVoice       = "zh_female_vv_uranus_bigtts"
)

// BytePlusTTS synthesizes streaming text into 24 kHz PCM.
type BytePlusTTS struct {
	APIKey string
	// URL overrides the bidirectional WebSocket endpoint (tests / staging).
	URL        string
	ResourceID string
	// Speaker is the voice type, e.g. "zh_female_vv_uranus_bigtts".
	Speaker string
	// Language is an optional hint such as "zh" or "en".
	Language string
	// Model is an optional TTS model name; empty uses the account default.
	Model string
	// SpeechRate is the provider-default pace offset, in percent of natural
	// speed: 100 is 2x, -50 is 0.5x. Zero keeps the vendor default; a session's
	// TTSOptions.SpeechRate overrides it.
	SpeechRate int

	conn bidirConnState
}

func (t *BytePlusTTS) config() bidirTTSConfig {
	endpoint := t.URL
	if endpoint == "" {
		endpoint = bytePlusTTSDefaultEndpoint
	}
	resource := t.ResourceID
	if resource == "" {
		resource = bytePlusTTSEndpoint
	}
	headers := http.Header{}
	// X-Api-Key, never the URL: this key is shared with ASR and must not land in
	// access logs.
	headers.Set("X-Api-Key", t.APIKey)
	headers.Set("X-Api-Resource-Id", resource)
	return bidirTTSConfig{
		label:      "byteplus",
		endpoint:   endpoint,
		headers:    headers,
		speaker:    t.Speaker,
		language:   t.Language,
		model:      t.Model,
		speechRate: t.SpeechRate,
	}
}

// Open starts one streaming synthesis session.
func (t *BytePlusTTS) Open(ctx context.Context, opts TTSOptions, onPCM func(pcm []byte) error) (TTSSession, error) {
	if t.APIKey == "" {
		return nil, errEmptyBytePlusKey
	}
	cfg := t.config()
	if opts.Voice == "" && cfg.speaker == "" {
		cfg.speaker = defaultBytePlusVoice
	}
	return openBidirSession(ctx, &t.conn, cfg, opts, onPCM)
}

// Close releases the warm vendor connection.
func (t *BytePlusTTS) Close() error { return t.conn.close() }

var errEmptyBytePlusKey = errors.New("realtimify: byteplus tts api key is empty")
