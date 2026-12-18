package realtimify

import "context"

// The pipeline is three swappable stages. Each stage receives its own options
// struct on every call, so a running server can vary the voice, the language or
// the model per session without rebuilding the pipeline.

// ASR turns microphone audio into text. Open is called once per spoken
// utterance; the returned session is fed the whole utterance and closed at its
// end.
type ASR interface {
	// Open starts one recognition stream. onPartial receives running
	// transcripts — the whole current hypothesis, not a delta — while the user
	// is still speaking; an empty callback is allowed for batch providers.
	Open(ctx context.Context, opts ASROptions, onPartial func(text string) error) (ASRSessionHandle, error)
}

// ASROptions configures one recognition stream.
type ASROptions struct {
	// Language is a hint such as "zh-CN" or "en-US"; empty means auto-detect
	// where the provider supports it.
	Language string
	// SampleRate is the PCM rate of the pushed audio. Zero means the provider's
	// default, which is 16000 for every implementation shipped here.
	SampleRate int
	// ClientBracketed says the caller will end this utterance itself
	// (activityStart/activityEnd, or a batch upload). The recognizer must not
	// enable its own endpointing then: nobody may act on an early end while the
	// client still holds the turn, and a vendor that finalizes at a mid-sentence
	// pause would stop recognizing the rest of it — the vendor does not resume a
	// stream after a definite result. Providers that do not endpoint themselves
	// ignore this.
	ClientBracketed bool
}

// ASRSessionHandle is the small surface the pipeline needs from a recognizer.
type ASRSessionHandle interface {
	Push(ctx context.Context, pcm16k []byte) error
	// Finish ends the stream and returns the final transcript.
	Finish(ctx context.Context) (string, error)
	Close() error
}

// ASREndSignal is an optional ASRSessionHandle capability: Ended is closed when
// the recognizer itself decides the utterance is over, before the client asks
// for the final (BytePlus' "definite" result). The server closes a turn it
// opened on that signal instead of waiting out the 1.6 s silence hangover, which
// is the same answer a semantic end-of-turn model gives: the words are over,
// not merely the energy.
//
// It must be safe to call from any goroutine and after Close.
type ASREndSignal interface {
	Ended() <-chan struct{}
}

// TTS opens one streaming synthesis session per assistant reply.
//
// The pipeline writes the LLM's text fragments into the same session as they
// arrive; the provider must let the vendor segment them into sentences and keep
// prosody continuous across the whole reply. Do NOT synthesize one clause per
// call (a new request or session per sentence/comma): every independent
// synthesis ends with sentence-final intonation, which the listener hears as a
// full stop inserted in the middle of a sentence. BytePlus and Volcengine
// expose their bidirectional WebSocket API for exactly this, and both clients
// in this package implement it. The interface intentionally has no one-shot
// Speak method — that shape is the bug.
type TTS interface {
	Open(ctx context.Context, opts TTSOptions, onPCM func(pcm []byte) error) (TTSSession, error)
}

// TTSSession is one open synthesis stream for one assistant reply.
//
// Write appends a text fragment to the stream and never finalizes a sentence.
// Finish signals that no more text will arrive and blocks until every audio
// frame has been delivered. Close aborts the session (barge-in); it is safe
// after Finish and safe to call more than once.
//
// If onPCM returns an error, the session aborts and the error surfaces from
// Write or Finish.
type TTSSession interface {
	Write(text string) error
	Finish() error
	Close() error
}

// SpeakText synthesizes one complete string through the streaming API. It is a
// convenience for non-streaming callers (HTTP shims, probes); the pipeline
// never uses it, because splitting a reply across calls breaks prosody.
func SpeakText(ctx context.Context, tts TTS, text string, opts TTSOptions, onPCM func(pcm []byte) error) error {
	if text == "" {
		return nil
	}
	session, err := tts.Open(ctx, opts, onPCM)
	if err != nil {
		return err
	}
	defer func() { _ = session.Close() }()
	if err := session.Write(text); err != nil {
		return err
	}
	return session.Finish()
}

// TTSOptions configures one synthesis call.
type TTSOptions struct {
	// Voice is the provider's voice identifier (音色). Empty uses the
	// implementation default.
	Voice string
	// Language is an optional hint such as "zh" or "en".
	Language string
	// Model optionally selects the synthesis model.
	Model string
	// SampleRate is the PCM rate handed to onPCM. Zero means the provider's
	// default, which is 24000 for every implementation shipped here.
	SampleRate int
	// SpeechRate speeds synthesis up (positive) or slows it down (negative) as
	// a percentage of the vendor's natural pace: 100 is 2x, -50 is 0.5x. Zero
	// keeps the vendor default. Only implementations that accept a rate at
	// synthesis time act on it.
	SpeechRate int
}

// LLMOptions configures the text-generation stage.
type LLMOptions struct {
	// Model selects the text model; empty uses the provider default.
	Model string
	// SystemInstruction is prepended to every turn.
	SystemInstruction string
	Temperature       float64
	MaxOutputTokens   int
}

// Config wires the three stages and their per-call options.
//
// Only LLM is required for a text-only session; TTS may be nil to skip audio,
// and ASR may be nil when the client sends text through clientContent.
type Config struct {
	ASR ASR
	TTS TTS
	LLM TextLLM

	ASROptions ASROptions
	TTSOptions TTSOptions
	LLMOptions LLMOptions

	// Tools are the function declarations offered to the model on every turn
	// until UpdateTools replaces them.
	Tools []Tool

	// MaxCaptionRunes bounds one AssistantTranscription delta. Captions follow
	// the raw LLM fragments as they arrive (before the same fragment is written
	// to TTS) so audio, captions and aborted-turn history stay in step; only an
	// oversized fragment is split, at a word or soft-punctuation boundary. It
	// only affects captions: TTS receives the raw fragment stream and lets the
	// vendor choose sentence boundaries. Zero means 200 runes.
	MaxCaptionRunes int
}
