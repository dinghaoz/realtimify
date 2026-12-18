# realtimify

A server that speaks the **Gemini Live** (`BidiGenerateContent`) WebSocket
protocol, backed by whatever speech stack you plug in.

A client written against Gemini Live connects unchanged — `setup`,
`realtimeInput` audio chunks, `activityStart`/`activityEnd` (optional), `clientContent`,
`toolResponse`, barge-in, transcriptions — and the server answers with
`serverContent` frames, 24 kHz PCM audio and `turnComplete`.

Like Gemini, the server detects utterance boundaries itself: a client may stream
microphone audio continuously without bracketing it with
`activityStart`/`activityEnd`. A 20 ms energy VAD with an adaptive noise floor
opens a turn after 60 ms of speech, closes it after 1.6 s of silence, keeps
600 ms of pre-roll so an interrupting sentence is not truncated, and raises the
barge-in bar while the assistant is speaking (learning how much of the reply
leaks back into the microphone). The same sustained-speech bar covers the think
time before the reply's first audio, so a cough in that gap cannot cancel an
answer the caller has never heard. `Server.DisableEndpoint` turns this off and
requires the client to drive the boundaries.

Energy knows when the room went quiet, not when the sentence ended. A recognizer
that reports its own end of utterance — BytePlus calls it a definite result —
ends the turn on the next microphone chunk instead of waiting out the 1.6 s
hangover, which is the same answer a semantic end-of-turn model gives. The
shipped BytePlus ASR turns the vendor's endpointing on (`end_window_size`,
`BytePlusASR.EndWindowMS`, default 800 ms), so a server-detected turn ends ~0.7 s
of silence after the last word instead of 1.6 s. The signal is bound to the
utterance it was produced for: one that arrives after the caller has already
started the next sentence is dropped. A hands-free client that streams
microphone audio continuously gets the early end on its next chunk.

Endpointing is only enabled for turns the server itself opened. A turn the
client brackets with `activityStart`/`activityEnd` (or a batch upload through
`cmd/speech-shim`) opens recognition with `ASROptions.ClientBracketed`, which
leaves `end_window_size` out: the server may not commit a turn the client still
holds, and BytePlus stops recognizing a stream after a definite result, so a
pause in the middle of a client-owned turn would silently drop everything said
after it.

Internally it is three swappable stages:

```
microphone PCM ──► ASR ──► text LLM ──► TTS ──► 24 kHz PCM
                    ▲          ▲          ▲
                    └── Config.ASROptions / LLMOptions / TTSOptions
```

Nothing in here is tied to a business domain, and no stage is tied to a vendor:
`ASR`, `TextLLM` and `TTS` are interfaces.

## Wiring

```go
pipeline := realtimify.NewPipeline(realtimify.Config{
	ASR: myASR,   // realtimify.ASR
	LLM: myLLM,   // realtimify.TextLLM
	TTS: myTTS,   // realtimify.TTS

	ASROptions: realtimify.ASROptions{Language: "zh-CN", SampleRate: 16000},
	TTSOptions: realtimify.TTSOptions{Voice: "zh_female_vv_uranus_bigtts", SampleRate: 24000},
	LLMOptions: realtimify.LLMOptions{
		Model:             "gemini-2.5-flash",
		SystemInstruction: "You are a voice assistant. Answer in one short sentence.",
		Temperature:       0.6,
	},
	Tools:          setup.Tools, // function declarations from the client's setup frame
	MaxCaptionRunes: 200,        // caption delta cap; does NOT feed TTS
})

srv := &realtimify.Server{
	APIKey: "client-facing-key",
	Engine: func(ctx context.Context, setup *realtimify.Setup) (realtimify.Engine, error) {
		return pipeline, nil
	},
}
```

### The three stages

| Stage | Interface | Per-call options |
|-------|-----------|------------------|
| Speech to text | `ASR.Open(ctx, ASROptions, onPartial)` → `ASRSessionHandle` | language, sample rate |
| Text generation | `TextLLM.Stream(ctx, LLMRequest, onText)` → `LLMResult` | model, system instruction, temperature, max tokens, tools |
| Speech synthesis | `TTS.Open(ctx, TTSOptions, onPCM)` → `TTSSession{Write, Finish, Close}` | voice (音色), language, model, sample rate, speech rate |

Options are passed on **every call**, not baked into the provider, so one
server can serve sessions in different languages or voices. Providers keep
their own defaults; a per-call value wins over the provider field, which in turn
wins over the vendor default.

Two optional engine capabilities let the server make better turn decisions
without changing the protocol. `StreamingRecognizer` (`ReportsPartials`) says
recognition reports words while the caller is still speaking, which confirms a
barge-in by recognition rather than by energy. `PendingToolCalls`
(`HasPendingToolCalls`) lets the server drop a `toolResponse` that answers no
open call instead of interrupting the reply in progress. An engine that does not
implement them keeps the simpler behavior.

A third, on the recognizer side, is `ASREndSignal` (`ASRSessionHandle.Ended`):
the recognizer's own end-of-utterance decision (BytePlus' definite result) is
reported to the sink through `UtteranceEndSink` (`UserUtteranceEnded`), which
lets the server close its VAD turn before the hangover. The call carries the
utterance it belongs to, so a late signal cannot close the next sentence.
Volcengine's streaming ASR does not produce this signal; its turns keep ending
on energy.

A provider is ~20 lines. Speech synthesis, for example:

```go
type MyTTS struct{ apiKey string }

func (t *MyTTS) Open(ctx context.Context, opts realtimify.TTSOptions, onPCM func([]byte) error) (realtimify.TTSSession, error) {
	// Open ONE streaming synthesis session (e.g. the vendor's bidirectional
	// WebSocket) and return a handle whose Write appends a text fragment to
	// that same session, Finish flushes the remaining audio and waits for the
	// last frame, and Close aborts it (barge-in).
	return nil, nil
}
```

> **The pitfall this interface prevents:** never synthesize one request/session
> per sentence or per clause. Every independent synthesis ends with
> sentence-final intonation, so cutting an English sentence at a comma makes
> the listener hear a full stop mid-sentence. Both BytePlus Seed Speech and
> Volcengine expose a bidirectional streaming WebSocket that accepts a running
> text stream and keeps prosody continuous across it (their docs explicitly say
> not to add your own sentence splitting). The pipeline therefore writes the
> raw LLM fragment stream into one session per reply; captions mirror the same
> fragments (split only when a fragment exceeds `MaxCaptionRunes`) and are
> emitted before the fragment reaches TTS. `TTS` intentionally has **no**
> one-shot `Speak` method (a `SpeakText` helper exists only for non-streaming
> callers), and tests pin one `Open` + multiple `Write`s + one `Finish` per
> reply.

The turn loop is provider-agnostic:

- the raw LLM stream is written into a single TTS session per reply (the vendor
  segments sentences and keeps prosody continuous), so the first audio frame
  does not wait for the whole reply; captions (`assistantTranscription`) follow
  the same fragments immediately before each TTS write and never drive TTS, so
  audio cannot outrun the transcript and an interrupted turn records every
  fragment the caller was shown;
- a tool call is emitted as `toolCall` and **does not** complete the turn; the
  client's `toolResponse` resumes the same turn, and the call/response pair is
  replayed to the model as history. If the caller speaks before the client
  answers, the open calls are closed as "not executed" so the history stays
  valid for every later request; a later `toolResponse` that answers no open
  call is dropped instead of interrupting the reply in progress;
- `activityStart` during playback emits `interrupted` and stops synthesis;
  with server-side VAD the same happens when the caller simply talks over the
  reply — the client does not have to announce it. When the engine streams
  recognition (`Pipeline` with an ASR), energy only *arms* a barge candidate:
  the reply is interrupted on the first recognized word, and a candidate that
  turns out to be room noise is discarded while the reply keeps playing;
- an utterance's closing transcript is produced **off** the socket reader, with
  a 2 s budget (`Server.UserTurnFinalizeTimeout`), so a slow recognizer never
  stalls the microphone stream. A final
  that arrives after the caller has already started the next utterance is still
  delivered as transcription, but its reply is dropped (it would answer a turn
  the caller has moved past);
- running ASR transcripts are reported as `inputTranscription` deltas while the
  user is still speaking. A recognizer that revises an earlier word sends the
  whole line with `replace: true` (a realtimify extension; the Live API's
  transcription frame only has `text`), because a correction cannot be
  expressed as a fragment to append.

## Running the reference server

`cmd/voice-server` ships two engines:

- **scripted** (default) — no credentials, deterministic audio: a protocol
  conformance harness;
- **live** — BytePlus Seed Speech (ASR + TTS) and Gemini (text). Enabled when
  `-llm-key` and `-asr-key` are set.

```bash
go run ./cmd/voice-server \
  -api-key devkey \
  -llm-key "$VERTEX_API_KEY" -llm-project "$VERTEX_PROJECT_ID" -llm-model gemini-2.5-flash \
  -asr-key "$BYTEPLUS_API_KEY" \
  -voice zh_female_vv_uranus_bigtts \
  -asr-language zh-CN \
  -temperature 0.6 \
  -system "你是一个实时语音助手。回答口语化、简短，最多两句话。"
```

Every knob has a flag: `-voice` (音色), `-asr-language`, `-tts-language`,
`-tts-model`, `-llm-model`, `-temperature`, `-max-tokens`, `-caption-runes`,
`-system`, and `-vad` (server-side utterance detection, on by default).
None of them are logged; keys travel in headers only.

### Provider bundles

A deployment can hold more than one speech stack. Each configured bundle is
reported by `GET /providers`, and the browser page renders one chip per entry;
the chosen id travels in the setup frame's `provider` field (an extra field a
real Gemini client simply ignores).

| id | ASR / TTS | text |
|----|-----------|------|
| `gemini` | BytePlus Seed Speech | Gemini via Vertex |
| `doubao` | Volcengine 豆包 (sauc streaming ASR + bidirection TTS) | DeepSeek (any OpenAI-compatible endpoint) |

```bash
go run ./cmd/voice-server -api-key devkey -provider doubao \
  -volc-appid "$VOLC_APPID" -volc-token "$VOLC_ACCESS_TOKEN" \
  -openai-key "$DEEPSEEK_API_KEY" -openai-model deepseek-chat
```

`-api-key` also gates `/providers`, which is what lets the page check a
password before it asks for the microphone. A `?key=` link fills the password
in once and is then stripped from the address bar.

Connect to the same paths Gemini uses:

```
/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent        # Vertex
/ws/google.ai.generativelanguage.v1beta1.GenerativeService/BidiGenerateContent # AI Studio
```

### OpenAI-compatible shim

`cmd/speech-shim` exposes the same BytePlus ASR/TTS as a plain HTTP façade
(`POST /v1/audio/transcriptions`, `POST /v1/audio/speech`) so frameworks that
only speak the OpenAI audio API can be pointed at this stack:

```bash
go run ./cmd/speech-shim -asr-key "$BYTEPLUS_API_KEY" -tts-key "$BYTEPLUS_API_KEY"
```

### Measured latency

Stages are reported with fixed names so numbers from different vendors and
benchmarks stay comparable:

| Stage | Measured (Singapore, `gemini-2.5-flash` + BytePlus Seed Speech) |
|-------|------|
| `turn_decided` → `asr_final` | ~0.25 s |
| `asr_final` → `llm_first` | 0.55–1.45 s (vendor jitter dominates) |
| `llm_first` → `tts_ttfa` | ~0.5 s |
| `turn_decided` → `first_audio` | 1.2–2.4 s, floor ~1.5 s |
| `first_audio` → `turn_complete` | 0.3–0.6 s |

The LLM dominates. Neither ASR finalization nor TTS start is the bottleneck:
BytePlus' bidirectional TTS streams its first audio in 493–583 ms in our
measurements, the same as the unidirectional HTTP endpoint, so the extra
WebSocket session (~210 ms) buys nothing.

`TestServerAddsNoDelayToFirstAudio` guards the server's own contribution, and
`BenchmarkPipelineTurnToFirstAudio` keeps it in the tens of microseconds.

## Testing

```bash
go test -race ./...
```

The suite covers the wire protocol, SAUC framing, TTS stream decoding, caption
chunking, barge-in, tool round trips and option pass-through, all without
network access.

Two groups are worth knowing about:

- **Golden trajectories** (`trajectory_test.go`) pin the entire ordered frame
  stream of a session; audio payloads are stored as hashes. After an intentional
  protocol change, regenerate with
  `go test -run Golden -update-golden` and review the diff.
- **Resilience** (`resilience_test.go`) covers a blocked engine being cancelled
  by barge-in, a vendor error mid-turn leaving the session usable, and a
  disconnect releasing the engine exactly once.

Live vendor tests are behind a build tag and skip themselves without
credentials:

```bash
VERTEX_API_KEY=... VERTEX_PROJECT_ID=... go test -tags livellm ./... -run Live -v
```

Barge-in against the real vendors (`e2e_live_test.go`, tag `livee2e`): a real
WebSocket client sends synthesized speech through ASR → LLM → TTS, then talks
over the playback. Asserts `interrupted` arrives within 2 s, that no audio or
`turnComplete` follows it, that the session answers the next utterance, and
that a barge-in before the first audio abandons the turn silently.

```bash
BYTEPLUS_API_KEY=... VERTEX_API_KEY=... VERTEX_PROJECT_ID=... \
  go test -tags livee2e -run LiveBargeIn -v -timeout 10m
```

`vad_live_test.go` proves the hands-free path with the same vendors: real
synthesized speech is streamed as a microphone would, with **no**
`activityStart`/`activityEnd`, and the server must find the boundaries from
speech and silence alone and answer.

```bash
BYTEPLUS_API_KEY=... DEEPSEEK_API_KEY=... \
  go test -tags livee2e -run LiveServerVAD -v -timeout 5m
```

The vendor contract behind the early end has its own probe: synthesized speech,
then silence and **no** last packet — BytePlus must finalize the utterance inside
its 800 ms window on its own.

```bash
BYTEPLUS_API_KEY=... go test -tags livee2e -run LiveBytePlusEnds -v -timeout 2m
```

The page has its own voice activity rules (JavaScript, `web/index.html`), so the
Go tests cannot see it. The reply-wait lifecycle (the 10 s no-reply timeout,
reply start, and hang-up cleanup) is covered without credentials by
`web/reply_wait_test.mjs`, which runs the inline script in Node with a stub
DOM/WebSocket/AudioContext:

```bash
node --test web/reply_wait_test.mjs
```

`web/e2e/barge_check.py` drives the real page in
Chromium with a fake microphone: the assistant is answering when the caller
talks over it, and the transcript must contain the interrupting sentence from
its first syllable — the regression that turned "巴菲特家族是干什么的？" into
"干什么的？". It needs a running server with real credentials, plus
`pip install playwright && playwright install chromium`.

```bash
python3 web/e2e/barge_check.py --url http://127.0.0.1:8090
```

The 豆包 (Volcengine) stack and any OpenAI-compatible model have their own
probes (`volc_live_test.go`, tag `livee2e`): a barge-in must not poison the warm
TTS connection for the next reply, a synthesized line read back through the
ASR stream must return its transcript, and the OpenAI-compatible client must
stream text plus usage. Each probe skips on missing credentials.

```bash
VOLC_APPID=... VOLC_ACCESS_TOKEN=... DEEPSEEK_API_KEY=... \
  go test -tags livee2e -run 'Volc|OpenAICompatible' -v -timeout 5m
```

## Layout

```
wire.go            Gemini Live wire types
server.go          WebSocket session: setup, input, sink → frames
endpoint.go        server-side VAD (utterance boundaries + barge-in gating)
engine.go          Engine/Sink interfaces + scripted engine
config.go          Config and the three stage interfaces with their options
pipeline.go        ASR → LLM → TTS turn loop
llm.go             Gemini text LLM
byteplus_asr.go    BytePlus Seed ASR 2.0 (SAUC binary framing)
byteplus_tts.go    BytePlus Seed TTS 2.0
cmd/voice-server   reference server (scripted / live engines)
cmd/speech-shim    OpenAI-compatible /v1/audio/{transcriptions,speech} facade
```
