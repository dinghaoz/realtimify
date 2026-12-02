package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"

	"github.com/dinghaoz/realtimify"
)

// wav wraps raw PCM in the 44-byte header the shim emits elsewhere.
func wav(t *testing.T, rate, channels int, pcm []byte) []byte {
	t.Helper()
	return append(wavHeader(rate, channels, len(pcm)), pcm...)
}

// TestPCMFromAudioReadsTheWAVHeader: the pipeline frameworks upload a WAV; the
// sample rate inside it decides whether BytePlus can consume the file at all.
func TestPCMFromAudioReadsTheWAVHeader(t *testing.T) {
	pcm := bytes.Repeat([]byte{0x11, 0x22}, 800)
	got, rate, err := pcmFromAudio(wav(t, 16000, 1, pcm))
	require.NoError(t, err)
	require.Equal(t, pcm, got)
	require.Equal(t, 16000, rate)

	got, rate, err = pcmFromAudio(wav(t, 48000, 1, pcm))
	require.NoError(t, err)
	require.Equal(t, pcm, got)
	require.Equal(t, 48000, rate)
}

// TestPCMFromAudioAcceptsBarePCM: the shim's contract is "upload is 16 kHz
// mono"; a client that already sends raw samples must not be misread as WAV.
func TestPCMFromAudioAcceptsBarePCM(t *testing.T) {
	pcm := []byte{1, 2, 3, 4}
	got, rate, err := pcmFromAudio(pcm)
	require.NoError(t, err)
	require.Equal(t, pcm, got)
	require.Equal(t, realtimify.InputSampleRate, rate)
}

// TestPCMFromAudioRejectsAWrongLayout: stereo or 8-bit audio would reach the
// vendor as noise; say why instead of transcribing garbage.
func TestPCMFromAudioRejectsAWrongLayout(t *testing.T) {
	pcm := []byte{1, 2, 3, 4}
	_, _, err := pcmFromAudio(wav(t, 16000, 2, pcm))
	require.ErrorContains(t, err, "mono int16")

	// Eight-bit samples: patch the bits field of a mono header.
	data := wav(t, 16000, 1, pcm)
	binary.LittleEndian.PutUint16(data[34:36], 8)
	_, _, err = pcmFromAudio(data)
	require.ErrorContains(t, err, "mono int16")
}

// TestPCMFromAudioRejectsAHeaderWithoutData: a RIFF file that never reaches a
// data chunk is broken, not an empty utterance.
func TestPCMFromAudioRejectsAHeaderWithoutData(t *testing.T) {
	header := wav(t, 16000, 1, nil)[:36]
	_, _, err := pcmFromAudio(header)
	require.ErrorContains(t, err, "no data chunk")
}

// fakeASR answers one BytePlus streaming recognition session: it counts the
// audio it is handed and reports a final transcript on the last packet. The
// SAUC header is written out here because the framing helpers live in the
// parent package.
func fakeASR(t *testing.T, text string, audioBytes *atomic.Int64) *realtimify.BytePlusASR {
	t.Helper()
	upgrader := websocket.Upgrader{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = c.Close() }()
		for {
			mt, data, err := c.ReadMessage()
			if err != nil || mt != websocket.BinaryMessage || len(data) < 4 {
				return
			}
			// byte 1: message-type nibble, flag nibble.
			switch data[1] >> 4 {
			case 0x02: // audio
				audioBytes.Add(int64(len(data)))
				if data[1]&0x02 == 0 { // not the last packet
					continue
				}
				payload := []byte(`{"result":{"text":"` + text + `"}}`)
				frame := []byte{0x11, 0x09<<4 | 0x02, 0x10, 0x00}
				var size [4]byte
				binary.BigEndian.PutUint32(size[:], uint32(len(payload)))
				frame = append(append(frame, size[:]...), payload...)
				if err := c.WriteMessage(websocket.BinaryMessage, frame); err != nil {
					return
				}
			}
		}
	}))
	t.Cleanup(srv.Close)
	return &realtimify.BytePlusASR{APIKey: "key", URL: "ws" + strings.TrimPrefix(srv.URL, "http")}
}

// transcriptionRequest builds the OpenAI-style multipart upload.
func transcriptionRequest(t *testing.T, audio []byte) *http.Request {
	t.Helper()
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	part, err := mw.CreateFormFile("file", "audio.wav")
	require.NoError(t, err)
	_, err = part.Write(audio)
	require.NoError(t, err)
	require.NoError(t, mw.Close())

	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	return req
}

// TestTranscribeRoundTripsA16kWAV: the endpoint's whole job is upload → PCM →
// vendor stream → text, and the vendor only accepts mono 16 kHz.
func TestTranscribeRoundTripsA16kWAV(t *testing.T) {
	var audioBytes atomic.Int64
	asr := fakeASR(t, "你好世界", &audioBytes)
	pcm := bytes.Repeat([]byte{0x01, 0x02}, 16000/100*8) // 800 ms

	text, err := transcribe(transcriptionRequest(t, wav(t, 16000, 1, pcm)), asr, "")
	require.NoError(t, err)
	require.Equal(t, "你好世界", text)
	require.Greater(t, audioBytes.Load(), int64(0), "the audio must reach the vendor")
}

// TestTranscribeRejectsTheWrongSampleRate: a 48 kHz upload would be misread as
// garbage, so it has to fail before the vendor is dialed.
func TestTranscribeRejectsTheWrongSampleRate(t *testing.T) {
	// No server behind the URL: reaching it would be a bug, not just a failure.
	asr := &realtimify.BytePlusASR{APIKey: "key", URL: "ws://127.0.0.1:1/never"}

	_, err := transcribe(transcriptionRequest(t, wav(t, 48000, 1, []byte{1, 2, 3, 4})), asr, "")
	require.ErrorContains(t, err, "48000 Hz")
}

// TestTranscribeRejectsABrokenUpload: the endpoint is public, so the failures a
// framework actually produces must be 400s with a reason, not a panic or an
// empty transcript.
func TestTranscribeRejectsABrokenUpload(t *testing.T) {
	asr := &realtimify.BytePlusASR{APIKey: "key", URL: "ws://127.0.0.1:1/never"}

	var empty bytes.Buffer
	mw := multipart.NewWriter(&empty)
	require.NoError(t, mw.Close())
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &empty)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	_, err := transcribe(req, asr, "")
	require.ErrorContains(t, err, "missing file field")

	_, err = transcribe(transcriptionRequest(t, wav(t, 16000, 1, nil)[:36]), asr, "")
	require.ErrorContains(t, err, "no data chunk")
}

// fakeGemini answers Gemini's SSE stream and records the request it saw.
type fakeGemini struct {
	srv  *httptest.Server
	path string
	body []byte
}

func newFakeGemini(t *testing.T, chunks ...string) *fakeGemini {
	t.Helper()
	f := &fakeGemini{}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		f.path = r.URL.Path
		f.body, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		var b strings.Builder
		for _, chunk := range chunks {
			b.WriteString("data: " + chunk + "\n\n")
		}
		_, _ = io.WriteString(w, b.String())
	}))
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeGemini) llm() *realtimify.GeminiLLM {
	return &realtimify.GeminiLLM{
		BaseURL: f.srv.URL, Project: "proj", Location: "global",
		Model: "gemini-2.5-flash", APIKey: "key", HTTP: f.srv.Client(),
	}
}

// TestChatCompletionMapsMessagesOntoGemini: the shim exists so a framework can
// use one base URL for all three stages; the OpenAI message list has to become
// Gemini's system instruction + history + prompt without losing roles.
func TestChatCompletionMapsMessagesOntoGemini(t *testing.T) {
	f := newFakeGemini(t, `{"candidates":[{"content":{"parts":[{"text":"现在是下午三点。"}]},"finishReason":"STOP"}]}`)
	reqBody := `{
		"model": "gpt-4o-mini",
		"temperature": 0.3,
		"messages": [
			{"role": "system", "content": "be brief"},
			{"role": "assistant", "content": "你好"},
			{"role": "user", "content": "现在几点"}
		]
	}`
	rec := httptest.NewRecorder()
	chatCompletion(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody)), f.llm(), "gemini-2.5-flash")

	require.Equal(t, http.StatusOK, rec.Code)
	var resp struct {
		Choices []struct {
			Message struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp))
	require.Equal(t, "现在是下午三点。", resp.Choices[0].Message.Content)
	require.Equal(t, "assistant", resp.Choices[0].Message.Role)

	require.Contains(t, f.path, "models/gemini-2.5-flash:streamGenerateContent",
		"a framework's placeholder model name must not reach the Gemini endpoint")
	var upstream struct {
		SystemInstruction struct {
			Parts []struct{ Text string } `json:"parts"`
		} `json:"systemInstruction"`
		Contents []struct {
			Role  string
			Parts []struct{ Text string }
		} `json:"contents"`
	}
	require.NoError(t, json.Unmarshal(f.body, &upstream))
	require.Equal(t, "be brief", upstream.SystemInstruction.Parts[0].Text)
	require.Len(t, upstream.Contents, 2)
	require.Equal(t, "model", upstream.Contents[0].Role, "assistant turns are Gemini's model role")
	require.Equal(t, "你好", upstream.Contents[0].Parts[0].Text)
	require.Equal(t, "user", upstream.Contents[1].Role)
	require.Equal(t, "现在几点", upstream.Contents[1].Parts[0].Text)
}

// TestChatCompletionStreamsOpenAIChunks: the streaming branch is what a
// realtime framework consumes, and it must end with [DONE].
func TestChatCompletionStreamsOpenAIChunks(t *testing.T) {
	f := newFakeGemini(t,
		`{"candidates":[{"content":{"parts":[{"text":"第一句。"}]}}]}`,
		`{"candidates":[{"content":{"parts":[{"text":"第二句。"}]},"finishReason":"STOP"}]}`,
	)
	reqBody := `{"model":"gpt-4o-mini","stream":true,"messages":[{"role":"user","content":"说两句"}]}`
	rec := httptest.NewRecorder()
	chatCompletion(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(reqBody)), f.llm(), "gemini-2.5-flash")

	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, "text/event-stream", rec.Header().Get("Content-Type"))
	body := rec.Body.String()
	require.Contains(t, body, "第一句。")
	require.Contains(t, body, "第二句。")
	require.True(t, strings.HasSuffix(body, "data: [DONE]\n\n"), "the stream must terminate the way OpenAI's does")

	var deltas []string
	for _, line := range strings.Split(body, "\n") {
		if !strings.HasPrefix(line, "data: {") {
			continue
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
		}
		require.NoError(t, json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk))
		if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != "" {
			deltas = append(deltas, chunk.Choices[0].Delta.Content)
		}
	}
	require.Equal(t, []string{"第一句。", "第二句。"}, deltas, "one OpenAI chunk per Gemini part")
}

// TestChatCompletionRejectsAnEmptyMessageList: a decode error or an empty
// messages array must be a 400 the client can act on.
func TestChatCompletionRejectsAnEmptyMessageList(t *testing.T) {
	f := newFakeGemini(t)
	for _, body := range []string{`not json`, `{"messages":[]}`} {
		rec := httptest.NewRecorder()
		chatCompletion(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)), f.llm(), "gemini-2.5-flash")
		require.Equal(t, http.StatusBadRequest, rec.Code, "body %q", body)
	}
}

func TestChatCompletionReportsAnUpstreamFailure(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "quota", http.StatusTooManyRequests)
	}))
	t.Cleanup(srv.Close)
	llm := &realtimify.GeminiLLM{BaseURL: srv.URL, Project: "p", APIKey: "k", HTTP: srv.Client()}

	rec := httptest.NewRecorder()
	chatCompletion(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]}`)), llm, "m")
	require.Equal(t, http.StatusBadGateway, rec.Code)
	require.Contains(t, rec.Body.String(), "429")
}

// TestWriteAPIErrorShape: the error envelope is part of the OpenAI-compatible
// contract the frameworks read.
func TestWriteAPIErrorShape(t *testing.T) {
	rec := httptest.NewRecorder()
	writeAPIError(rec, http.StatusBadRequest, io.ErrUnexpectedEOF)

	require.Equal(t, http.StatusBadRequest, rec.Code)
	var body struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
		} `json:"error"`
	}
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &body))
	require.Equal(t, io.ErrUnexpectedEOF.Error(), body.Error.Message)
	require.Equal(t, "upstream_error", body.Error.Type)
}
