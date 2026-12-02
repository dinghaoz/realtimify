package realtimify

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
)

// VolcASR is Volcengine's large-model streaming recognition (豆包语音 流式语音
// 识别, "sauc"). One websocket carries a whole utterance: a full client request
// with the audio format, then gzip'd audio packets with increasing sequence
// numbers. The last packet carries a *negative* sequence number, which is what
// asks the service for the final transcript — there is no separate commit call.
//
// The audio stream is one packet ahead: Push holds the newest chunk so Finish
// always has a non-empty packet to mark as last (an empty final packet is
// rejected as "empty audio").
type VolcASR struct {
	AppID     string
	AccessKey string
	// ResourceID defaults to volc.seedasr.sauc.duration (2.0, hourly); use
	// volc.seedasr.sauc.concurrent for concurrency billing.
	ResourceID string
	// Endpoint defaults to the 2.0 stream. The plain bigmodel path rejects
	// seed-asr resource ids with "resourceId ... is not allowed".
	Endpoint string
	// Language is an optional recognition hint such as "zh-CN".
	Language string
}

const volcASREndpoint = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"

// Open implements ASR.
func (v *VolcASR) Open(ctx context.Context, opts ASROptions, onPartial func(text string) error) (ASRSessionHandle, error) {
	if v.AppID == "" || v.AccessKey == "" {
		return nil, errors.New("realtimify: volcengine appid/access token is empty")
	}
	endpoint := v.Endpoint
	if endpoint == "" {
		endpoint = volcASREndpoint
	}
	resource := v.ResourceID
	if resource == "" {
		resource = "volc.seedasr.sauc.duration"
	}
	rate := opts.SampleRate
	if rate == 0 {
		rate = 16000
	}
	language := opts.Language
	if language == "" {
		language = v.Language
	}

	header := http.Header{}
	header.Set("X-Api-App-Key", v.AppID)
	header.Set("X-Api-Access-Key", v.AccessKey)
	header.Set("X-Api-Resource-Id", resource)
	header.Set("X-Api-Request-Id", newUUID())

	conn, resp, err := newVendorDialer().DialContext(ctx, endpoint, header)
	if err != nil {
		detail := ""
		if resp != nil {
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
			detail = fmt.Sprintf(" (%d %s %s)", resp.StatusCode, resp.Header.Get("X-Tt-Logid"), strings.TrimSpace(string(body)))
		}
		return nil, fmt.Errorf("realtimify: dial volcengine asr: %w%s", err, detail)
	}

	request := map[string]any{
		"user": map[string]any{"uid": "realtimify"},
		"audio": map[string]any{
			"format": "pcm", "codec": "raw", "rate": rate, "bits": 16, "channel": 1,
		},
		"request": map[string]any{
			"model_name":      "bigmodel",
			"enable_punc":     true,
			"enable_itn":      true,
			"show_utterances": true,
			"result_type":     "full",
			"end_window_size": 800,
		},
	}
	if language != "" {
		request["request"].(map[string]any)["language"] = language
	}
	payload, err := json.Marshal(request)
	if err != nil {
		_ = conn.Close()
		return nil, err
	}
	if err := conn.WriteMessage(websocket.BinaryMessage, volcASRPacket(volcMsgFullClient, volcFlagPositiveSeq, 1, payload)); err != nil {
		_ = conn.Close()
		return nil, err
	}

	s := &volcASRSession{conn: conn, onPartial: onPartial, seq: 1, final: make(chan struct{})}
	go s.readLoop()
	return s, nil
}

// volcASRPacket frames a gzip'd JSON payload. Sequence is present whenever
// flags carry the "with sequence" bit.
func volcASRPacket(msgType, flags byte, seq int32, payload []byte) []byte {
	return volcClientPacket(msgType, flags, volcSerializationJSON, seq, payload)
}

// volcAudioPacket frames raw PCM. Audio-only messages carry no serialization:
// labelling them JSON makes a spec-following server try to decode the samples.
func volcAudioPacket(msgType, flags byte, seq int32, payload []byte) []byte {
	return volcClientPacket(msgType, flags, volcSerializationNone, seq, payload)
}

func volcClientPacket(msgType, flags, serialization byte, seq int32, payload []byte) []byte {
	var buf bytes.Buffer
	buf.Write([]byte{
		0x11,
		byte(msgType<<4) | flags,
		byte(serialization<<4) | volcCompressionGzip,
		0x00,
	})
	_ = binary.Write(&buf, binary.BigEndian, seq)
	compressed := gzipBytes(payload)
	_ = binary.Write(&buf, binary.BigEndian, uint32(len(compressed)))
	buf.Write(compressed)
	return buf.Bytes()
}

func gzipBytes(b []byte) []byte {
	var buf bytes.Buffer
	w := gzip.NewWriter(&buf)
	_, _ = w.Write(b)
	_ = w.Close()
	return buf.Bytes()
}

// volcASRWriteTimeout bounds one push. Push runs on the session's frame loop
// and holds the session mutex, so a vendor that stops reading must not be able
// to block it forever (Close needs the same mutex to break the wait).
const volcASRWriteTimeout = 10 * time.Second

type volcASRSession struct {
	conn      *websocket.Conn
	onPartial func(string) error
	seq       int32
	pending   []byte

	mu     sync.Mutex
	text   string
	err    error
	final  chan struct{}
	closed bool
}

// Push implements ASRSessionHandle.
func (s *volcASRSession) Push(_ context.Context, pcm16k []byte) error {
	if len(pcm16k) == 0 {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return errors.New("realtimify: volcengine asr session is closed")
	}
	tracef("asr push %d bytes (seq %d)", len(pcm16k), s.seq+1)
	previous := s.pending
	s.pending = append([]byte(nil), pcm16k...)
	if previous == nil {
		return nil
	}
	s.seq++
	_ = s.conn.SetWriteDeadline(time.Now().Add(volcASRWriteTimeout))
	if err := s.conn.WriteMessage(websocket.BinaryMessage,
		volcAudioPacket(volcMsgAudioOnlyReq, volcFlagPositiveSeq, s.seq, previous)); err != nil {
		s.err = err
		return err
	}
	return nil
}

// Finish sends the buffered tail as the last packet and waits for the final
// transcript.
func (s *volcASRSession) Finish(ctx context.Context) (string, error) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return "", errors.New("realtimify: volcengine asr session is closed")
	}
	s.closed = true
	tail := s.pending
	s.pending = nil
	var sendErr error
	if len(tail) > 0 {
		s.seq++
		// A negative sequence marks the last packet and triggers the final pass.
		_ = s.conn.SetWriteDeadline(time.Now().Add(volcASRWriteTimeout))
		sendErr = s.conn.WriteMessage(websocket.BinaryMessage,
			volcAudioPacket(volcMsgAudioOnlyReq, volcFlagNegativeSeq, -s.seq, tail))
	} else {
		sendErr = errors.New("realtimify: volcengine asr finished with no audio")
	}
	s.mu.Unlock()
	// The read loop writes err from its own goroutine; read it under the lock.
	s.mu.Lock()
	earlyErr := s.err
	s.mu.Unlock()
	if earlyErr != nil {
		return "", earlyErr
	}
	if sendErr != nil && len(tail) == 0 {
		return "", sendErr
	}

	select {
	case <-s.final:
	case <-ctx.Done():
		return "", ctx.Err()
	case <-time.After(10 * time.Second):
		return "", errors.New("realtimify: volcengine asr timed out waiting for the final transcript")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.err != nil {
		return "", s.err
	}
	tracef("asr final %q", s.text)
	return s.text, nil
}

// Close implements ASRSessionHandle.
func (s *volcASRSession) Close() error {
	s.mu.Lock()
	s.closed = true
	s.mu.Unlock()
	return s.conn.Close()
}

func (s *volcASRSession) readLoop() {
	for {
		_, data, err := s.conn.ReadMessage()
		if err != nil {
			s.mu.Lock()
			if !s.closed || s.err == nil {
				s.err = err
			}
			s.mu.Unlock()
			s.markFinal()
			return
		}
		msgType, flags, code, payload, err := parseVolcASRResponse(data)
		if err != nil {
			s.mu.Lock()
			s.err = err
			s.mu.Unlock()
			s.markFinal()
			return
		}
		if msgType == volcMsgError {
			s.mu.Lock()
			s.err = fmt.Errorf("realtimify: volcengine asr error %d: %s", code, string(payload))
			s.mu.Unlock()
			s.markFinal()
			return
		}
		var body struct {
			Result *struct {
				Text       string `json:"text"`
				Utterances []struct {
					Definite bool   `json:"definite"`
					Text     string `json:"text"`
				} `json:"utterances"`
			} `json:"result"`
		}
		if len(payload) > 0 {
			if err := json.Unmarshal(payload, &body); err != nil {
				s.mu.Lock()
				s.err = fmt.Errorf("realtimify: decode volcengine asr result: %w", err)
				s.mu.Unlock()
				s.markFinal()
				return
			}
		}
		if body.Result != nil && body.Result.Text != "" {
			s.mu.Lock()
			changed := body.Result.Text != s.text
			s.text = body.Result.Text
			s.mu.Unlock()
			// The last frame is the final pass, not a hypothesis: reporting it
			// here would bypass CommitUserTurn's guard against a final that
			// truncates what the client already saw.
			if changed && s.onPartial != nil && flags&volcFlagLastNoSeq == 0 {
				tracef("asr partial %q", body.Result.Text)
				if err := s.onPartial(body.Result.Text); err != nil {
					// The sink refused the text (dead client). Stop reading, but
					// close the final gate so Finish is not left waiting.
					s.mu.Lock()
					if s.err == nil {
						s.err = err
					}
					s.mu.Unlock()
					s.markFinal()
					return
				}
			}
		}
		if flags&volcFlagLastNoSeq != 0 {
			s.markFinal()
			return
		}
	}
}

func (s *volcASRSession) markFinal() {
	select {
	case <-s.final:
	default:
		close(s.final)
	}
}

// parseVolcASRResponse decodes the shared openspeech response envelope: header,
// optional sequence, last-packet flag, optional event, error code, then a
// possibly gzip'd payload.
func parseVolcASRResponse(b []byte) (msgType, flags byte, code uint32, payload []byte, err error) {
	if len(b) < 4 {
		return 0, 0, 0, nil, fmt.Errorf("realtimify: volc asr frame too short (%d bytes)", len(b))
	}
	headerWords := int(b[0] & 0x0f)
	headerBytes := headerWords * 4
	if headerBytes < 4 || headerBytes > len(b) {
		return 0, 0, 0, nil, fmt.Errorf("realtimify: volc asr frame header of %d bytes does not fit in %d", headerBytes, len(b))
	}
	msgType = b[1] >> 4
	flags = b[1] & 0x0f
	compression := b[2] & 0x0f
	rest := b[headerBytes:]
	if flags&volcFlagPositiveSeq != 0 || flags&volcFlagNegativeSeq != 0 {
		if len(rest) < 4 {
			return 0, 0, 0, nil, errors.New("realtimify: volc asr frame missing sequence")
		}
		rest = rest[4:]
	}
	if flags&volcFlagWithEvent != 0 {
		if len(rest) < 4 {
			return 0, 0, 0, nil, errors.New("realtimify: volc asr frame missing event")
		}
		rest = rest[4:]
	}
	switch msgType {
	case volcMsgFullServer, volcMsgFullClient, volcMsgAudioOnlyReq, volcMsgAudioOnlyResp:
		// Request and response frames share the envelope: size then payload.
		// The server only reads responses, but tests and future tools decode
		// the client side the same way.
		if len(rest) < 4 {
			return 0, 0, 0, nil, errors.New("realtimify: volc asr frame missing size")
		}
		size := int(binary.BigEndian.Uint32(rest))
		rest = rest[4:]
		if len(rest) < size {
			return 0, 0, 0, nil, errors.New("realtimify: volc asr payload truncated")
		}
		payload = rest[:size]
	case volcMsgError:
		if len(rest) < 8 {
			return 0, 0, 0, nil, errors.New("realtimify: volc asr error frame truncated")
		}
		code = binary.BigEndian.Uint32(rest)
		size := int(binary.BigEndian.Uint32(rest[4:]))
		rest = rest[8:]
		if len(rest) < size {
			return 0, 0, 0, nil, errors.New("realtimify: volc asr error payload truncated")
		}
		payload = rest[:size]
	default:
		return msgType, flags, 0, nil, nil
	}
	if compression == volcCompressionGzip && len(payload) > 0 {
		out, err := gunzip(payload)
		if err != nil {
			return 0, 0, 0, nil, err
		}
		payload = out
	}
	return msgType, flags, code, payload, nil
}
