package realtimify

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

// VolcTTS is Volcengine's bidirectional streaming speech synthesis ("豆包语音"
// 双向流式). It authenticates with the legacy openspeech console pair
// (appid + access token) and speaks a binary frame protocol:
//
//	byte 0 [7:4] version=1 [3:0] header words=1
//	byte 1 [7:4] message type [3:0] flags
//	byte 2 [7:4] serialization [3:0] compression
//	byte 3 reserved
//	full client frame with event: int32 event, uint32 sidLen + sid, uint32 len + payload
//
// One connection carries connection-scope events (StartConnection) and then any
// number of sequential sessions; this client keeps the connection warm because
// a TLS handshake per clause would cost more than the clause takes to speak.
type VolcTTS struct {
	AppID     string
	AccessKey string
	// ResourceID selects the model generation and billing: seed-tts-1.0 for
	// _mars_/_moon_ voices, seed-tts-2.0 for _uranus_ voices.
	ResourceID string
	// Voice is the default speaker when TTSOptions.Voice is empty.
	Voice string
	// Endpoint defaults to wss://openspeech.bytedance.com/api/v3/tts/bidirection.
	Endpoint string

	conn bidirConnState
}

const volcTTSEndpoint = "wss://openspeech.bytedance.com/api/v3/tts/bidirection"

// volcTTSIdleTimeout bounds how long one read may block. Speech streams never
// pause this long; a silent socket means the vendor or the path is gone.
const volcTTSIdleTimeout = 20 * time.Second

// Volc protocol constants shared by the ASR and TTS clients.
const (
	volcMsgFullClient     = 0b0001
	volcMsgAudioOnlyReq   = 0b0010
	volcMsgFullServer     = 0b1001
	volcMsgAudioOnlyResp  = 0b1011
	volcMsgError          = 0b1111
	volcFlagWithEvent     = 0b0100
	volcFlagPositiveSeq   = 0b0001
	volcFlagLastNoSeq     = 0b0010
	volcFlagNegativeSeq   = 0b0011
	volcSerializationJSON = 0b0001
	volcSerializationNone = 0b0000
	volcCompressionNone   = 0b0000
	volcCompressionGzip   = 0b0001
)

const (
	volcEventStartConnection  = 1
	volcEventFinishConnection = 2
	volcEventConnectionStart  = 50
	volcEventConnectionFail   = 51
	volcEventConnectionFinish = 52
	volcEventStartSession     = 100
	volcEventCancelSession    = 101
	volcEventFinishSession    = 102
	volcEventSessionStart     = 150
	volcEventSessionCancel    = 151
	volcEventSessionFinish    = 152
	volcEventSessionFail      = 153
	volcEventTaskRequest      = 200
	volcEventTTSResponse      = 352
)

// volcFrame builds one frame. Events 1/2/50/51/52 are connection-scope and
// carry no session id.
func volcFrame(msgType, flags byte, event int32, sessionID string, payload []byte) []byte {
	var buf bytes.Buffer
	buf.Write([]byte{
		0x11, // protocol v1, header 4 bytes
		byte(msgType<<4) | flags,
		byte(volcSerializationJSON<<4) | volcCompressionNone,
		0x00,
	})
	if flags&volcFlagWithEvent != 0 {
		_ = binary.Write(&buf, binary.BigEndian, event)
		switch event {
		case volcEventStartConnection, volcEventFinishConnection,
			volcEventConnectionStart, volcEventConnectionFail, volcEventConnectionFinish:
		default:
			_ = binary.Write(&buf, binary.BigEndian, uint32(len(sessionID)))
			buf.WriteString(sessionID)
		}
	}
	_ = binary.Write(&buf, binary.BigEndian, uint32(len(payload)))
	buf.Write(payload)
	return buf.Bytes()
}

// volcMessage is one parsed server frame.
type volcMessage struct {
	msgType   byte
	flags     byte
	event     int32
	sessionID string
	connectID string
	errorCode uint32
	payload   []byte
}

func parseVolcMessage(b []byte) (volcMessage, error) {
	var m volcMessage
	if len(b) < 4 {
		return m, fmt.Errorf("realtimify: volc frame too short (%d bytes)", len(b))
	}
	headerWords := int(b[0] & 0x0f)
	headerBytes := headerWords * 4
	if headerBytes < 4 || headerBytes > len(b) {
		return m, fmt.Errorf("realtimify: volc frame header of %d bytes does not fit in %d", headerBytes, len(b))
	}
	m.msgType = b[1] >> 4
	m.flags = b[1] & 0x0f
	compression := b[2] & 0x0f
	rest := b[headerBytes:]
	if len(rest) < 4 {
		return m, errors.New("realtimify: volc frame has no body")
	}
	if m.flags&volcFlagWithEvent != 0 {
		m.event = int32(binary.BigEndian.Uint32(rest))
		rest = rest[4:]
		switch m.event {
		case volcEventConnectionStart, volcEventConnectionFail, volcEventConnectionFinish:
			if len(rest) < 4 {
				return m, errors.New("realtimify: volc connect frame truncated")
			}
			n := int(binary.BigEndian.Uint32(rest))
			rest = rest[4:]
			if len(rest) < n {
				return m, errors.New("realtimify: volc connect id truncated")
			}
			m.connectID = string(rest[:n])
			rest = rest[n:]
		default:
			if len(rest) < 4 {
				return m, errors.New("realtimify: volc session frame truncated")
			}
			n := int(binary.BigEndian.Uint32(rest))
			rest = rest[4:]
			if len(rest) < n {
				return m, errors.New("realtimify: volc session id truncated")
			}
			m.sessionID = string(rest[:n])
			rest = rest[n:]
		}
	}
	if m.msgType == volcMsgError {
		// Error frames carry the vendor's code and message length before the
		// message itself — not a plain payload length. Reading the message
		// bytes as a length turned every vendor error into "payload truncated"
		// and threw away the code that says what went wrong.
		if len(rest) < 8 {
			return m, errors.New("realtimify: volc error frame truncated")
		}
		m.errorCode = binary.BigEndian.Uint32(rest)
		size := int(binary.BigEndian.Uint32(rest[4:]))
		rest = rest[8:]
		if size < 0 || len(rest) < size {
			return m, fmt.Errorf("realtimify: volc error message of %d bytes does not fit in %d", size, len(rest))
		}
		m.payload = rest[:size]
	} else {
		if len(rest) < 4 {
			if len(rest) == 0 {
				return m, nil
			}
			return m, errors.New("realtimify: volc payload length truncated")
		}
		size := int(binary.BigEndian.Uint32(rest))
		rest = rest[4:]
		if len(rest) < size {
			return m, errors.New("realtimify: volc payload truncated")
		}
		m.payload = rest[:size]
	}
	if compression == volcCompressionGzip && len(m.payload) > 0 {
		out, err := gunzip(m.payload)
		if err != nil {
			return m, err
		}
		m.payload = out
	}
	return m, nil
}

// Open starts one streaming synthesis session on the warm vendor connection.
func (v *VolcTTS) Open(ctx context.Context, opts TTSOptions, onPCM func(pcm []byte) error) (TTSSession, error) {
	if v.AppID == "" || v.AccessKey == "" {
		return nil, errors.New("realtimify: volcengine appid/access token is empty")
	}
	cfg := v.config()
	if opts.Voice == "" && cfg.speaker == "" {
		return nil, errors.New("realtimify: volcengine voice is empty")
	}
	return openBidirSession(ctx, &v.conn, cfg, opts, onPCM)
}

func (v *VolcTTS) config() bidirTTSConfig {
	endpoint := v.Endpoint
	if endpoint == "" {
		endpoint = volcTTSEndpoint
	}
	resource := v.ResourceID
	if resource == "" {
		resource = "seed-tts-2.0"
	}
	headers := http.Header{}
	headers.Set("X-Api-App-Id", v.AppID)
	headers.Set("X-Api-Access-Key", v.AccessKey)
	headers.Set("X-Api-Resource-Id", resource)
	return bidirTTSConfig{
		label:    "volcengine",
		endpoint: endpoint,
		headers:  headers,
		speaker:  v.Voice,
	}
}

// Close releases the warm connection.
func (v *VolcTTS) Close() error { return v.conn.close() }

// newUUID returns a random RFC 4122 version 4 id — the vendor uses it for
// request/connect tracing.
func newUUID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}

// gunzip expands a compressed vendor payload.
func gunzip(b []byte) ([]byte, error) {
	r, err := gzip.NewReader(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("realtimify: gunzip payload: %w", err)
	}
	defer func() { _ = r.Close() }()
	out, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("realtimify: gunzip payload: %w", err)
	}
	return out, nil
}
