package realtimify

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/gorilla/websocket"
	"github.com/stretchr/testify/require"
)

// fakeASRServer records the packets a client sends and answers the last one.
type fakeASRServer struct {
	upgrader websocket.Upgrader
	// onConfig runs after the client's opening request; it is where a test
	// streams partial hypotheses.
	onConfig func(c *websocket.Conn) error
	// onFinal runs when the negative-sequence packet arrives; it answers with
	// the final transcript (or an error frame).
	onFinal func(c *websocket.Conn) error

	mu      sync.Mutex
	dials   int
	packets []asrPacket
}

type asrPacket struct {
	msgType       byte
	flags         byte
	serialization byte
	seq           int32
	body          []byte
}

func (f *fakeASRServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	c, err := f.upgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	defer func() { _ = c.Close() }()

	f.mu.Lock()
	f.dials++
	first := f.dials == 1
	f.mu.Unlock()
	if !first {
		return
	}

	for {
		_, data, err := c.ReadMessage()
		if err != nil {
			return
		}
		packet, err := decodeASRClientFrame(data)
		if err != nil {
			return
		}
		f.mu.Lock()
		f.packets = append(f.packets, packet)
		f.mu.Unlock()

		if packet.msgType == volcMsgFullClient && f.onConfig != nil {
			if err := f.onConfig(c); err != nil {
				return
			}
		}
		if packet.flags&volcFlagNegativeSeq == volcFlagNegativeSeq && f.onFinal != nil {
			if err := f.onFinal(c); err != nil {
				return
			}
		}
	}
}

func (f *fakeASRServer) snapshot() []asrPacket {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]asrPacket(nil), f.packets...)
}

// decodeASRClientFrame reverses volcASRPacket for the tests.
func decodeASRClientFrame(b []byte) (asrPacket, error) {
	if len(b) < 4 {
		return asrPacket{}, errors.New("frame too short")
	}
	p := asrPacket{msgType: b[1] >> 4, flags: b[1] & 0x0f, serialization: b[2] >> 4}
	compression := b[2] & 0x0f
	rest := b[4:]
	if p.flags&(volcFlagPositiveSeq|volcFlagNegativeSeq) != 0 {
		if len(rest) < 4 {
			return p, errors.New("missing sequence")
		}
		p.seq = int32(binary.BigEndian.Uint32(rest))
		rest = rest[4:]
	}
	if len(rest) < 4 {
		return p, errors.New("missing size")
	}
	size := int(binary.BigEndian.Uint32(rest))
	rest = rest[4:]
	if len(rest) < size {
		return p, errors.New("truncated payload")
	}
	p.body = rest[:size]
	if compression == volcCompressionGzip {
		out, err := gunzip(p.body)
		if err != nil {
			return p, err
		}
		p.body = out
	}
	return p, nil
}

// writeASRFrame builds a server frame (gzip'd payload, like the vendor).
// Note the flag masks overlap — the last-packet bit is part of
// volcFlagNegativeSeq — so packet builders must compare whole masks.
func writeASRFrame(c *websocket.Conn, msgType, flags byte, seq int32, payload []byte) error {
	var buf bytes.Buffer
	buf.Write([]byte{0x11, byte(msgType<<4) | flags, byte(volcSerializationJSON<<4) | volcCompressionGzip, 0x00})
	// The client parser expects a sequence field whenever either sequence bit
	// is set, which is also what the live stream sends.
	if flags&(volcFlagPositiveSeq|volcFlagNegativeSeq) != 0 {
		if err := binary.Write(&buf, binary.BigEndian, seq); err != nil {
			return err
		}
	}
	compressed := gzipBytes(payload)
	if err := binary.Write(&buf, binary.BigEndian, uint32(len(compressed))); err != nil {
		return err
	}
	buf.Write(compressed)
	return c.WriteMessage(websocket.BinaryMessage, buf.Bytes())
}

func writeASRResult(c *websocket.Conn, text string, definite bool) error {
	payload, err := json.Marshal(map[string]any{
		"result": map[string]any{
			"text":       text,
			"utterances": []map[string]any{{"definite": definite, "text": text}},
		},
	})
	if err != nil {
		return err
	}
	return writeASRFrame(c, volcMsgFullServer, volcFlagPositiveSeq, 2, payload)
}

func newFakeASR(t *testing.T, f *fakeASRServer) *VolcASR {
	t.Helper()
	ts := httptest.NewServer(f)
	t.Cleanup(ts.Close)
	return &VolcASR{AppID: "app", AccessKey: "token", Endpoint: "ws" + strings.TrimPrefix(ts.URL, "http")}
}

// TestVolcASRHoldsOnePacketBack: the newest chunk is held so Finish always has a
// non-empty packet to mark last; it goes out with a negative sequence, which is
// what asks the vendor for the final transcript.
func TestVolcASRHoldsOnePacketBack(t *testing.T) {
	f := &fakeASRServer{
		onFinal: func(c *websocket.Conn) error {
			return writeASRFrame(c, volcMsgFullServer, volcFlagLastNoSeq, 0,
				[]byte(`{"result":{"text":"你好"}}`))
		},
	}
	asr := newFakeASR(t, f)
	ctx := context.Background()

	session, err := asr.Open(ctx, ASROptions{SampleRate: 16000}, nil)
	require.NoError(t, err)
	defer func() { _ = session.Close() }()

	require.NoError(t, session.Push(ctx, []byte("one")))
	require.NoError(t, session.Push(ctx, []byte("two")))
	require.NoError(t, session.Push(ctx, []byte("three")))
	text, err := session.Finish(ctx)
	require.NoError(t, err)
	require.Equal(t, "你好", text)

	packets := f.snapshot()
	require.Len(t, packets, 4)

	var config map[string]any
	require.NoError(t, json.Unmarshal(packets[0].body, &config))
	require.Equal(t, int32(1), packets[0].seq)
	require.Equal(t, float64(16000), config["audio"].(map[string]any)["rate"])
	require.Equal(t, "bigmodel", config["request"].(map[string]any)["model_name"])

	require.Equal(t, []byte("one"), packets[1].body)
	require.Equal(t, int32(2), packets[1].seq)
	require.Equal(t, []byte("two"), packets[2].body)
	require.Equal(t, []byte("three"), packets[3].body)
	require.Equal(t, int32(-4), packets[3].seq)
	require.NotZero(t, packets[3].flags&volcFlagNegativeSeq)

	// The setup packet is JSON; audio-only packets are raw PCM. Marking audio
	// as JSON makes a spec-following server try to decode the samples.
	require.Equal(t, byte(volcSerializationJSON), packets[0].serialization)
	for _, packet := range packets[1:] {
		require.Equal(t, byte(volcSerializationNone), packet.serialization,
			"audio packet %v must not claim a serialization", packet.seq)
	}
}

// TestVolcASRReportsChangedPartialsOnly: the same hypothesis arriving twice is
// not a second report; a revised one is.
func TestVolcASRReportsChangedPartialsOnly(t *testing.T) {
	f := &fakeASRServer{
		onConfig: func(c *websocket.Conn) error {
			if err := writeASRResult(c, "你好", false); err != nil {
				return err
			}
			if err := writeASRResult(c, "你好", false); err != nil {
				return err
			}
			return writeASRResult(c, "你好，今天", false)
		},
		onFinal: func(c *websocket.Conn) error {
			return writeASRFrame(c, volcMsgFullServer, volcFlagLastNoSeq, 0,
				[]byte(`{"result":{"text":"你好，今天天气怎么样？"}}`))
		},
	}
	asr := newFakeASR(t, f)
	ctx := context.Background()

	var mu sync.Mutex
	var partials []string
	session, err := asr.Open(ctx, ASROptions{}, func(text string) error {
		mu.Lock()
		defer mu.Unlock()
		partials = append(partials, text)
		return nil
	})
	require.NoError(t, err)
	defer func() { _ = session.Close() }()

	require.NoError(t, session.Push(ctx, []byte("audio")))
	text, err := session.Finish(ctx)
	require.NoError(t, err)
	require.Equal(t, "你好，今天天气怎么样？", text)

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []string{"你好", "你好，今天"}, partials)
}

// TestVolcASRServerErrorSurfaces: an error frame fails Finish instead of
// returning an empty transcript that would read as "the user said nothing".
func TestVolcASRServerErrorSurfaces(t *testing.T) {
	f := &fakeASRServer{
		onFinal: func(c *websocket.Conn) error {
			payload := []byte("invalid audio")
			var buf bytes.Buffer
			buf.Write([]byte{0x11, volcMsgError << 4, byte(volcSerializationJSON << 4), 0x00})
			_ = binary.Write(&buf, binary.BigEndian, uint32(45000001))
			_ = binary.Write(&buf, binary.BigEndian, uint32(len(payload)))
			buf.Write(payload)
			return c.WriteMessage(websocket.BinaryMessage, buf.Bytes())
		},
	}
	asr := newFakeASR(t, f)
	ctx := context.Background()

	session, err := asr.Open(ctx, ASROptions{}, nil)
	require.NoError(t, err)
	defer func() { _ = session.Close() }()
	require.NoError(t, session.Push(ctx, []byte("audio")))

	_, err = session.Finish(ctx)
	require.ErrorContains(t, err, "45000001")
	require.ErrorContains(t, err, "invalid audio")
}

func TestVolcASRFinishWithoutAudioFails(t *testing.T) {
	asr := newFakeASR(t, &fakeASRServer{})
	session, err := asr.Open(context.Background(), ASROptions{}, nil)
	require.NoError(t, err)
	defer func() { _ = session.Close() }()

	_, err = session.Finish(context.Background())
	require.ErrorContains(t, err, "finished with no audio")
}

// TestVolcASRPartialErrorEndsTheStream: when the sink rejects a partial (dead
// client), Finish must return that error instead of waiting for a transcript
// that will never be usable.
func TestVolcASRPartialErrorEndsTheStream(t *testing.T) {
	f := &fakeASRServer{
		onConfig: func(c *websocket.Conn) error {
			return writeASRResult(c, "你好", false)
		},
	}
	asr := newFakeASR(t, f)
	ctx := context.Background()

	refused := errors.New("sink is gone")
	session, err := asr.Open(ctx, ASROptions{}, func(string) error { return refused })
	require.NoError(t, err)
	defer func() { _ = session.Close() }()
	require.NoError(t, session.Push(ctx, []byte("audio")))

	_, err = session.Finish(ctx)
	require.ErrorIs(t, err, refused)
}

// TestVolcASRPushAfterFinishFails: a finished session must reject audio rather
// than write it into the next utterance's stream.
func TestVolcASRPushAfterFinishFails(t *testing.T) {
	asr := newFakeASR(t, &fakeASRServer{
		onFinal: func(c *websocket.Conn) error {
			return writeASRFrame(c, volcMsgFullServer, volcFlagLastNoSeq, 0, []byte(`{"result":{"text":"好"}}`))
		},
	})
	ctx := context.Background()
	session, err := asr.Open(ctx, ASROptions{}, nil)
	require.NoError(t, err)
	defer func() { _ = session.Close() }()
	require.NoError(t, session.Push(ctx, []byte("audio")))
	_, err = session.Finish(ctx)
	require.NoError(t, err)

	require.ErrorContains(t, session.Push(ctx, []byte("more")), "session is closed")
}
