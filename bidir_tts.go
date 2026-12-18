package realtimify

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
)

// bidirConnState owns one warm vendor WebSocket connection. Sessions run one
// at a time per connection (the vendor protocol does not allow concurrent
// sessions), so the mutex is held from Open until the session ends.
type bidirConnState struct {
	mu   sync.Mutex
	conn *websocket.Conn
}

func (c *bidirConnState) dropLocked() {
	if c.conn != nil {
		_ = c.conn.Close()
		c.conn = nil
	}
}

func (c *bidirConnState) close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.dropLocked()
	return nil
}

type bidirTTSConfig struct {
	label      string
	endpoint   string
	headers    http.Header
	speaker    string
	language   string
	model      string
	speechRate int
}

// bidirSession is one streaming synthesis session. All text written through a
// session shares one vendor synthesis context: the vendor segments the
// fragments into sentences and keeps prosody continuous across them.
type bidirSession struct {
	st    *bidirConnState
	conn  *websocket.Conn
	sid   string
	onPCM func([]byte) error

	writeMu sync.Mutex

	mu        sync.Mutex
	finished  bool
	aborted   bool
	dropConn  bool
	err       error
	finalErr  error
	done      chan struct{}
	closeOnce sync.Once
	ctx       context.Context
}

// bidirExplicitLanguage maps our short language hints onto the vendor's
// additions.explicit_language codes. "zh" is the code weaver passes for
// Chinese; the vendor spells the same thing "zh-cn".
func bidirExplicitLanguage(lang string) string {
	l := strings.ToLower(strings.TrimSpace(lang))
	switch l {
	case "zh", "zh-cn", "zh_cn":
		return "zh-cn"
	case "en", "en-us", "en_us":
		return "en"
	}
	return l
}

func openBidirSession(ctx context.Context, st *bidirConnState, cfg bidirTTSConfig, opts TTSOptions, onPCM func([]byte) error) (TTSSession, error) {
	speaker := opts.Voice
	if speaker == "" {
		speaker = cfg.speaker
	}
	if speaker == "" {
		return nil, fmt.Errorf("realtimify: %s tts voice is empty", cfg.label)
	}
	sampleRate := opts.SampleRate
	if sampleRate <= 0 {
		sampleRate = OutputSampleRate
	}
	speechRate := opts.SpeechRate
	if speechRate == 0 {
		speechRate = cfg.speechRate
	}
	language := opts.Language
	if language == "" {
		language = cfg.language
	}
	model := opts.Model
	if model == "" {
		model = cfg.model
	}

	audioParams := map[string]any{
		"format":      "pcm",
		"sample_rate": sampleRate,
	}
	if speechRate != 0 {
		audioParams["speech_rate"] = speechRate
	}
	reqParams := map[string]any{
		"speaker":      speaker,
		"audio_params": audioParams,
	}
	if language != "" {
		reqParams["additions"] = map[string]any{"explicit_language": bidirExplicitLanguage(language)}
	}
	if model != "" {
		reqParams["model"] = model
	}

	st.mu.Lock()
	// A warm connection from an earlier reply may have been closed by the
	// vendor while idle. Starting a session on it fails at the first read/write;
	// drop it and redial once so a stale socket does not cost the caller a reply.
	for attempt := 0; ; attempt++ {
		conn, err := st.ensureLocked(ctx, cfg)
		if err != nil {
			st.mu.Unlock()
			return nil, err
		}
		sess, err := startBidirSession(ctx, st, conn, reqParams, onPCM)
		if err == nil {
			return sess, nil
		}
		st.dropLocked()
		if attempt > 0 || ctx.Err() != nil {
			st.mu.Unlock()
			return nil, err
		}
	}
}

func (c *bidirConnState) ensureLocked(ctx context.Context, cfg bidirTTSConfig) (*websocket.Conn, error) {
	if c.conn != nil {
		return c.conn, nil
	}
	conn, err := dialBidirConn(ctx, cfg)
	if err != nil {
		return nil, err
	}
	c.conn = conn
	return conn, nil
}

// dialBidirConn opens the WebSocket and performs the connection-scope
// StartConnection handshake.
func dialBidirConn(ctx context.Context, cfg bidirTTSConfig) (*websocket.Conn, error) {
	headers := cfg.headers.Clone()
	if headers == nil {
		headers = http.Header{}
	}
	headers.Set("X-Api-Connect-Id", newUUID())
	conn, resp, err := newVendorDialer().DialContext(ctx, cfg.endpoint, headers)
	if err != nil {
		detail := ""
		if resp != nil {
			detail = fmt.Sprintf(" (%d %s)", resp.StatusCode, resp.Header.Get("X-Tt-Logid"))
		}
		return nil, fmt.Errorf("realtimify: dial %s tts: %w%s", cfg.label, err, detail)
	}
	if err := writeBidirFrame(conn, volcFrame(volcMsgFullClient, volcFlagWithEvent, volcEventStartConnection, "", []byte("{}"))); err != nil {
		_ = conn.Close()
		return nil, fmt.Errorf("realtimify: %s tts start connection: %w", cfg.label, err)
	}
	_ = conn.SetReadDeadline(time.Now().Add(10 * time.Second))
	for {
		_, data, err := conn.ReadMessage()
		if err != nil {
			_ = conn.Close()
			return nil, fmt.Errorf("realtimify: %s tts connect: %w", cfg.label, err)
		}
		msg, err := parseVolcMessage(data)
		if err != nil {
			_ = conn.Close()
			return nil, err
		}
		if msg.event == volcEventConnectionStart {
			_ = conn.SetReadDeadline(time.Time{})
			return conn, nil
		}
		if msg.msgType == volcMsgError || msg.event == volcEventConnectionFail {
			_ = conn.Close()
			return nil, fmt.Errorf("realtimify: %s tts handshake: %s", cfg.label, string(msg.payload))
		}
	}
}

func writeBidirFrame(conn *websocket.Conn, frame []byte) error {
	_ = conn.SetWriteDeadline(time.Now().Add(10 * time.Second))
	err := conn.WriteMessage(websocket.BinaryMessage, frame)
	_ = conn.SetWriteDeadline(time.Time{})
	return err
}

func startBidirSession(ctx context.Context, st *bidirConnState, conn *websocket.Conn, reqParams map[string]any, onPCM func([]byte) error) (*bidirSession, error) {
	sid := newUUID()
	start, err := json.Marshal(map[string]any{
		"event":      volcEventStartSession,
		"user":       map[string]any{"uid": "realtimify"},
		"req_params": reqParams,
	})
	if err != nil {
		return nil, err
	}
	if err := writeBidirFrame(conn, volcFrame(volcMsgFullClient, volcFlagWithEvent, volcEventStartSession, sid, start)); err != nil {
		return nil, fmt.Errorf("realtimify: tts start session: %w", err)
	}
	_ = conn.SetReadDeadline(time.Now().Add(10 * time.Second))
	for {
		_, data, err := conn.ReadMessage()
		if err != nil {
			return nil, fmt.Errorf("realtimify: tts session start: %w", err)
		}
		msg, err := parseVolcMessage(data)
		if err != nil {
			return nil, err
		}
		if msg.sessionID != "" && msg.sessionID != sid {
			continue
		}
		if msg.msgType == volcMsgError {
			return nil, fmt.Errorf("realtimify: tts error %d: %s", msg.errorCode, string(msg.payload))
		}
		switch msg.event {
		case volcEventSessionStart:
			_ = conn.SetReadDeadline(time.Time{})
			s := &bidirSession{
				st:       st,
				conn:     conn,
				sid:      sid,
				onPCM:    onPCM,
				done:     make(chan struct{}),
				ctx:      ctx,
				dropConn: true,
			}
			go s.readLoop()
			go func() {
				select {
				case <-ctx.Done():
					s.abort(ctx.Err())
				case <-s.done:
				}
			}()
			return s, nil
		case volcEventConnectionFail, volcEventSessionFail:
			return nil, fmt.Errorf("realtimify: tts session failed: %s", string(msg.payload))
		case volcEventSessionFinish, volcEventSessionCancel:
			return nil, errors.New("realtimify: tts session ended before it started")
		}
	}
}

func (s *bidirSession) readLoop() {
	defer s.end()
	for {
		_ = s.conn.SetReadDeadline(time.Now().Add(volcTTSIdleTimeout))
		_, data, err := s.conn.ReadMessage()
		if err != nil {
			s.mu.Lock()
			aborted := s.aborted
			s.mu.Unlock()
			if !aborted {
				if ctxErr := s.ctx.Err(); ctxErr != nil {
					s.fail(ctxErr)
				} else {
					s.fail(err)
				}
			}
			return
		}
		msg, err := parseVolcMessage(data)
		if err != nil {
			s.fail(err)
			return
		}
		if msg.sessionID != "" && msg.sessionID != s.sid {
			continue
		}
		if os.Getenv("VOLC_TRACE") != "" {
			fmt.Fprintf(os.Stderr, "frame type=%b flags=%b event=%d len=%d %s\n", msg.msgType, msg.flags, msg.event, len(msg.payload), string(msg.payload[:min(len(msg.payload), 300)]))
		}
		if msg.msgType == volcMsgError {
			s.fail(fmt.Errorf("realtimify: tts error %d: %s", msg.errorCode, string(msg.payload)))
			return
		}
		switch msg.event {
		case volcEventConnectionFail, volcEventSessionFail:
			s.fail(fmt.Errorf("realtimify: tts session failed: %s", string(msg.payload)))
			return
		case volcEventTTSResponse:
			if len(msg.payload) > 0 && s.onPCM != nil {
				if err := s.onPCM(msg.payload); err != nil {
					s.mu.Lock()
					already := s.aborted
					s.mu.Unlock()
					if !already {
						s.sendCancel()
					}
					s.fail(err)
					return
				}
			}
		case volcEventSessionFinish:
			s.mu.Lock()
			s.finished = true
			s.dropConn = false
			s.mu.Unlock()
			return
		case volcEventSessionCancel:
			s.fail(errors.New("realtimify: tts session was cancelled"))
			return
		}
	}
}

func (s *bidirSession) fail(err error) {
	s.mu.Lock()
	if s.err == nil {
		s.err = err
	}
	s.dropConn = true
	s.mu.Unlock()
}

// end releases the warm connection's slot exactly once when the read loop
// exits. A clean SessionFinished keeps the socket; anything else drops it so
// the next session cannot read stale frames from the abandoned one.
func (s *bidirSession) end() {
	s.mu.Lock()
	if !s.finished {
		s.dropConn = true
		if s.err == nil {
			s.err = errors.New("realtimify: tts session ended without SessionFinished")
		}
	}
	if s.dropConn {
		s.st.dropLocked()
	}
	s.finalErr = s.err
	s.mu.Unlock()
	s.st.mu.Unlock()
	close(s.done)
}

func (s *bidirSession) sendCancel() {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	_ = s.conn.SetWriteDeadline(time.Now().Add(time.Second))
	_ = s.conn.WriteMessage(websocket.BinaryMessage,
		volcFrame(volcMsgFullClient, volcFlagWithEvent, volcEventCancelSession, s.sid, []byte("{}")))
	_ = s.conn.SetWriteDeadline(time.Time{})
}

func (s *bidirSession) abort(err error) {
	s.mu.Lock()
	if s.finished || s.aborted {
		s.mu.Unlock()
		<-s.done
		return
	}
	s.aborted = true
	s.dropConn = true
	if s.err == nil {
		s.err = err
	}
	s.mu.Unlock()
	s.sendCancel()
	_ = s.conn.Close()
	<-s.done
}

func (s *bidirSession) writeFrame(frame []byte) error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	s.mu.Lock()
	over := s.finished || s.aborted || s.err != nil
	conn := s.conn
	s.mu.Unlock()
	if over {
		if s.err != nil {
			return s.err
		}
		return errors.New("realtimify: tts session is closed")
	}
	if err := writeBidirFrame(conn, frame); err != nil {
		s.fail(err)
		_ = conn.Close()
		return err
	}
	return nil
}

// Write appends one text fragment to the open session. It never finalizes a
// sentence; the vendor buffers fragments and cuts sentences itself.
func (s *bidirSession) Write(text string) error {
	if text == "" {
		return nil
	}
	payload, err := json.Marshal(map[string]any{
		"event":      volcEventTaskRequest,
		"req_params": map[string]any{"text": text},
	})
	if err != nil {
		return err
	}
	return s.writeFrame(volcFrame(volcMsgFullClient, volcFlagWithEvent, volcEventTaskRequest, s.sid, payload))
}

// Finish signals that no more text will arrive and waits for the vendor to
// finish synthesizing every buffered fragment.
func (s *bidirSession) Finish() error {
	if err := s.writeFrame(volcFrame(volcMsgFullClient, volcFlagWithEvent, volcEventFinishSession, s.sid, []byte("{}"))); err != nil {
		return err
	}
	<-s.done
	s.mu.Lock()
	err := s.finalErr
	s.mu.Unlock()
	return err
}

// Close aborts the session (barge-in). Safe after Finish and safe to call more
// than once.
func (s *bidirSession) Close() error {
	s.closeOnce.Do(func() {
		s.mu.Lock()
		finished := s.finished
		s.mu.Unlock()
		if !finished {
			s.abort(errors.New("realtimify: tts session closed"))
			return
		}
		<-s.done
	})
	return nil
}
