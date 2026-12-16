package realtimify

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/gorilla/websocket"
)

// Defaults for the WebSocket plumbing.
const (
	defaultWriteTimeout = 10 * time.Second
	defaultPongWait     = 5 * time.Minute
	defaultPingInterval = 30 * time.Second
	defaultReadLimit    = 1 << 20 // 1 MiB
)

// Server answers BidiGenerateContent WebSocket connections. Register it on the
// Gemini Live paths:
//
//	/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent
//	/ws/google.ai.generativelanguage.v1beta1.GenerativeService/BidiGenerateContent
//
// A client that produced a working session against Gemini should need no code
// change; only the host, the key and the model path differ.
type Server struct {
	// Engine builds the backend for one session. It receives the client's setup
	// frame and may return an error to reject the session before setupComplete.
	Engine func(ctx context.Context, setup *Setup) (Engine, error)
	// APIKey, when non-empty, must match the ?key= query parameter or the
	// Authorization: Bearer token. Empty accepts any caller (dev mode).
	APIKey string
	// Logger defaults to slog.Default().
	Logger *slog.Logger

	// Endpoint tunes the server-side VAD. Its zero value means
	// DefaultEndpointOptions; clients that send activityStart/activityEnd
	// themselves keep working either way.
	Endpoint EndpointOptions
	// DisableEndpoint turns server-side utterance detection off, so a client
	// must bracket its utterances with activityStart/activityEnd. Leave it off
	// for a Gemini-compatible endpoint: Gemini detects speech on its own too.
	DisableEndpoint bool

	WriteTimeout time.Duration
	PongWait     time.Duration
	PingInterval time.Duration

	// UserTurnFinalizeTimeout bounds how long a recognizer may take to produce
	// an utterance's final line before the server commits with the running
	// transcript. Zero means 2 s.
	UserTurnFinalizeTimeout time.Duration
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if !s.authorized(r) {
		http.Error(w, "invalid API key", http.StatusUnauthorized)
		return
	}
	if s.Engine == nil {
		http.Error(w, "server is not configured with an engine", http.StatusInternalServerError)
		return
	}
	up := websocket.Upgrader{
		ReadBufferSize:  4096,
		WriteBufferSize: 4096,
		// The mock is a development server; Gemini's own endpoint does not gate
		// on browser origin either.
		CheckOrigin: func(*http.Request) bool { return true },
	}
	conn, err := up.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	s.newSession(conn).run()
}

// Authorized reports whether the request carries the session key. Deployments
// that gate more than the socket (the providers list, the page) reuse it.
func (s *Server) Authorized(r *http.Request) bool { return s.authorized(r) }

func (s *Server) authorized(r *http.Request) bool {
	if s.APIKey == "" {
		return true
	}
	if key := r.URL.Query().Get("key"); key != "" {
		return key == s.APIKey
	}
	auth := r.Header.Get("Authorization")
	if tok, ok := strings.CutPrefix(auth, "Bearer "); ok {
		return tok == s.APIKey
	}
	return false
}

func (s *Server) logger() *slog.Logger {
	if s.Logger != nil {
		return s.Logger
	}
	return slog.Default()
}

func (s *Server) writeTimeout() time.Duration {
	if s.WriteTimeout > 0 {
		return s.WriteTimeout
	}
	return defaultWriteTimeout
}

func (s *Server) pongWait() time.Duration {
	if s.PongWait > 0 {
		return s.PongWait
	}
	return defaultPongWait
}

func (s *Server) pingInterval() time.Duration {
	if s.PingInterval > 0 {
		return s.PingInterval
	}
	return defaultPingInterval
}

func (s *Server) finalizeTimeout() time.Duration {
	if s.UserTurnFinalizeTimeout > 0 {
		return s.UserTurnFinalizeTimeout
	}
	return userTurnFinalizeTimeout
}

func (s *Server) newSession(conn *websocket.Conn) *session {
	ctx, cancel := context.WithCancel(context.Background())
	sess := &session{
		srv:    s,
		conn:   conn,
		log:    s.logger(),
		ctx:    ctx,
		cancel: cancel,
	}
	if !s.DisableEndpoint {
		sess.ep = NewEndpointer(s.Endpoint)
	}
	return sess
}

// session is one WebSocket. The reader goroutine owns the socket lifecycle;
// each assistant turn runs on its own goroutine so a barge-in frame can cancel
// it without waiting for the reader.
type session struct {
	srv    *Server
	conn   *websocket.Conn
	log    *slog.Logger
	ctx    context.Context
	cancel context.CancelFunc

	writeMu sync.Mutex

	mu     sync.Mutex
	engine Engine
	setup  *Setup
	turn   *activeTurn
	turnID uint64
	// lastDone is the done channel of the most recently started turn. A turn
	// cancelled by a barge-in is still recording what it already said, and the
	// next turn must let that land first or the history order flips.
	lastDone chan struct{}
	// commitSeq orders finalizations against everything that can supersede
	// them: a newer utterance, a barge-in, a text turn. A commit that was
	// overtaken reports its transcript but does not start a reply.
	commitSeq uint64
	// heldTranscript is a recognized caller turn whose reply lost the race to a
	// newer utterance that opened before its final came back. A turn that opens
	// on room noise is the usual case: the noise commits empty, and the answer
	// the caller asked for must still be spoken instead of silently dropped.
	heldTranscript string
	heldSeq        uint64
	heldAt         time.Time
	// spokenSeq is the commit sequence of the newest caller turn that actually
	// started a reply. A held transcript older than it was overtaken by a real
	// utterance, not by noise, and is dropped.
	spokenSeq uint64
	// finalizing counts commits whose recognizer final has not returned yet. A
	// held answer waits for them: a newer commit that produces text must win.
	finalizing int
	// callerSpeaking is set between the client's activityStart and activityEnd
	// (or the server VAD's open and close). A held answer must not talk over the
	// caller's next sentence.
	callerSpeaking bool
	// toolResponsePending reserves the single turn started by a tool response
	// from the moment the reader accepts it until that turn finishes. A
	// duplicate response frame arriving before the first turn has consumed the
	// pending calls would otherwise cancel the valid reply and then fail for
	// lack of a pending call.
	toolResponsePending bool
	// partials records that the engine streams recognition while the caller is
	// still speaking, so a barge-in can be confirmed by a word instead of by
	// energy alone.
	partials bool
	// bargePending is set when the server's VAD opened a turn over a live reply
	// and recognition has not confirmed speech yet. Until it does, the reply
	// keeps playing and the candidate may still turn out to be room noise.
	bargePending bool

	// ep detects the caller's utterance boundaries. It is nil when the server
	// is configured for client-driven boundaries only.
	ep *Endpointer
	// speechEndedFor records the endpointer utterance a recognizer reported as
	// finished. The reader closes that turn on its next chunk; 0 means nothing
	// is pending. Binding the signal to a sequence keeps a stale one from
	// closing the utterance that replaced it.
	speechEndedFor atomic.Uint64
}

type activeTurn struct {
	id     uint64
	cancel context.CancelFunc
	// text is the caller transcript this turn answers (empty for a turn that
	// only submits tool results or closes the client's state). Kept so a reply
	// interrupted before any audio was heard can be re-spoken.
	text string
	// seq is the commit sequence the turn answers; 0 for a turn not triggered
	// by a caller commit.
	seq uint64
	// audio records that the assistant's reply has actually started playing
	// out. Before that the caller may talk without it being a barge-in.
	audio bool
	// done closes when the turn's goroutine has returned, including the
	// history entry it writes for a reply that was cut short.
	done chan struct{}
	// onEnd releases session state reserved for this turn, before done closes.
	onEnd func()
}

func (s *session) run() {
	defer s.close()

	conn := s.conn
	conn.SetReadLimit(defaultReadLimit)
	_ = conn.SetReadDeadline(time.Now().Add(s.srv.pongWait()))
	conn.SetPongHandler(func(string) error {
		return conn.SetReadDeadline(time.Now().Add(s.srv.pongWait()))
	})

	stopPing := make(chan struct{})
	defer close(stopPing)
	go s.pingLoop(stopPing)

	for {
		msgType, data, err := conn.ReadMessage()
		if err != nil {
			return
		}
		if msgType != websocket.TextMessage {
			s.closeWith(websocket.CloseUnsupportedData, "binary frames are not part of the Live protocol")
			return
		}
		_ = conn.SetReadDeadline(time.Now().Add(s.srv.pongWait()))

		var ev ClientEvent
		if err := json.Unmarshal(data, &ev); err != nil {
			s.closeWith(websocket.CloseUnsupportedData, "invalid JSON frame")
			return
		}
		if !s.dispatch(&ev) {
			return
		}
	}
}

func (s *session) pingLoop(stop <-chan struct{}) {
	t := time.NewTicker(s.srv.pingInterval())
	defer t.Stop()
	for {
		select {
		case <-stop:
			return
		case <-t.C:
			if err := s.conn.WriteControl(websocket.PingMessage, nil,
				time.Now().Add(s.srv.writeTimeout())); err != nil {
				return
			}
		}
	}
}

// dispatch handles one frame and reports whether the session should continue.
func (s *session) dispatch(ev *ClientEvent) bool {
	switch {
	case ev.Setup != nil:
		return s.handleSetup(ev.Setup)
	case ev.RealtimeInput != nil:
		return s.handleRealtimeInput(ev.RealtimeInput)
	case ev.ClientContent != nil:
		return s.handleClientContent(ev.ClientContent)
	case ev.ToolResponse != nil:
		return s.handleToolResponse(ev.ToolResponse)
	case ev.ContextUpdate != nil:
		return s.handleContextUpdate(ev.ContextUpdate)
	default:
		// An empty frame is not part of the protocol; ignoring it keeps the
		// session alive where closing would be harsher than Gemini.
		return true
	}
}

func (s *session) handleSetup(setup *Setup) bool {
	s.mu.Lock()
	already := s.engine != nil
	s.mu.Unlock()
	if already {
		s.closeWith(websocket.ClosePolicyViolation, "duplicate setup")
		return false
	}
	if strings.TrimSpace(setup.Model) == "" {
		s.closeWith(websocket.ClosePolicyViolation, "setup.model is required")
		return false
	}

	engine, err := s.srv.Engine(s.ctx, setup)
	if err != nil {
		s.log.Warn("engine rejected session", "err", err, "model", setup.Model)
		s.closeWith(websocket.CloseInternalServerErr, "engine unavailable")
		return false
	}

	s.mu.Lock()
	s.engine = engine
	s.setup = setup
	if r, ok := engine.(StreamingRecognizer); ok && r.ReportsPartials() {
		s.partials = true
	}
	s.mu.Unlock()

	if err := s.send(ServerEvent{SetupComplete: &struct{}{}}); err != nil {
		return false
	}
	if setup.SessionResumption != nil {
		_ = s.send(ServerEvent{SessionResumptionUpdate: &SessionResumptionUpdate{
			NewHandle: newHandle(),
			Resumable: true,
		}})
	}
	return true
}

func (s *session) handleRealtimeInput(in *RealtimeInput) bool {
	if !s.ready() {
		return false
	}
	engine := s.engineOrNil()
	if engine == nil {
		return true
	}

	if in.ActivityStart != nil {
		s.mu.Lock()
		s.callerSpeaking = true
		s.mu.Unlock()
		s.interrupt()
		if s.ep != nil {
			s.ep.ClientTurnStarted()
		}
	}

	chunks := in.MediaChunks
	if in.Audio != nil {
		chunks = append(chunks, *in.Audio)
	}
	for _, b := range chunks {
		if b.MimeType != "" && !strings.HasPrefix(b.MimeType, "audio/pcm") {
			s.closeWith(websocket.CloseUnsupportedData, "only audio/pcm input is supported")
			return false
		}
		pcm, err := b.PCM()
		if err != nil {
			s.closeWith(websocket.CloseUnsupportedData, "invalid base64 audio")
			return false
		}
		s.pushAudio(engine, pcm)
	}

	if in.Text != "" {
		s.startTurnAt(0, in.Text, func(ctx context.Context, sink Sink) error {
			return engine.Respond(ctx, in.Text, sink)
		})
	}

	if in.ActivityEnd != nil || in.AudioStreamEnd {
		s.mu.Lock()
		s.callerSpeaking = false
		s.mu.Unlock()
		if s.ep != nil && !s.ep.ClientTurnEnded() {
			// The VAD already ended this utterance (the client is streaming
			// without markers and its end arrived late). Committing nothing
			// would emit a turnComplete into the reply that is playing.
			return true
		}
		s.commitUserTurn()
	}
	return true
}

// pushAudio feeds one microphone chunk through the endpointer and forwards the
// frames it keeps. Without an endpointer every chunk goes straight to the
// recognizer, which is what a client with its own VAD relies on.
func (s *session) pushAudio(engine Engine, pcm []byte) {
	if s.ep == nil {
		s.forwardAudio(engine, pcm)
		return
	}
	speaking, pending := s.replyState()
	s.ep.SetReplyPending(pending)
	for _, ev := range s.ep.Push(pcm, speaking) {
		switch ev.Kind {
		case EndpointStart:
			s.mu.Lock()
			s.callerSpeaking = true
			s.mu.Unlock()
			// Speech over the assistant is a barge-in: stop the reply before
			// its audio can catch up with the caller. Energy alone cannot
			// tell a cough from a caller, so when recognition streams
			// partials the turn only arms here; the reply is interrupted
			// once a recognized word proves the caller is talking.
			if !s.armBarge() {
				s.interrupt()
			}
		case EndpointAudio:
			s.forwardAudio(engine, ev.PCM)
		case EndpointEnd:
			s.commitUserTurn() // also clears callerSpeaking
		}
	}
	// The recognizer may have decided this utterance is over before the energy
	// hangover would.
	s.endUtteranceByRecognition()
}

// endUtteranceByRecognition closes the open turn when the recognizer reported
// its end of speech. The signal carries the utterance it belongs to: one that
// arrives after the caller already moved on must not close the turn that
// replaced it. It reports whether it closed a turn.
func (s *session) endUtteranceByRecognition() bool {
	seq := s.speechEndedFor.Swap(0)
	if seq == 0 || s.ep == nil || s.ep.UtteranceSeq() != seq {
		return false
	}
	if !s.ep.SpeechEnded() {
		return false
	}
	s.log.Info("utterance ended by recognition")
	s.commitUserTurn()
	return true
}

func (s *session) forwardAudio(engine Engine, pcm []byte) {
	// The sink carries the utterance it belongs to, so an end-of-utterance
	// signal the engine reports later is matched to this turn, not to whatever
	// is open when it finally arrives.
	var utterance uint64
	if s.ep != nil {
		utterance = s.ep.UtteranceSeq()
	}
	sink := &turnSink{s: s, id: 0, utterance: utterance}
	if err := engine.PushAudio(s.ctx, pcm, sink); err != nil {
		// A vendor hiccup must not end the conversation: the pipeline drops the
		// broken stream and the next frame opens a new one. Worst case the
		// utterance commits empty, which the caller already handles.
		s.log.Warn("push audio", "err", err)
	}
}

// armBarge holds the interruption of a live turn until recognition proves the
// caller is speaking. It reports whether the caller's speech has to be
// confirmed first; engines that do not stream partials never arm and keep the
// immediate barge-in.
func (s *session) armBarge() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.partials || s.turn == nil {
		return false
	}
	s.bargePending = true
	return true
}

// confirmBarge turns an armed barge candidate into a real interruption. It is
// called by the sink on the first recognized word of the utterance: energy
// opened the candidate, recognition decides whether there is a caller behind it.
func (s *session) confirmBarge() {
	s.mu.Lock()
	armed := s.bargePending
	s.bargePending = false
	live := s.turn != nil
	s.mu.Unlock()
	if !armed || !live {
		return
	}
	s.log.Info("barge-in confirmed by recognition")
	s.interrupt()
}

// replyState reports what the endpointer needs to know about the assistant:
// whether its reply is audible to the caller, and whether one is being
// generated but has not produced audio yet.
func (s *session) replyState() (speaking, pending bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.turn == nil {
		return false, false
	}
	return s.turn.audio, !s.turn.audio
}

// markReplyAudio records the first frame of a reply so the endpointer can
// raise its barge-in bar and calibrate the echo.
func (s *session) markReplyAudio(id uint64) {
	s.mu.Lock()
	if s.turn != nil && s.turn.id == id {
		s.turn.audio = true
	}
	s.mu.Unlock()
}

// userTurnFinalizeTimeout bounds how long a recognizer may take to produce its
// final line. Past it the turn is committed with the running transcript the
// caller already heard, so a stalled vendor cannot hold the conversation.
const userTurnFinalizeTimeout = 2 * time.Second

// heldTranscriptTTL bounds how long a recognized turn waits for the utterance
// that overtook it to commit. Past it the caller has long moved on, and a late
// answer confuses more than the silence it replaces.
const heldTranscriptTTL = 10 * time.Second

// commitUserTurn finalizes the current utterance off the reader goroutine. A
// slow recognizer must not hold the microphone stream: the caller has to be
// able to barge in and start the next utterance while the final line is still
// coming.
func (s *session) commitUserTurn() {
	engine := s.engineOrNil()
	if engine == nil {
		return
	}
	s.mu.Lock()
	// A barge candidate the recognizer never confirmed is noise, not a turn.
	candidate := s.bargePending
	s.bargePending = false
	s.commitSeq++
	seq := s.commitSeq
	// The utterance is over on the reader goroutine; a commit runs off it.
	s.callerSpeaking = false
	s.finalizing++
	s.mu.Unlock()
	// Detach the open recognition stream before going async: the next
	// utterance's first audio frame arrives on this same reader goroutine and
	// must open a fresh stream rather than feed the one being finalized.
	finalize := s.prepareUserTurnCommit(engine)
	go s.finishUserTurn(engine, seq, candidate, finalize)
}

func (s *session) prepareUserTurnCommit(engine Engine) func(context.Context, Sink) (string, error) {
	if committer, ok := engine.(UserTurnCommitter); ok {
		return committer.PrepareUserTurnCommit()
	}
	return func(ctx context.Context, sink Sink) (string, error) {
		return engine.CommitUserTurn(ctx, sink)
	}
}

func (s *session) finishUserTurn(engine Engine, seq uint64, candidate bool, finalize func(context.Context, Sink) (string, error)) {
	ctx, cancel := context.WithTimeout(s.ctx, s.srv.finalizeTimeout())
	defer cancel()
	started := time.Now()
	var (
		text string
		err  error
	)
	if finalize != nil {
		text, err = finalize(ctx, &turnSink{s: s, id: 0})
	}
	if err != nil {
		s.log.Warn("commit user turn", "err", err, "ms", time.Since(started).Milliseconds())
	}
	text = strings.TrimSpace(text)
	s.mu.Lock()
	s.finalizing--
	s.mu.Unlock()
	if text == "" {
		if candidate {
			// The VAD opened this over the reply, but recognition heard nothing:
			// room noise. The reply must keep playing, and a turnComplete here
			// would close the client's state for a turn nobody took. If the
			// reply already finished while the candidate was open, a held
			// answer may be waiting with no other turn left to wake it.
			s.log.Info("barge candidate was noise", "ms", time.Since(started).Milliseconds())
			s.answerHeldTurnIfIdle(engine)
			return
		}
		s.log.Info("user turn empty", "ms", time.Since(started).Milliseconds())
		// Nothing was recognized (a cough, a barge-in the recognizer dropped).
		// The client already ended its utterance and is waiting for the turn to
		// finish; closing it here keeps it from sitting in "thinking" forever.
		// It goes through the turn machinery so a caller who has already started
		// the next utterance does not receive a stray turnComplete.
		//
		// Before answering the empty turn, speak the reply this utterance
		// overtook: an empty final is exactly the proof that the newer turn held
		// no caller, so the dropped answer was the one the caller was waiting for.
		if s.answerHeldTurnIfIdle(engine) {
			return
		}
		s.startTurnIfCurrent(seq, "", func(ctx context.Context, sink Sink) error {
			return sink.TurnComplete(ctx)
		})
		return
	}
	s.log.Info("user turn", "text", text, "chars", utf8.RuneCountInString(text),
		"ms", time.Since(started).Milliseconds())
	if !s.startTurnIfCurrent(seq, text, func(ctx context.Context, sink Sink) error {
		return engine.Respond(ctx, text, sink)
	}) {
		// The caller spoke again while this turn was finalizing. Whether the
		// reply is still owed depends on whether that newer utterance turns out
		// to hold speech, so it is held rather than dropped.
		s.holdSupersededTurn(engine, text, seq)
	}
}

// holdSupersededTurn keeps a recognized turn whose reply lost the race to a
// newer utterance. A newer turn that already started a reply, or one that is
// still finalizing, dominates it; the held text is spoken only if the turns
// that overtook it commit empty (the caller's "utterance" was room noise).
func (s *session) holdSupersededTurn(engine Engine, text string, seq uint64) {
	s.mu.Lock()
	// A newer held turn already won the race; an older finalizer arriving
	// late must not overwrite it and reset its TTL.
	drop := s.spokenSeq > seq || (s.heldTranscript != "" && s.heldSeq > seq)
	if !drop {
		s.heldTranscript = text
		s.heldSeq = seq
		s.heldAt = time.Now()
	}
	s.mu.Unlock()
	s.log.Info("user turn superseded", "text", text, "held", !drop)
	if drop {
		return
	}
	s.answerHeldTurnIfIdle(engine)
}

// answerHeldTurnIfIdle speaks a held transcript when nothing else owns the
// conversation: no commit is finalizing, no reply is live, and the caller is
// not mid-sentence. It reports whether it started that reply.
func (s *session) answerHeldTurnIfIdle(engine Engine) bool {
	ctx, cancel := context.WithCancel(s.ctx)
	s.mu.Lock()
	if s.heldTranscript == "" || s.finalizing > 0 || s.turn != nil || s.callerSpeaking {
		s.mu.Unlock()
		cancel()
		return false
	}
	text := s.heldTranscript
	held := time.Since(s.heldAt)
	if held > heldTranscriptTTL {
		s.heldTranscript = ""
		s.heldSeq = 0
		s.mu.Unlock()
		cancel()
		s.log.Info("held turn dropped", "text", text, "ms", held.Milliseconds())
		return false
	}
	// Install the turn under the same lock that proved the session idle. A
	// caller commit, text turn or newer held transcript may land after a
	// separate check; installing unconditionally from the stale snapshot would
	// cancel that turn and answer over it.
	heldSeq := s.heldSeq
	s.heldTranscript = ""
	s.heldSeq = 0
	turn, old, previous := s.installTurnLocked(cancel, 0, text, nil)
	if heldSeq > s.spokenSeq {
		s.spokenSeq = heldSeq
	}
	s.mu.Unlock()
	s.log.Info("answering held turn", "text", text, "ms", held.Milliseconds())
	s.launchTurn(ctx, turn, old, previous, func(ctx context.Context, sink Sink) error {
		return engine.Respond(ctx, text, sink)
	})
	return true
}

func (s *session) handleClientContent(cc *ClientContent) bool {
	if !s.ready() {
		return false
	}
	engine := s.engineOrNil()
	if engine == nil {
		return true
	}
	text := contentText(cc.Turns)
	if text == "" {
		return true
	}
	if cc.TurnComplete {
		s.startTurnAt(0, text, func(ctx context.Context, sink Sink) error {
			return engine.Respond(ctx, text, sink)
		})
	}
	return true
}

func (s *session) handleToolResponse(tr *ToolResponse) bool {
	if !s.ready() {
		return false
	}
	engine := s.engineOrNil()
	if engine == nil || len(tr.FunctionResponses) == 0 {
		return true
	}
	ctx, cancel := context.WithCancel(s.ctx)
	s.mu.Lock()
	// Check and reserve the tool-response turn in one critical section. The
	// pending-call query, duplicate guard and turn install must agree: two
	// frames can arrive before the first turn's goroutine consumes the pending
	// calls, and a duplicate must never cancel that valid reply.
	if s.toolResponsePending || s.turn != nil || s.finalizing > 0 || s.callerSpeaking {
		s.mu.Unlock()
		cancel()
		s.log.Info("tool response while another turn is active", "results", len(tr.FunctionResponses))
		return true
	}
	if pending, ok := engine.(PendingToolCalls); ok && !pending.HasPendingToolCalls() {
		s.mu.Unlock()
		cancel()
		// A duplicate response, or one for a call already closed because the
		// caller spoke. Starting a turn would cancel the reply the caller is
		// listening to and then immediately fail for lack of a pending call.
		s.log.Info("tool response without a pending call", "results", len(tr.FunctionResponses))
		return true
	}
	s.toolResponsePending = true
	turn, old, previous := s.installTurnLocked(cancel, 0, "", func() {
		s.mu.Lock()
		s.toolResponsePending = false
		s.mu.Unlock()
	})
	s.mu.Unlock()
	s.launchTurn(ctx, turn, old, previous, func(ctx context.Context, sink Sink) error {
		return engine.SubmitToolResults(ctx, tr.FunctionResponses, sink)
	})
	return true
}

func (s *session) handleContextUpdate(cu *ContextUpdate) bool {
	if !s.ready() {
		return false
	}
	engine := s.engineOrNil()
	if engine == nil {
		return true
	}
	if cu.Tools != nil {
		if err := engine.UpdateTools(s.ctx, cu.Tools.Tools); err != nil {
			if errors.Is(err, ErrToolUpdateUnsupported) {
				s.log.Warn("tool update unsupported; session keeps its original tools")
			} else {
				s.log.Warn("tool update", "err", err)
				s.closeWith(websocket.CloseInternalServerErr, "tool update failed")
				return false
			}
		}
	}
	if cu.SystemInstruction != nil {
		instruction := contentText([]Content{*cu.SystemInstruction})
		if updater, ok := engine.(SystemInstructionUpdater); ok {
			if err := updater.UpdateSystemInstruction(s.ctx, instruction); err != nil {
				s.log.Warn("system instruction update", "err", err)
				s.closeWith(websocket.CloseInternalServerErr, "context update failed")
				return false
			}
		} else {
			// Silently accepting this would leave the client believing the
			// instruction changed for the rest of the session.
			s.log.Warn("system instruction update unsupported; session keeps its instruction")
		}
	}
	return true
}

// ready reports whether setup has completed. A frame before setup closes the
// session, matching the Live API's requirement that setup come first.
func (s *session) ready() bool {
	s.mu.Lock()
	ok := s.engine != nil
	s.mu.Unlock()
	if !ok {
		s.closeWith(websocket.ClosePolicyViolation, "setup must be the first frame")
	}
	return ok
}

func (s *session) engineOrNil() Engine {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.engine
}

// turnSettleTimeout bounds how long a new turn waits for the turn it replaced
// to finish recording a reply that was cut short.
const turnSettleTimeout = 2 * time.Second

// startTurn runs one assistant turn on its own goroutine. Starting a turn while
// another is still speaking is a barge-in: the old turn is cancelled and the
// client is told to stop playback.
func (s *session) startTurn(run func(context.Context, Sink) error) {
	s.startTurnAt(0, "", run)
}

// startTurnIfCurrent starts a turn only if nothing superseded seq since the
// utterance was committed: a newer utterance, a barge-in or a text turn wins,
// and the overtaken commit reports its transcript without answering.
//
// answerText marks a turn that answers the caller; empty means it only closes
// the client's state or submits tool results. A turn that answers takes
// ownership of the conversation: a held transcript is dropped, because the
// caller's newer words are the ones to answer.
func (s *session) startTurnIfCurrent(seq uint64, answerText string, run func(context.Context, Sink) error) bool {
	return s.startTurnAt(seq, answerText, run)
}

// startTurnAt installs and launches a turn. seq 0 means unconditional.
func (s *session) startTurnAt(seq uint64, answerText string, run func(context.Context, Sink) error) bool {
	ctx, cancel := context.WithCancel(s.ctx)

	s.mu.Lock()
	if seq != 0 && s.commitSeq != seq {
		s.mu.Unlock()
		cancel()
		return false
	}
	turn, old, previous := s.installTurnLocked(cancel, seq, answerText, nil)
	if answerText != "" {
		s.heldTranscript = ""
		s.heldSeq = 0
		if seq != 0 {
			s.spokenSeq = seq
		} else {
			// A typed turn owns the conversation too: a slow voice finalizer
			// from before it must be dropped rather than held and answered
			// after this reply.
			s.spokenSeq = s.commitSeq
		}
	}
	s.mu.Unlock()

	s.launchTurn(ctx, turn, old, previous, run)
	return true
}

// installTurnLocked makes turn the active turn and orders it after any turn
// still finalizing. The caller holds s.mu.
func (s *session) installTurnLocked(cancel context.CancelFunc, seq uint64, answerText string, onEnd func()) (turn *activeTurn, old *activeTurn, previous chan struct{}) {
	old = s.turn
	s.turn = nil
	previous = s.lastDone
	s.turnID++
	turn = &activeTurn{
		id:     s.turnID,
		cancel: cancel,
		text:   answerText,
		seq:    seq,
		done:   make(chan struct{}),
		onEnd:  onEnd,
	}
	s.turn = turn
	s.lastDone = turn.done
	// A turn supersedes any finalization still in flight.
	s.commitSeq++
	return turn, old, previous
}

// launchTurn interrupts the turn it replaces and runs the new turn on its own
// goroutine.
func (s *session) launchTurn(ctx context.Context, turn, old *activeTurn, previous chan struct{}, run func(context.Context, Sink) error) {
	if old != nil {
		old.cancel()
		_ = s.send(ServerEvent{ServerContent: &ServerContent{Interrupted: true}})
	}

	go func() {
		defer close(turn.done)
		defer turn.cancel()
		if turn.onEnd != nil {
			defer turn.onEnd()
		}
		// The turn this one replaces may still be unwinding: an interrupted
		// reply records the words it already spoke after its context dies. If
		// this turn appends the caller's next message before that lands, the
		// history stores two user turns in a row and the model answers the
		// abandoned one first — the caller hears the sentence it interrupted.
		if previous != nil {
			select {
			case <-previous:
			case <-time.After(turnSettleTimeout):
				s.log.Warn("previous turn did not settle", "timeout", turnSettleTimeout)
			}
		}
		if ctx.Err() != nil {
			// A second barge-in landed while waiting: the reply this turn owns
			// was cancelled before it began.
			return
		}
		sink := &turnSink{s: s, id: turn.id}
		started := time.Now()
		err := run(ctx, sink)
		cancelled := ctx.Err() != nil || errors.Is(err, context.Canceled)
		s.log.Info("assistant turn", "ms", time.Since(started).Milliseconds(),
			"audio_bytes", sink.audioBytes, "complete", sink.done,
			"cancelled", cancelled, "err", err)
		if err != nil && !cancelled {
			s.log.Warn("assistant turn failed", "err", err)
			// A turn that dies still ends. Without this the client keeps waiting
			// for audio that will never come.
			if !sink.done {
				_ = sink.TurnComplete(ctx)
			}
		}
		s.clearTurn(turn.id)
		// A held answer may have been waiting for this turn to clear (for
		// example the empty turn that closed the client's state after a noise
		// utterance). Nothing else wakes it up.
		if e := s.engineOrNil(); e != nil {
			s.answerHeldTurnIfIdle(e)
		}
	}()
}

// interrupt cancels the active turn, if any, and tells the client to stop
// playing what it already received.
func (s *session) interrupt() {
	s.mu.Lock()
	turn := s.turn
	s.turn = nil
	// The caller started talking again: a turn still finalizing for the
	// previous utterance must not answer over this one, and a barge candidate
	// still waiting for recognition is moot once the reply is gone.
	s.commitSeq++
	s.bargePending = false
	// A reply the caller never heard must not be lost to a sound that is not
	// speech. Hold its question: if the utterance that interrupted it commits
	// empty, the held answer is spoken; if it holds real words, that turn takes
	// over and the held one is dropped.
	if turn != nil && !turn.audio && turn.text != "" &&
		(s.heldTranscript == "" || s.heldSeq < turn.seq) {
		s.heldTranscript = turn.text
		s.heldSeq = turn.seq
		s.heldAt = time.Now()
	}
	s.mu.Unlock()
	if turn == nil {
		return
	}
	turn.cancel()
	_ = s.send(ServerEvent{ServerContent: &ServerContent{Interrupted: true}})
}

func (s *session) clearTurn(id uint64) {
	s.mu.Lock()
	if s.turn != nil && s.turn.id == id {
		s.turn = nil
	}
	s.mu.Unlock()
}

func (s *session) send(ev ServerEvent) error {
	return s.sendUnless(nil, ev)
}

// sendUnless writes one frame and, when a turn context is supplied, refuses to
// write if that turn was cancelled. The check happens under the write lock: a
// turn that passed its own liveness check and then waited for another writer
// must not slip a frame in behind "interrupted" (a late audio frame would
// restart playback).
func (s *session) sendUnless(ctx context.Context, ev ServerEvent) error {
	data, err := json.Marshal(ev)
	if err != nil {
		return err
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return err
		}
	}
	_ = s.conn.SetWriteDeadline(time.Now().Add(s.srv.writeTimeout()))
	return s.conn.WriteMessage(websocket.TextMessage, data)
}

func (s *session) closeWith(code int, reason string) {
	s.writeMu.Lock()
	_ = s.conn.WriteControl(websocket.CloseMessage,
		websocket.FormatCloseMessage(code, reason), time.Now().Add(time.Second))
	s.writeMu.Unlock()
	_ = s.conn.Close()
}

func (s *session) close() {
	s.interrupt()
	s.cancel()
	s.mu.Lock()
	engine := s.engine
	s.mu.Unlock()
	if engine != nil {
		_ = engine.Close()
	}
	_ = s.conn.Close()
}

// turnSink serializes one turn's output and refuses to write once the turn has
// been cancelled (a late frame after "interrupted" would restart playback).
type turnSink struct {
	s          *session
	id         uint64
	done       bool // turnComplete already sent
	audioBytes int  // reply audio written for this turn
	// utterance is the endpointer utterance this sink was created in. It is 0
	// when the server does not detect boundaries itself.
	utterance uint64
}

func (t *turnSink) UserTranscription(ctx context.Context, text string, final bool) error {
	if !final && text != "" {
		// Recognition heard words: if energy only armed a barge candidate, this
		// is the caller actually talking, and the reply is interrupted now.
		t.s.confirmBarge()
	}
	// The user's transcription is session-level, not playback, so it does not
	// depend on turn identity. final is carried by the client's own utterance
	// boundary; Gemini has no "final" bit on the frame.
	return t.s.sendUnless(ctx, ServerEvent{ServerContent: &ServerContent{
		InputTranscription: &Transcription{Text: text},
	}})
}

// UserUtteranceEnded records that the recognizer finished this utterance on its
// own. The reader closes the turn on its next chunk; carrying the utterance
// means a signal that arrives after the caller moved on is dropped instead of
// cutting the new utterance short.
func (t *turnSink) UserUtteranceEnded(_ context.Context) error {
	if t.utterance == 0 {
		return nil
	}
	// Keep the newest utterance when two signals race: an older one stored after
	// the newer would make the reader drop the later signal, and that turn would
	// fall back to the hangover for no reason.
	for {
		current := t.s.speechEndedFor.Load()
		if t.utterance <= current {
			return nil
		}
		if t.s.speechEndedFor.CompareAndSwap(current, t.utterance) {
			return nil
		}
	}
}

// ClientBracketedTurn reports that the client owns this utterance's boundary,
// so the recognizer must not endpoint on its own. Without an endpointer every
// turn is client-driven; with one, only a turn the client opened with
// activityStart is. It runs on the socket reader goroutine, like the boundary
// state it reads.
func (t *turnSink) ClientBracketedTurn() bool {
	if t.s.ep == nil {
		return true
	}
	return t.s.ep.ClientOwnedTurn()
}

// UserTranscriptionReplace renders a corrected recognition line in place.
func (t *turnSink) UserTranscriptionReplace(ctx context.Context, text string) error {
	return t.s.sendUnless(ctx, ServerEvent{ServerContent: &ServerContent{
		InputTranscription: &Transcription{Text: text, Replace: true},
	}})
}

func (t *turnSink) AssistantTranscription(ctx context.Context, text string) error {
	return t.s.sendUnless(ctx, ServerEvent{ServerContent: &ServerContent{
		OutputTranscription: &Transcription{Text: text},
	}})
}

func (t *turnSink) Audio(ctx context.Context, pcm []byte) error {
	if err := t.s.sendUnless(ctx, ServerEvent{ServerContent: &ServerContent{
		ModelTurn: NewAudioContent(pcm),
	}}); err != nil {
		return err
	}
	t.audioBytes += len(pcm)
	t.s.markReplyAudio(t.id)
	return nil
}

func (t *turnSink) ToolCall(ctx context.Context, calls []FunctionCall) error {
	if err := t.s.sendUnless(ctx, ServerEvent{ToolCall: &ServerToolCall{FunctionCalls: calls}}); err != nil {
		return err
	}
	// The model is not speaking while it waits for function results, so the
	// turn is no longer interruptible.
	if t.id != 0 {
		t.s.clearTurn(t.id)
	}
	return nil
}

func (t *turnSink) Usage(ctx context.Context, usage UsageMetadata) error {
	return t.s.sendUnless(ctx, ServerEvent{UsageMetadata: &usage})
}

func (t *turnSink) TurnComplete(ctx context.Context) error {
	t.done = true
	if err := t.s.sendUnless(ctx, ServerEvent{ServerContent: &ServerContent{TurnComplete: true}}); err != nil {
		return err
	}
	if t.id != 0 {
		t.s.clearTurn(t.id)
	}
	return nil
}

// contentText concatenates the text parts of the last turn.
func contentText(turns []Content) string {
	var b strings.Builder
	for _, turn := range turns {
		for _, p := range turn.Parts {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

func newHandle() string {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return ""
	}
	return base64.RawURLEncoding.EncodeToString(b[:])
}
