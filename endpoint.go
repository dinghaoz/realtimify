package realtimify

import (
	"encoding/binary"
	"math"
	"sync/atomic"
)

// EndpointKind classifies one decision the endpointer makes about the
// microphone stream.
type EndpointKind int

const (
	// EndpointAudio is a frame that belongs to the open utterance and should be
	// forwarded to the recognizer.
	EndpointAudio EndpointKind = iota
	// EndpointStart opens a user utterance. If the assistant is still talking,
	// this is a barge-in and its reply must be interrupted.
	EndpointStart
	// EndpointEnd closes the utterance: finalize recognition and answer.
	EndpointEnd
)

// EndpointEvent is one endpointer decision plus the audio it applies to.
type EndpointEvent struct {
	Kind EndpointKind
	// PCM is one frame of 16 kHz mono signed 16-bit little-endian PCM. It is
	// set for EndpointAudio only.
	PCM []byte
}

// EndpointOptions tunes the energy-based voice activity detector. The zero
// value is not useful on its own: NewEndpointer fills every zero field from
// DefaultEndpointOptions, then applies the non-zero ones.
type EndpointOptions struct {
	// FrameSamples is the analysis window in samples. 320 = 20 ms at 16 kHz.
	FrameSamples int
	// OnsetFrames is how many consecutive speech frames open a turn while the
	// assistant is silent (3 x 20 ms = 60 ms).
	OnsetFrames int
	// BargeFrames is how many consecutive speech frames over the learned echo
	// open a turn while the assistant is speaking (12 x 20 ms = 240 ms).
	BargeFrames int
	// CandidateDipFrames is how long a pause inside a candidate barge-in may
	// last before the count restarts (8 x 20 ms = 160 ms). Speech dips below
	// the gate between syllables; requiring consecutive frames would only be
	// satisfied at the first stretch of connected speech, which is usually
	// later than the pre-roll can reach back.
	CandidateDipFrames int
	// LoudFrames is the shortcut for unmistakably loud speech (4 x 20 ms).
	LoudFrames int
	// HangoverFrames is how much silence closes a turn (80 x 20 ms = 1.6 s).
	HangoverFrames int
	// MaxUtteranceFrames force-closes a turn the endpointer opened (30 s by
	// default). A turn the client opened with activityStart is never
	// force-closed: a push-to-talk caller may hold the button.
	MaxUtteranceFrames int
	// QuietRMS is the absolute threshold below which a speaker has paused.
	QuietRMS float64
	// MinStartRMS floors the adaptive onset gate.
	MinStartRMS float64
	// NoiseFloorRMS floors the noise estimate used by the onset gate.
	NoiseFloorRMS float64
	// LoudRMS counts as an unmistakable barge-in candidate.
	LoudRMS float64
	// BargeFloorRMS floors the barge-in gate when there is no echo.
	BargeFloorRMS float64
	// PreRollFrames is the lead-in kept for the recognizer (45 x 20 ms = 900 ms).
	// It must cover the worst-case decision latency — BargeFrames plus
	// CandidateDipFrames is 400 ms — with margin, or the turn opens after the
	// first syllables have already rolled out of the ring. Every audible frame
	// is kept, not only those that passed the onset or barge-in gate: the frame
	// that opens a turn is rarely the frame the caller started speaking on.
	PreRollFrames int
	// MuteFrames suppresses re-opening right after a turn closed (15 x 20 ms);
	// it keeps room noise from cancelling the reply that is about to start.
	MuteFrames int
	// EchoCalibrationFrames is the opening of a reply treated as echo-only, so
	// nobody is interrupted that early (15 x 20 ms).
	EchoCalibrationFrames int
}

// DefaultEndpointOptions returns the thresholds the browser page and the
// server share: 20 ms frames, 60 ms onset, 240 ms barge-in, 1.6 s hangover.
func DefaultEndpointOptions() EndpointOptions {
	return EndpointOptions{
		FrameSamples:          320,
		OnsetFrames:           3,
		BargeFrames:           12,
		CandidateDipFrames:    8,
		LoudFrames:            4,
		HangoverFrames:        80,
		MaxUtteranceFrames:    1500,
		QuietRMS:              0.008,
		MinStartRMS:           0.014,
		NoiseFloorRMS:         0.003,
		LoudRMS:               0.18,
		BargeFloorRMS:         0.03,
		PreRollFrames:         45,
		MuteFrames:            15,
		EchoCalibrationFrames: 15,
	}
}

func (o EndpointOptions) withDefaults() EndpointOptions {
	d := DefaultEndpointOptions()
	if o.FrameSamples <= 0 {
		o.FrameSamples = d.FrameSamples
	}
	if o.OnsetFrames <= 0 {
		o.OnsetFrames = d.OnsetFrames
	}
	if o.BargeFrames <= 0 {
		o.BargeFrames = d.BargeFrames
	}
	if o.CandidateDipFrames <= 0 {
		o.CandidateDipFrames = d.CandidateDipFrames
	}
	if o.LoudFrames <= 0 {
		o.LoudFrames = d.LoudFrames
	}
	if o.HangoverFrames <= 0 {
		o.HangoverFrames = d.HangoverFrames
	}
	if o.MaxUtteranceFrames <= 0 {
		o.MaxUtteranceFrames = d.MaxUtteranceFrames
	}
	if o.QuietRMS <= 0 {
		o.QuietRMS = d.QuietRMS
	}
	if o.MinStartRMS <= 0 {
		o.MinStartRMS = d.MinStartRMS
	}
	if o.NoiseFloorRMS <= 0 {
		o.NoiseFloorRMS = d.NoiseFloorRMS
	}
	if o.LoudRMS <= 0 {
		o.LoudRMS = d.LoudRMS
	}
	if o.BargeFloorRMS <= 0 {
		o.BargeFloorRMS = d.BargeFloorRMS
	}
	if o.PreRollFrames <= 0 {
		o.PreRollFrames = d.PreRollFrames
	}
	if o.MuteFrames <= 0 {
		o.MuteFrames = d.MuteFrames
	}
	if o.EchoCalibrationFrames <= 0 {
		o.EchoCalibrationFrames = d.EchoCalibrationFrames
	}
	return o
}

// initialNoiseFloor is the room-noise estimate a call starts from. It is
// learned downward from there; starting at silence would make the first frames
// of a quiet room look like speech.
const initialNoiseFloor = 0.004

// Endpointer is the server-side VAD: it turns 16 kHz microphone audio into
// utterance boundaries so a client does not have to send activityStart /
// activityEnd, or decide when its own speech has ended.
//
// The thresholds mirror the browser page (web/index.html): energy per 20 ms
// frame against an adaptive noise floor, a short onset while the assistant is
// silent, a longer and echo-aware bar while it is speaking or generating a
// reply, a 1.6 s hangover, and a pre-roll so an interrupting sentence is not
// truncated to its tail.
//
// Push runs on the socket reader goroutine and must not block. The client may
// also drive the boundaries itself (activityStart / activityEnd); call
// ClientTurnStarted and ClientTurnEnded then, and the endpointer only forwards
// audio without closing the turn on its own.
type Endpointer struct {
	opts EndpointOptions
	buf  []byte // samples not yet a full analysis frame

	turnOpen   bool
	clientTurn bool
	// speaking is the previous frame's assistant-audible state, used to detect
	// the start of a reply and recalibrate the echo reference.
	speaking bool
	// pending is set while the assistant is generating a reply that has not
	// produced audio yet (the caller's "think time"). It raises the bar for
	// opening a turn the same way speaking does, but there is no echo to learn
	// from and nothing playing to shout over.
	pending bool
	// calibrate counts the opening frames of a reply that are assumed to be
	// echo only.
	calibrate int

	noiseFloor float64
	echoRMS    float64

	voiced int
	dip    int
	loud   int
	silent int
	mute   int
	frames int
	pre    [][]byte

	// opened numbers the utterances this endpointer opened. It lets a signal
	// that arrives later be matched to the utterance it belongs to: a stale
	// "speech ended" must never close the next turn. It is atomic because the
	// signal is consumed on the reader goroutine while a recognizer produces it
	// on its own.
	opened atomic.Uint64
}

// NewEndpointer builds an endpointer. Zero-valued option fields take their
// defaults.
func NewEndpointer(opts EndpointOptions) *Endpointer {
	return &Endpointer{
		opts:       opts.withDefaults(),
		noiseFloor: initialNoiseFloor,
	}
}

// Push consumes microphone PCM (any number of bytes) and returns the decisions
// it implies, in order. speaking reports whether the assistant's reply is
// currently audible to the caller; it raises the bar for barge-in and is used
// to learn how much of the reply leaks back into the microphone.
func (e *Endpointer) Push(pcm16k []byte, speaking bool) []EndpointEvent {
	frameBytes := e.opts.FrameSamples * 2
	if len(pcm16k) == 0 || frameBytes == 0 {
		return nil
	}
	e.buf = append(e.buf, pcm16k...)

	var events []EndpointEvent
	for len(e.buf) >= frameBytes {
		frame := make([]byte, frameBytes)
		copy(frame, e.buf[:frameBytes])
		e.buf = e.buf[frameBytes:]
		events = append(events, e.frame(frame, speaking)...)
	}
	return events
}

// SetReplyPending tells the endpointer that the assistant is generating a reply
// that has not produced audio yet — the gap between the caller's pause and the
// first sound, which lasts as long as the LLM's time to first token.
//
// During that gap a short sound (a cough, a chair) must not cancel an answer
// the caller has never heard, so opening a turn takes the same sustained speech
// a barge-in does instead of the ordinary onset.
func (e *Endpointer) SetReplyPending(pending bool) {
	if pending == e.pending {
		return
	}
	e.pending = pending
	// Frames counted under one rule must not carry into the other: five voiced
	// frames during think time are not three consecutive onset frames.
	e.voiced, e.dip, e.loud = 0, 0, 0
	e.pre = nil
}

// UtteranceSeq returns the number of the utterance currently being detected
// (0 before the first one). A signal about an utterance carries the sequence it
// was observed in, so the reader can tell it apart from one for a turn the
// caller has already moved past.
func (e *Endpointer) UtteranceSeq() uint64 {
	return e.opened.Load()
}

// ClientOwnedTurn reports whether the open utterance is bracketed by the client
// (activityStart/activityEnd) rather than opened by the server's VAD. Like the
// rest of the boundary state, it is read on the socket reader goroutine.
func (e *Endpointer) ClientOwnedTurn() bool {
	return e.turnOpen && e.clientTurn
}

// SpeechEnded closes the open turn because the recognizer decided the caller
// has finished speaking, without waiting for the silence hangover. It reports
// whether it closed anything.
//
// A turn the client opened with activityStart is left alone: the caller owns
// that boundary and may be holding a push-to-talk button.
func (e *Endpointer) SpeechEnded() bool {
	if !e.turnOpen || e.clientTurn {
		return false
	}
	e.close()
	return true
}

// ClientTurnStarted records that the client sent activityStart: it owns this
// utterance's boundaries, so the endpointer forwards audio but does not close
// the turn on silence.
func (e *Endpointer) ClientTurnStarted() {
	if e.turnOpen {
		e.clientTurn = true
		return
	}
	e.opened.Add(1)
	e.turnOpen = true
	e.clientTurn = true
	e.frames, e.silent, e.voiced, e.dip, e.loud = 0, 0, 0, 0, 0
	e.mute = 0
	e.pre = nil
}

// ClientTurnEnded records that the client sent activityEnd (or audioStreamEnd).
// It releases a client-owned turn and starts the post-turn mute window.
//
// It reports whether a turn was still open: a client can send its end after the
// server's own VAD already committed the utterance, and committing an empty
// turn then would send a second turnComplete into the reply that is playing.
func (e *Endpointer) ClientTurnEnded() bool {
	if !e.turnOpen {
		return false
	}
	e.close()
	return true
}

// frame feeds one analysis window through the state machine.
func (e *Endpointer) frame(frame []byte, speaking bool) []EndpointEvent {
	rms := frameRMS(frame)

	// A new reply starts: the opening frames calibrate the leak. The mute window
	// was only covering the gap until this audio; it must not survive into the
	// next utterance, or the caller's first 300 ms after the reply are dropped.
	if speaking && !e.speaking {
		e.calibrate = e.opts.EchoCalibrationFrames
		e.mute = 0
	}
	e.speaking = speaking

	// The mute window ignores frames outright. It must come before the noise
	// floor is learned: a caller who resumes talking right after a turn closed
	// would otherwise raise the floor with their own voice and jam the onset
	// gate shut for as long as they keep talking.
	if !e.turnOpen && !speaking && e.mute > 0 {
		e.mute--
		e.pre = nil
		return nil
	}

	if !e.turnOpen && !speaking && !e.pending {
		// The room noise is learned only while nobody is talking; otherwise a
		// caller's voice would raise the floor and make the next pause unreachable.
		e.noiseFloor = e.noiseFloor*0.97 + rms*0.03
		e.echoRMS *= 0.9
	}

	if !e.turnOpen && !speaking && e.pending {
		// A reply is being generated but nothing is audible yet: any sound is
		// the room, not echo, and there is nothing playing to shout over. Only
		// sustained speech opens a turn, so transients cannot cancel an answer
		// the caller has not heard.
		if rms > e.opts.BargeFloorRMS {
			e.voiced++
			e.dip = 0
		} else if e.voiced > 0 && e.dip < e.opts.CandidateDipFrames {
			e.dip++
		} else {
			if e.voiced > 0 || e.dip > 0 {
				e.pre = nil
			}
			e.voiced, e.dip, e.loud = 0, 0, 0
		}
		e.keepLeadIn(rms, frame)
		if e.voiced >= e.opts.BargeFrames {
			return e.open()
		}
		return nil
	}

	if !e.turnOpen && speaking {
		if e.calibrate > 0 {
			// The first frames of a reply may be the caller starting to
			// interrupt, but nobody interrupts that early; assume it is echo.
			e.calibrate--
			e.echoRMS = math.Max(e.echoRMS*0.8, rms*0.8)
			e.voiced, e.dip, e.loud = 0, 0, 0
			e.pre = nil
			return nil
		}
		// Interrupting needs speech that stands out from the speaker's own
		// sound: a bit louder for 240 ms, or unmistakably loud. The echo
		// reference tracks peaks and never learns from a candidate frame, so
		// it cannot chase the caller's voice up.
		gate := math.Max(e.opts.BargeFloorRMS, e.echoRMS*1.15)
		over := rms > gate
		if over {
			e.voiced++
			e.dip = 0
			if rms > e.opts.LoudRMS {
				e.loud++
			} else {
				e.loud = 0
			}
		} else {
			if e.voiced > 0 && e.dip < e.opts.CandidateDipFrames {
				// A dip of one or two syllables' pause is part of the same
				// candidate; only a longer gap restarts the count.
				e.dip++
			} else {
				if e.voiced > 0 || e.dip > 0 {
					// The candidate is over; its lead-in is over too. Clearing
					// on every quiet frame instead threw away the caller's
					// first syllable: a sentence's own gaps fall under QuietRMS.
					e.pre = nil
				}
				e.voiced, e.dip = 0, 0
			}
			e.loud = 0
			e.echoRMS = math.Max(e.echoRMS*0.9, rms)
		}
		e.keepLeadIn(rms, frame)
		if e.voiced >= e.opts.BargeFrames || e.loud >= e.opts.LoudFrames {
			return e.open()
		}
		return nil
	}

	if !e.turnOpen {
		gate := math.Max(e.opts.MinStartRMS, math.Max(e.noiseFloor, e.opts.NoiseFloorRMS)*4)
		if rms > gate {
			e.voiced++
		} else {
			e.voiced, e.dip = 0, 0
		}
		e.keepLeadIn(rms, frame)
		if e.voiced < e.opts.OnsetFrames {
			return nil
		}
		return e.open()
	}

	// Inside a turn every frame is recognized; a short dip does not end the
	// utterance, only the hangover does.
	events := []EndpointEvent{{Kind: EndpointAudio, PCM: frame}}
	e.frames++
	if e.clientTurn {
		return events
	}
	quiet := rms < math.Max(e.opts.QuietRMS, e.noiseFloor*2.5)
	if quiet {
		e.silent++
	} else {
		e.silent = 0
	}
	if e.silent >= e.opts.HangoverFrames || e.frames >= e.opts.MaxUtteranceFrames {
		e.close()
		events = append(events, EndpointEvent{Kind: EndpointEnd})
	}
	return events
}

// open starts an endpointer-owned turn and replays the lead-in that opened it.
func (e *Endpointer) open() []EndpointEvent {
	e.opened.Add(1)
	e.turnOpen = true
	e.clientTurn = false
	e.frames, e.silent, e.voiced, e.dip, e.loud = 0, 0, 0, 0, 0
	events := []EndpointEvent{{Kind: EndpointStart}}
	for _, frame := range e.pre {
		events = append(events, EndpointEvent{Kind: EndpointAudio, PCM: frame})
	}
	e.pre = nil
	return events
}

// close ends a turn and arms the mute window.
func (e *Endpointer) close() {
	e.turnOpen = false
	e.clientTurn = false
	e.mute = e.opts.MuteFrames
	e.frames, e.silent, e.voiced, e.dip, e.loud = 0, 0, 0, 0, 0
	e.calibrate = 0
	e.pre = nil
}

// keepLeadIn buffers a frame the caller could be speaking in. The bar is the
// room floor, not the decision gate: the first syllables of a barge-in arrive
// quieter than the gate — the browser's echo canceller partly removes them,
// and they compete with the speaker's own sound — so buffering only frames
// that already passed the gate replays the sentence from its second syllable
// on. That is the "巴菲特家" in "巴菲特家族是干什么的" going missing.
//
// It ends with the candidate, not with the first quiet frame: a sentence's own
// inter-syllable gaps fall under QuietRMS, and clearing there left only the
// last 100-200 ms of the utterance for the recognizer.
//
// The price is that up to PreRollFrames of the reply's own echo can be
// replayed with a barge-in. A transcript that starts one syllable early beats
// one that starts a word late.
func (e *Endpointer) keepLeadIn(rms float64, frame []byte) {
	if e.voiced == 0 && e.dip == 0 && rms <= math.Max(e.opts.QuietRMS, e.noiseFloor) {
		// No candidate and nothing audible: replaying silence buys nothing.
		e.pre = nil
		return
	}
	e.addPre(frame)
}

func (e *Endpointer) addPre(frame []byte) {
	if len(e.pre) >= e.opts.PreRollFrames {
		e.pre = e.pre[len(e.pre)-e.opts.PreRollFrames+1:]
	}
	e.pre = append(e.pre, frame)
}

// frameRMS returns the root-mean-square amplitude of one frame, normalized to
// the range of a float sample (-1..1).
func frameRMS(frame []byte) float64 {
	n := len(frame) / 2
	if n == 0 {
		return 0
	}
	var sum float64
	for i := 0; i < n; i++ {
		v := float64(int16(binary.LittleEndian.Uint16(frame[i*2:]))) / 32768
		sum += v * v
	}
	return math.Sqrt(sum / float64(n))
}
