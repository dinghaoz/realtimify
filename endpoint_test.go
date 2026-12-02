package realtimify

import (
	"bytes"
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/require"
)

// pcmFrame renders one 20 ms analysis frame (320 samples) at the given
// amplitude, in the signed 16-bit little-endian the Live API uses.
func pcmFrame(amp float64) []byte {
	frame := make([]byte, 640)
	v := uint16(int16(amp * 32767))
	for i := 0; i < len(frame); i += 2 {
		binary.LittleEndian.PutUint16(frame[i:], v)
	}
	return frame
}

func kinds(events []EndpointEvent) []EndpointKind {
	out := make([]EndpointKind, len(events))
	for i, ev := range events {
		out[i] = ev.Kind
	}
	return out
}

func pushFrames(ep *Endpointer, frames int, amp float64, speaking bool) []EndpointEvent {
	var events []EndpointEvent
	for i := 0; i < frames; i++ {
		events = append(events, ep.Push(pcmFrame(amp), speaking)...)
	}
	return events
}

// TestEndpointerOpensOnSpeechAndClosesOnSilence: the server must derive an
// utterance from audio alone — 60 ms of speech opens it, 1.6 s of silence
// closes it, and the pre-roll replays the frames that opened it.
func TestEndpointerOpensOnSpeechAndClosesOnSilence(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})

	require.Empty(t, pushFrames(ep, 20, 0, false), "room noise must not open a turn")
	require.Empty(t, pushFrames(ep, 2, 0.1, false), "two frames are below the onset")
	opened := pushFrames(ep, 1, 0.1, false)
	require.Equal(t, []EndpointKind{EndpointStart, EndpointAudio, EndpointAudio, EndpointAudio}, kinds(opened),
		"the third speech frame opens the turn and replays its lead-in")

	require.Equal(t, []EndpointKind{EndpointAudio}, kinds(pushFrames(ep, 1, 0.1, false)))

	for i := 0; i < 79; i++ {
		require.Equal(t, []EndpointKind{EndpointAudio}, kinds(pushFrames(ep, 1, 0, false)),
			"a short dip must not end the turn")
	}
	closed := pushFrames(ep, 1, 0, false)
	require.Equal(t, []EndpointKind{EndpointAudio, EndpointEnd}, kinds(closed),
		"the 80th silent frame ends the turn")
}

// TestEndpointerBargeInWaitsForSpeechOverTheEcho: while the assistant speaks,
// ordinary speech needs 240 ms, and frames at the learned echo level never
// interrupt it.
func TestEndpointerBargeInWaitsForSpeechOverTheEcho(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})

	// The opening of a reply is calibration, not a barge-in.
	require.Empty(t, pushFrames(ep, 15, 0.02, true))

	// Leak-level audio is echo, not a caller: it must not accumulate.
	require.Empty(t, pushFrames(ep, 40, 0.02, true))

	require.Empty(t, pushFrames(ep, 11, 0.1, true), "11 frames are below the barge-in bar")
	opened := pushFrames(ep, 1, 0.1, true)
	require.Equal(t, EndpointStart, opened[0].Kind)
	require.Len(t, opened, 13, "start plus the 12 frames that qualified")
}

// TestEndpointerUnmistakablyLoudSpeechBargesInFast: four frames at a level no
// speaker echo reaches interrupt even before the 240 ms bar.
func TestEndpointerUnmistakablyLoudSpeechBargesInFast(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})
	require.Empty(t, pushFrames(ep, 15, 0.02, true))

	require.Empty(t, pushFrames(ep, 3, 0.3, true))
	opened := pushFrames(ep, 1, 0.3, true)
	require.Equal(t, EndpointStart, opened[0].Kind)
}

// TestEndpointerWaitsOutThinkTimeNoise: between the caller's pause and the
// reply's first audio nothing is playing, so a short sound is the room — not a
// barge-in. Opening a turn takes sustained speech, and even a loud transient
// does not shortcut it.
func TestEndpointerWaitsOutThinkTimeNoise(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})
	ep.SetReplyPending(true)

	require.Empty(t, pushFrames(ep, 3, 0.1, false), "a 60 ms transient must not cancel a reply nobody heard")
	require.Empty(t, pushFrames(ep, 8, 0.1, false), "the barge-in bar applies, not the onset bar")
	opened := pushFrames(ep, 1, 0.1, false)
	require.Equal(t, EndpointStart, opened[0].Kind, "sustained speech still opens the turn")

	loud := NewEndpointer(EndpointOptions{})
	loud.SetReplyPending(true)
	require.Empty(t, pushFrames(loud, 3, 0.3, false),
		"there is nothing playing to shout over, so the loud shortcut does not apply")
}

// TestEndpointerForwardsEverythingInAClientTurn: a client that sends
// activityStart owns the turn; the endpointer must relay every frame instead of
// gating on energy and must not close the turn on silence.
func TestEndpointerForwardsEverythingInAClientTurn(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})
	ep.ClientTurnStarted()

	for i := 0; i < 200; i++ {
		require.Equal(t, []EndpointKind{EndpointAudio}, kinds(pushFrames(ep, 1, 0, false)),
			"even silence belongs to a client-owned turn")
	}
	ep.ClientTurnEnded()

	require.Empty(t, pushFrames(ep, 15, 0.1, false), "the mute window suppresses re-opening")
	require.Empty(t, pushFrames(ep, 2, 0.1, false))
	require.Equal(t, EndpointStart, pushFrames(ep, 1, 0.1, false)[0].Kind,
		"speech after the mute window opens a new turn")
}

// TestEndpointerDropsTheMuteWindowOnceTheReplyStarts: the mute window only
// covers the gap between a turn closing and the reply's first audio. A reply
// that starts right away must not leave it armed, or the caller's next 300 ms
// are swallowed after playback.
func TestEndpointerDropsTheMuteWindowOnceTheReplyStarts(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})
	ep.ClientTurnStarted()
	pushFrames(ep, 1, 0.05, false)
	require.True(t, ep.ClientTurnEnded())
	require.False(t, ep.ClientTurnEnded(), "a second end has no turn left to close")

	// The reply begins immediately; its opening frame is echo calibration.
	require.Empty(t, pushFrames(ep, 1, 0.02, true))

	// Playback stops and the caller answers without waiting. The mute window is
	// gone, so the usual 60 ms onset opens the turn.
	require.Empty(t, pushFrames(ep, 2, 0.1, false))
	require.Equal(t, EndpointStart, pushFrames(ep, 1, 0.1, false)[0].Kind,
		"a reply that played must not leave the caller muted")
}

// TestEndpointerCapsAnEndpointerTurn: continuous noise must not hold a turn the
// endpointer opened open forever.
func TestEndpointerCapsAnEndpointerTurn(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{OnsetFrames: 1, MaxUtteranceFrames: 5, HangoverFrames: 1000})

	opened := pushFrames(ep, 1, 0.1, false)
	require.Equal(t, EndpointStart, opened[0].Kind)

	for i := 0; i < 4; i++ {
		require.Equal(t, []EndpointKind{EndpointAudio}, kinds(pushFrames(ep, 1, 0.1, false)))
	}
	capped := pushFrames(ep, 1, 0.1, false)
	require.Equal(t, []EndpointKind{EndpointAudio, EndpointEnd}, kinds(capped))
}

// TestEndpointerReassemblesSplitChunks: a network chunk is not a frame; bytes
// carried over between pushes must reach the recognizer exactly once.
func TestEndpointerReassemblesSplitChunks(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{OnsetFrames: 2})
	audio := bytes.Repeat(pcmFrame(0.1), 6)

	var got []byte
	for off := 0; off < len(audio); off += 333 {
		end := off + 333
		if end > len(audio) {
			end = len(audio)
		}
		for _, ev := range ep.Push(audio[off:end], false) {
			if ev.Kind == EndpointAudio {
				got = append(got, ev.PCM...)
			}
		}
	}
	require.Equal(t, audio, got, "the lead-in replay and the following frames must not duplicate audio")
}

// TestEndpointerClosesAVADTurnWhenRecognitionSaysTheSpeechEnded: the recognizer
// can decide the caller finished long before 1.6 s of silence has passed. The
// turn closes immediately, and the mute window the close arms still keeps the
// next few frames from re-opening it.
func TestEndpointerClosesAVADTurnWhenRecognitionSaysTheSpeechEnded(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})
	pushFrames(ep, 3, 0.1, false)
	require.EqualValues(t, 1, ep.UtteranceSeq())

	require.True(t, ep.SpeechEnded(), "recognition ends the turn it detected")
	require.False(t, ep.SpeechEnded(), "a second signal is a no-op")
	require.EqualValues(t, 1, ep.UtteranceSeq(), "closing does not renumber the utterance")
	require.Empty(t, pushFrames(ep, 15, 0.1, false), "the mute window still suppresses the next opener")

	// The caller speaks again: a fresh utterance, a fresh number.
	require.Equal(t, EndpointStart, pushFrames(ep, 3, 0.1, false)[0].Kind)
	require.EqualValues(t, 2, ep.UtteranceSeq())
}

// TestEndpointerLeavesClientOwnedTurnsToTheClient: activityStart means the
// caller owns the boundary (push-to-talk may hold the button); a recognizer's
// end-of-utterance must not close that turn behind the client's back.
func TestEndpointerLeavesClientOwnedTurnsToTheClient(t *testing.T) {
	ep := NewEndpointer(EndpointOptions{})
	ep.ClientTurnStarted()
	pushFrames(ep, 5, 0.1, false)
	require.EqualValues(t, 1, ep.UtteranceSeq())

	require.False(t, ep.SpeechEnded(), "the client decides when its turn ends")
	require.Equal(t, []EndpointKind{EndpointAudio}, kinds(pushFrames(ep, 1, 0.1, false)),
		"the turn is still open and forwarding")
}
