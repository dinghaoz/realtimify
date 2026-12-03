package realtimify

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"
)

// captureSpeak runs one synthesis against a fake endpoint and returns the
// request's req_params.
func captureSpeak(t *testing.T, tts *BytePlusTTS, opts TTSOptions) map[string]any {
	t.Helper()
	var params map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			ReqParams map[string]any `json:"req_params"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		params = body.ReqParams
		_, _ = fmt.Fprint(w, `{"code":0,"data":"AAAA"}`, `{"code":20000000}`)
	}))
	t.Cleanup(srv.Close)
	tts.URL = srv.URL
	tts.APIKey = "k"

	var pcm []byte
	require.NoError(t, tts.Speak(context.Background(), "hello", opts, func(b []byte) error {
		pcm = append(pcm, b...)
		return nil
	}))
	require.NotEmpty(t, pcm)
	return params
}

func TestBytePlusTTSAppliesTheSpeechRate(t *testing.T) {
	params := captureSpeak(t, &BytePlusTTS{SpeechRate: 60}, TTSOptions{})
	audio := params["audio_params"].(map[string]any)
	require.Equal(t, float64(60), audio["speech_rate"])

	// A per-call option wins over the client default.
	params = captureSpeak(t, &BytePlusTTS{SpeechRate: 60}, TTSOptions{SpeechRate: -20})
	audio = params["audio_params"].(map[string]any)
	require.Equal(t, float64(-20), audio["speech_rate"])
}

// TestBytePlusTTSOmitsTheDefaultSpeechRate pins the absent field: the vendor's
// natural pace is the missing parameter, not an explicit 0.
func TestBytePlusTTSOmitsTheDefaultSpeechRate(t *testing.T) {
	params := captureSpeak(t, &BytePlusTTS{}, TTSOptions{})
	audio := params["audio_params"].(map[string]any)
	require.NotContains(t, audio, "speech_rate")
	require.Equal(t, "pcm", audio["format"])
}
