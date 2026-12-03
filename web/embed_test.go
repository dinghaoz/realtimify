package web

import (
	"net/http"
	"net/http/httptest"
	"regexp"
	"strconv"
	"testing"

	"github.com/dinghaoz/realtimify"
	"github.com/stretchr/testify/require"
)

// TestHandlerServesTheVoicePage: the shipped binary has to serve the page it
// embeds; a missing or renamed asset would only show up as a 404 in the browser.
func TestHandlerServesTheVoicePage(t *testing.T) {
	rec := httptest.NewRecorder()
	Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))

	require.Equal(t, http.StatusOK, rec.Code)
	body := rec.Body.String()
	require.Contains(t, body, "<html", "the embedded index.html is served at /")
	require.Contains(t, body, "new WebSocket(", "the page must carry the voice client")
}

// TestPageVADMatchesTheServerEndpointer: the page and the server endpointer run
// the same voice activity rules, written twice — the page in JavaScript, the
// server in Go. When they drift, a turn opens at a different moment on each
// side, and only the browser path breaks. That is exactly how "巴菲特家族是
// 干什么的？" lost its first syllables while every Go test stayed green.
func TestPageVADMatchesTheServerEndpointer(t *testing.T) {
	rec := httptest.NewRecorder()
	Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	require.Equal(t, http.StatusOK, rec.Code)
	body := rec.Body.String()

	opts := realtimify.DefaultEndpointOptions()
	cases := []struct {
		name string
		want string
	}{
		{"FRAME_SAMPLES", strconv.Itoa(opts.FrameSamples)},
		{"ONSET_FRAMES", strconv.Itoa(opts.OnsetFrames)},
		{"BARGE_FRAMES", strconv.Itoa(opts.BargeFrames)},
		{"CANDIDATE_DIP_FRAMES", strconv.Itoa(opts.CandidateDipFrames)},
		{"HANGOVER_FRAMES", strconv.Itoa(opts.HangoverFrames)},
		{"PRE_FRAMES", strconv.Itoa(opts.PreRollFrames)},
		{"QUIET_RMS", strconv.FormatFloat(opts.QuietRMS, 'f', -1, 64)},
		{"BARGE_FLOOR_RMS", strconv.FormatFloat(opts.BargeFloorRMS, 'f', -1, 64)},
	}
	for _, c := range cases {
		m := regexp.MustCompile(`const ` + c.name + ` = ([0-9.]+)`).FindStringSubmatch(body)
		require.NotNil(t, m, c.name+" must be declared in the page")
		require.Equal(t, c.want, m[1], c.name+" must match DefaultEndpointOptions")
	}
}
