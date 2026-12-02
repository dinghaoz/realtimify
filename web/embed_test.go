package web

import (
	"net/http"
	"net/http/httptest"
	"testing"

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
