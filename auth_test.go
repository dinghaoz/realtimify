package realtimify

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestAuthorizedAcceptsQueryKeyAndBearer: the browser passes ?key= (it cannot
// set headers on a WebSocket), scripts pass a Bearer token; both are the same
// secret.
func TestAuthorizedAcceptsQueryKeyAndBearer(t *testing.T) {
	s := &Server{APIKey: "secret"}

	q := httptest.NewRequest(http.MethodGet, "/providers?key=secret", nil)
	require.True(t, s.Authorized(q))

	q = httptest.NewRequest(http.MethodGet, "/providers?key=wrong", nil)
	require.False(t, s.Authorized(q))

	b := httptest.NewRequest(http.MethodGet, "/providers", nil)
	b.Header.Set("Authorization", "Bearer secret")
	require.True(t, s.Authorized(b))

	b = httptest.NewRequest(http.MethodGet, "/providers", nil)
	b.Header.Set("Authorization", "Bearer wrong")
	require.False(t, s.Authorized(b))

	plain := httptest.NewRequest(http.MethodGet, "/providers", nil)
	require.False(t, s.Authorized(plain))
}

func TestAuthorizedOpenServerAcceptsAnyone(t *testing.T) {
	s := &Server{}
	require.True(t, s.Authorized(httptest.NewRequest(http.MethodGet, "/", nil)))
}
