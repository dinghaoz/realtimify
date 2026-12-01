// Package web serves the browser test page for the voice server: press to
// talk, the page streams 16 kHz PCM over the Gemini Live WebSocket and plays
// the 24 kHz PCM the server sends back.
package web

import (
	"embed"
	"net/http"
)

//go:embed index.html
var files embed.FS

// Handler serves the page at the root path.
func Handler() http.Handler {
	return http.FileServer(http.FS(files))
}
