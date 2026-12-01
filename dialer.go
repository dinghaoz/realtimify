package realtimify

import (
	"time"

	"github.com/gorilla/websocket"
)

// vendorDialTimeout bounds one vendor handshake. gorilla's default is 45 s, and
// the speech vendors are dialed inline with the caller's audio: one endpoint
// that stops answering would freeze the session's frame loop for that long.
// A variable so tests can shorten it.
var vendorDialTimeout = 10 * time.Second

// newVendorDialer keeps gorilla's defaults (proxy from the environment, TCP
// keepalive) but fails a stalled handshake quickly.
func newVendorDialer() *websocket.Dialer {
	d := *websocket.DefaultDialer
	d.HandshakeTimeout = vendorDialTimeout
	return &d
}
