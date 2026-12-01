package realtimify

import (
	"fmt"
	"os"
)

// tracef prints pipeline/vendor internals when REALTIMIFY_TRACE is set. It is a
// debugging aid for live sessions where the browser hides what the server did.
func tracef(format string, args ...any) {
	if os.Getenv("REALTIMIFY_TRACE") == "" {
		return
	}
	fmt.Fprintf(os.Stderr, "[trace] "+format+"\n", args...)
}

// traceOn reports whether tracing is enabled.
func traceOn() bool { return os.Getenv("REALTIMIFY_TRACE") != "" }
