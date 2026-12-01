package main

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// TestPickDefaultProvider: with several bundles configured the default has to
// be the same on every process start; ranging over the map used to pick
// whichever id came first.
func TestPickDefaultProvider(t *testing.T) {
	providers := map[string]providerDef{
		"gemini": {id: "gemini"},
		"doubao": {id: "doubao"},
	}
	for i := 0; i < 50; i++ {
		require.Equal(t, "gemini", pickDefaultProvider(providers, ""))
	}
	require.Equal(t, "doubao", pickDefaultProvider(providers, "doubao"),
		"a requested bundle wins when it is configured")
	require.Equal(t, "gemini", pickDefaultProvider(providers, "unknown"),
		"an unconfigured request falls back to the fixed order")
	require.Equal(t, "doubao", pickDefaultProvider(map[string]providerDef{"doubao": {}}, ""))
	require.Equal(t, "", pickDefaultProvider(nil, ""))
}
