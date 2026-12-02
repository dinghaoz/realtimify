package main

import (
	"os"
	"path/filepath"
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

// TestLoadScriptFromFlags: without a file every flag lands in the one-turn
// script the page hears.
func TestLoadScriptFromFlags(t *testing.T) {
	script, err := loadScript("", "user line", "reply line", 900, 40, 100, true)
	require.NoError(t, err)
	require.True(t, script.Loop)
	require.Equal(t, 40, script.ChunkMS)
	require.Equal(t, 100, script.TTFBMS)
	require.Len(t, script.Turns, 1)
	require.Equal(t, "user line", script.Turns[0].UserTranscript)
	require.Equal(t, "reply line", script.Turns[0].AssistantText)
	require.Equal(t, 900, script.Turns[0].AudioMS)
}

// TestLoadScriptFromFileKeepsItsTiming: a file owns its turns; only the timing
// knobs it leaves at zero fall back to the flags.
func TestLoadScriptFromFileKeepsItsTiming(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "script.json")
	require.NoError(t, os.WriteFile(path, []byte(`{
		"Turns": [{"UserTranscript": "u", "AssistantText": "a", "AudioMS": 400}],
		"ChunkMS": 10
	}`), 0o600))

	script, err := loadScript(path, "ignored", "ignored", 1200, 20, 250, false)
	require.NoError(t, err)
	require.Len(t, script.Turns, 1)
	require.Equal(t, "u", script.Turns[0].UserTranscript)
	require.Equal(t, 10, script.ChunkMS, "an explicit file value wins")
	require.Equal(t, 250, script.TTFBMS, "a zero file value falls back to the flag")
	require.False(t, script.Loop)
}

// TestLoadScriptLoopFlagAppliesToTheFile: "-loop -script x.json" used to be a
// no-op, because only the JSON Loop field was read.
func TestLoadScriptLoopFlagAppliesToTheFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "script.json")
	require.NoError(t, os.WriteFile(path, []byte(`{
		"Turns": [{"UserTranscript": "u", "AssistantText": "a"}]
	}`), 0o600))

	script, err := loadScript(path, "", "", 0, 20, 250, true)
	require.NoError(t, err)
	require.True(t, script.Loop, "the demo loop flag must reach the loaded script")
}

// TestLoadScriptRejectsAMissingFile: a typo in -script must fail startup, not
// fall back to the flag script and look healthy.
func TestLoadScriptRejectsAMissingFile(t *testing.T) {
	_, err := loadScript(filepath.Join(t.TempDir(), "absent.json"), "", "", 0, 20, 250, false)
	require.Error(t, err)
}
