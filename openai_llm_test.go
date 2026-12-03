package realtimify

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// sseRecorder captures what the client sent; the handler runs on its own
// goroutine, so the fields are guarded.
type sseRecorder struct {
	mu      sync.Mutex
	request *http.Request
	body    map[string]any
}

func (r *sseRecorder) set(req *http.Request, body map[string]any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.request, r.body = req, body
}

func (r *sseRecorder) get() (*http.Request, map[string]any) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.request, r.body
}

// sseServer answers one chat-completions request with the given SSE body and
// records what the client sent.
func sseServer(t *testing.T, status int, body string) (*OpenAILLM, *sseRecorder) {
	t.Helper()
	rec := &sseRecorder{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var payload map[string]any
		_ = json.Unmarshal(raw, &payload)
		rec.set(r, payload)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return &OpenAILLM{BaseURL: srv.URL + "/", APIKey: "key", Model: "model", HTTP: srv.Client()}, rec
}

func TestOpenAIStreamsTextUsageAndRequestShape(t *testing.T) {
	llm, rec := sseServer(t, http.StatusOK, `data: {"choices":[{"delta":{"content":"你好"}}]}

data: {"choices":[{"delta":{"content":"，世界。"}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}

data: [DONE]

`)

	var fragments []string
	result, err := llm.Stream(context.Background(), LLMRequest{
		SystemInstruction: "你是助手",
		History: []LLMMessage{
			{Role: "model", Text: "上一句"},
			{Role: "user", Text: "上一问"},
		},
		Prompt:          "现在问",
		Temperature:     0.5,
		MaxOutputTokens: 64,
		Tools: []Tool{{FunctionDeclarations: []FunctionDeclaration{{
			Name: "lookup", Description: "查", Parameters: json.RawMessage(`{"type":"object"}`),
		}}}},
	}, func(text string) error {
		fragments = append(fragments, text)
		return nil
	})
	require.NoError(t, err)

	require.Equal(t, "你好，世界。", result.Text)
	require.Equal(t, []string{"你好", "，世界。"}, fragments)
	require.Equal(t, "stop", result.FinishReason)
	require.Equal(t, UsageMetadata{
		PromptTokenCount:      10,
		CandidatesTokenCount:  4,
		TotalTokenCount:       14,
		PromptTokensDetails:   []TokenCount{{Modality: "TEXT", TokenCount: 10}},
		CandidateTokenDetails: []TokenCount{{Modality: "TEXT", TokenCount: 4}},
	}, result.Usage)

	seen, body := rec.get()
	require.NotNil(t, seen)
	require.Equal(t, "/chat/completions", seen.URL.Path, "a trailing slash in BaseURL must not double up")
	require.Equal(t, "Bearer key", seen.Header.Get("Authorization"))
	require.Equal(t, "text/event-stream", seen.Header.Get("Accept"))

	require.Equal(t, true, body["stream"])
	require.Equal(t, map[string]any{"include_usage": true}, body["stream_options"])
	require.Equal(t, 0.5, body["temperature"])
	require.Equal(t, float64(64), body["max_tokens"])
	require.Equal(t, "model", body["model"])

	messages := body["messages"].([]any)
	roles := make([]string, 0, len(messages))
	for _, m := range messages {
		roles = append(roles, m.(map[string]any)["role"].(string))
	}
	require.Equal(t, []string{"system", "assistant", "user", "user"}, roles)
	require.Equal(t, "上一句", messages[1].(map[string]any)["content"])
	require.Equal(t, "现在问", messages[3].(map[string]any)["content"])

	tools := body["tools"].([]any)
	require.Equal(t, "function", tools[0].(map[string]any)["type"])
	require.Equal(t, "lookup", tools[0].(map[string]any)["function"].(map[string]any)["name"])
}

// TestOpenAIToolCallsAccumulateByIndex: names and arguments stream in
// fragments; two parallel calls interleave by index.
func TestOpenAIToolCallsAccumulateByIndex(t *testing.T) {
	llm, _ := sseServer(t, http.StatusOK, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{\"q\":"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"x\"}"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"time"}}]}}]}

data: [DONE]

`)

	result, err := llm.Stream(context.Background(), LLMRequest{Prompt: "hi"}, nil)
	require.NoError(t, err)
	require.Len(t, result.ToolCalls, 2)

	require.Equal(t, "call_a", result.ToolCalls[0].ID)
	require.Equal(t, "lookup", result.ToolCalls[0].Name)
	require.JSONEq(t, `{"q":"x"}`, string(result.ToolCalls[0].Args))

	// The vendor may omit an id; it still has to be addressable in history.
	require.Equal(t, "call_2", result.ToolCalls[1].ID)
	require.Equal(t, "time", result.ToolCalls[1].Name)
	require.JSONEq(t, `{}`, string(result.ToolCalls[1].Args))
}

// TestOpenAIStopsReadingAtDone: the [DONE] sentinel ends the stream even when
// the gateway keeps the chunked body open. A `continue` here made Stream block
// until the server closed the connection — the whole reply was already read,
// so the turn just sat there.
func TestOpenAIStopsReadingAtDone(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"好\"}}]}\n\ndata: [DONE]\n\n")
		if flusher, ok := w.(http.Flusher); ok {
			flusher.Flush()
		}
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(func() {
		close(release)
		srv.Close()
	})
	llm := &OpenAILLM{BaseURL: srv.URL + "/", APIKey: "key", Model: "model", HTTP: srv.Client()}

	type outcome struct {
		res LLMResult
		err error
	}
	done := make(chan outcome, 1)
	go func() {
		res, err := llm.Stream(context.Background(), LLMRequest{Prompt: "hi"}, nil)
		done <- outcome{res: res, err: err}
	}()

	select {
	case got := <-done:
		require.NoError(t, got.err)
		require.Equal(t, "好", got.res.Text)
	case <-time.After(3 * time.Second):
		t.Fatal("Stream waited for the body to end instead of stopping at [DONE]")
	}
}

// TestOpenAILowercasesGeminiParameterSchema: the Live wire protocol declares
// parameters in Gemini's casing (OBJECT, STRING); chat-completions rejects it.
func TestOpenAILowercasesGeminiParameterSchema(t *testing.T) {
	req := (&OpenAILLM{}).buildRequest(LLMRequest{
		Prompt: "hi",
		Tools: []Tool{{FunctionDeclarations: []FunctionDeclaration{{
			Name:       "web_search",
			Parameters: json.RawMessage(`{"type":"OBJECT","properties":{"query":{"type":"STRING"}},"required":["query"]}`),
		}}}},
	}, "m")

	require.Len(t, req.Tools, 1)
	require.JSONEq(t, `{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}`,
		string(req.Tools[0].Function.Parameters))
}

func TestOpenAIHTTPErrorIncludesTheBody(t *testing.T) {
	llm, _ := sseServer(t, http.StatusUnauthorized, `{"error":{"message":"bad key"}}`)
	_, err := llm.Stream(context.Background(), LLMRequest{Prompt: "hi"}, nil)
	require.ErrorContains(t, err, "401")
	require.ErrorContains(t, err, "bad key")
}

func TestOpenAIStreamErrorChunkFails(t *testing.T) {
	llm, _ := sseServer(t, http.StatusOK, "data: {\"error\":{\"message\":\"boom\"}}\n\n")
	_, err := llm.Stream(context.Background(), LLMRequest{Prompt: "hi"}, nil)
	require.ErrorContains(t, err, "boom")
}

func TestOpenAIRequiresKeyAndModel(t *testing.T) {
	_, err := (&OpenAILLM{APIKey: "k"}).Stream(context.Background(), LLMRequest{}, nil)
	require.ErrorContains(t, err, "model is empty")

	_, err = (&OpenAILLM{Model: "m"}).Stream(context.Background(), LLMRequest{}, nil)
	require.ErrorContains(t, err, "api key is empty")
}

// TestOpenAIBuildRequestMapsToolHistory: the round-trip with the client's
// function results has to keep OpenAI's shape — assistant tool_calls followed
// by one tool message per result.
func TestOpenAIBuildRequestMapsToolHistory(t *testing.T) {
	req := (&OpenAILLM{}).buildRequest(LLMRequest{
		History: []LLMMessage{
			{Role: "assistant", ToolCalls: []FunctionCall{{ID: "c1", Name: "f", Args: json.RawMessage(`{"a":1}`)}}},
			{Role: "user", ToolResults: []FunctionResponse{{ID: "c1", Response: json.RawMessage(`{"ok":true}`)}}},
		},
	}, "m")

	require.Len(t, req.Messages, 2)
	require.Equal(t, "assistant", req.Messages[0].Role)
	require.Equal(t, "c1", req.Messages[0].ToolCalls[0].ID)
	require.Equal(t, `{"a":1}`, req.Messages[0].ToolCalls[0].Function.Arguments)
	require.Equal(t, "tool", req.Messages[1].Role)
	require.Equal(t, "c1", req.Messages[1].ToolCallID)
	require.Equal(t, `{"ok":true}`, req.Messages[1].Content)
}

// TestOpenAIBuildRequestKeepsTheWordsAfterToolResults: when the caller speaks
// while a call is open, the pipeline records the closing results and the words
// in one entry. OpenAI requires the tool messages to follow the assistant call;
// the user's text has to come after them, not replace or precede them.
func TestOpenAIBuildRequestKeepsTheWordsAfterToolResults(t *testing.T) {
	req := (&OpenAILLM{}).buildRequest(LLMRequest{
		History: []LLMMessage{
			{Role: "assistant", ToolCalls: []FunctionCall{{ID: "c1", Name: "f"}}},
			{Role: "user", Text: "算了", ToolResults: []FunctionResponse{
				{ID: "c1", Response: json.RawMessage(`{"error":"tool call was not executed"}`)},
			}},
		},
	}, "m")

	require.Len(t, req.Messages, 3)
	require.Equal(t, "tool", req.Messages[1].Role)
	require.Equal(t, "c1", req.Messages[1].ToolCallID)
	require.Equal(t, "user", req.Messages[2].Role)
	require.Equal(t, "算了", req.Messages[2].Content)
}
