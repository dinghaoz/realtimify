package realtimify

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// OpenAILLM speaks the OpenAI chat-completions streaming API. DeepSeek,
// Volcengine Ark and most domestic gateways expose the same shape; only
// BaseURL, APIKey and the model name differ.
//
//	{base}/chat/completions  (base defaults to https://api.deepseek.com)
type OpenAILLM struct {
	BaseURL string // default https://api.deepseek.com
	APIKey  string
	Model   string
	HTTP    *http.Client
}

const openaiDefaultBaseURL = "https://api.deepseek.com"

// Stream implements TextLLM.
func (o *OpenAILLM) Stream(ctx context.Context, req LLMRequest, onText func(string) error) (LLMResult, error) {
	if o.APIKey == "" {
		return LLMResult{}, errors.New("realtimify: openai-compatible api key is empty")
	}
	model := req.Model
	if model == "" {
		model = o.Model
	}
	if model == "" {
		return LLMResult{}, errors.New("realtimify: openai-compatible model is empty")
	}
	body, err := json.Marshal(o.buildRequest(req, model))
	if err != nil {
		return LLMResult{}, err
	}
	endpoint := strings.TrimRight(o.BaseURL, "/")
	if endpoint == "" {
		endpoint = openaiDefaultBaseURL
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return LLMResult{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	httpReq.Header.Set("Authorization", "Bearer "+o.APIKey)

	client := o.HTTP
	if client == nil {
		client = sharedLLMClient
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		return LLMResult{}, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		snippet, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return LLMResult{}, fmt.Errorf("realtimify: %s returned %d: %s", endpoint, resp.StatusCode, strings.TrimSpace(string(snippet)))
	}
	return readOpenAISSE(resp.Body, onText)
}

func (o *OpenAILLM) buildRequest(req LLMRequest, model string) openaiChatRequest {
	out := openaiChatRequest{
		Model:    model,
		Stream:   true,
		Messages: make([]openaiMessage, 0, len(req.History)+2),
		// Without this the final usage totals never arrive on a stream.
		StreamOptions: &openaiStreamOptions{IncludeUsage: true},
	}
	if req.Temperature > 0 {
		t := req.Temperature
		out.Temperature = &t
	}
	if req.MaxOutputTokens > 0 {
		out.MaxTokens = req.MaxOutputTokens
	}
	if req.SystemInstruction != "" {
		out.Messages = append(out.Messages, openaiMessage{Role: "system", Content: req.SystemInstruction})
	}
	for _, m := range req.History {
		switch {
		case len(m.ToolResults) > 0:
			for _, result := range m.ToolResults {
				payload := "{}"
				if len(result.Response) > 0 {
					payload = string(result.Response)
				}
				out.Messages = append(out.Messages, openaiMessage{
					Role:       "tool",
					ToolCallID: result.ID,
					Content:    payload,
				})
			}
			// A caller can speak while a tool is running; the pipeline closes
			// the calls out and carries the words in the same history entry.
			// The text belongs after the tool messages, not before them.
			if m.Text != "" {
				out.Messages = append(out.Messages, openaiMessage{Role: "user", Content: m.Text})
			}
		case len(m.ToolCalls) > 0:
			calls := make([]openaiToolCall, 0, len(m.ToolCalls))
			for _, call := range m.ToolCalls {
				args := "{}"
				if len(call.Args) > 0 {
					args = string(call.Args)
				}
				calls = append(calls, openaiToolCall{
					ID:       call.ID,
					Type:     "function",
					Function: openaiFunctionCall{Name: call.Name, Arguments: args},
				})
			}
			out.Messages = append(out.Messages, openaiMessage{Role: "assistant", Content: m.Text, ToolCalls: calls})
		default:
			role := m.Role
			if role == "model" || role == "assistant" {
				role = "assistant"
			} else {
				role = "user"
			}
			out.Messages = append(out.Messages, openaiMessage{Role: role, Content: m.Text})
		}
	}
	if req.Prompt != "" {
		out.Messages = append(out.Messages, openaiMessage{Role: "user", Content: req.Prompt})
	}
	for _, tool := range req.Tools {
		for _, decl := range tool.FunctionDeclarations {
			out.Tools = append(out.Tools, openaiTool{
				Type: "function",
				Function: openaiToolDecl{
					Name:        decl.Name,
					Description: decl.Description,
					Parameters:  openaiSchema(decl.Parameters),
				},
			})
		}
	}
	return out
}

// openaiSchema rewrites a parameter schema into the casing this API expects.
// The wire protocol mirrors Gemini Live, so declarations arrive with Gemini's
// uppercase type names (OBJECT, STRING, …), which chat-completions rejects.
func openaiSchema(raw json.RawMessage) json.RawMessage {
	if len(raw) == 0 {
		return raw
	}
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return raw
	}
	lowerSchemaTypes(v)
	out, err := json.Marshal(v)
	if err != nil {
		return raw
	}
	return out
}

func lowerSchemaTypes(v any) {
	switch x := v.(type) {
	case map[string]any:
		if t, ok := x["type"].(string); ok {
			x["type"] = strings.ToLower(t)
		}
		for _, child := range x {
			lowerSchemaTypes(child)
		}
	case []any:
		for _, child := range x {
			lowerSchemaTypes(child)
		}
	}
}

// --- wire shapes (chat completions) ---

type openaiChatRequest struct {
	Model         string               `json:"model"`
	Messages      []openaiMessage      `json:"messages"`
	Tools         []openaiTool         `json:"tools,omitempty"`
	Temperature   *float64             `json:"temperature,omitempty"`
	MaxTokens     int                  `json:"max_tokens,omitempty"`
	Stream        bool                 `json:"stream"`
	StreamOptions *openaiStreamOptions `json:"stream_options,omitempty"`
}

type openaiStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type openaiMessage struct {
	Role       string           `json:"role"`
	Content    string           `json:"content,omitempty"`
	ToolCalls  []openaiToolCall `json:"tool_calls,omitempty"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
}

type openaiTool struct {
	Type     string         `json:"type"`
	Function openaiToolDecl `json:"function"`
}

type openaiToolDecl struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type openaiToolCall struct {
	Index    int                `json:"index,omitempty"`
	ID       string             `json:"id,omitempty"`
	Type     string             `json:"type,omitempty"`
	Function openaiFunctionCall `json:"function"`
}

type openaiFunctionCall struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
}

type openaiStreamChunk struct {
	Choices []struct {
		Delta struct {
			Content   string           `json:"content"`
			ToolCalls []openaiToolCall `json:"tool_calls"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		TotalTokens      int `json:"total_tokens"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
}

func readOpenAISSE(body io.Reader, onText func(string) error) (LLMResult, error) {
	var result LLMResult
	// Tool calls stream by index; names and arguments arrive in fragments, so
	// each index accumulates its own argument buffer until the stream ends.
	var partial []*FunctionCall
	argBuffs := map[int]*strings.Builder{}
	flush := func() {
		for i, call := range partial {
			if call == nil {
				continue
			}
			if call.ID == "" {
				call.ID = fmt.Sprintf("call_%d", i+1)
			}
			args := "{}"
			if buf := argBuffs[i]; buf != nil && buf.Len() > 0 {
				args = buf.String()
			}
			call.Args = json.RawMessage(args)
			result.ToolCalls = append(result.ToolCalls, *call)
		}
		partial, argBuffs = nil, map[int]*strings.Builder{}
	}

	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 64*1024), 4<<20)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		payload := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if payload == "" {
			continue
		}
		if payload == "[DONE]" {
			// The sentinel ends the stream. Waiting for EOF instead would block
			// the turn for the client timeout behind a gateway that keeps the
			// chunked body open.
			break
		}
		var chunk openaiStreamChunk
		if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
			return result, fmt.Errorf("realtimify: decode chat chunk: %w", err)
		}
		if chunk.Error != nil {
			return result, fmt.Errorf("realtimify: chat error: %s", chunk.Error.Message)
		}
		for _, choice := range chunk.Choices {
			if choice.FinishReason != "" {
				result.FinishReason = choice.FinishReason
			}
			if choice.Delta.Content != "" {
				result.Text += choice.Delta.Content
				if onText != nil {
					if err := onText(choice.Delta.Content); err != nil {
						return result, err
					}
				}
			}
			for _, delta := range choice.Delta.ToolCalls {
				for len(partial) <= delta.Index {
					partial = append(partial, nil)
				}
				call := partial[delta.Index]
				if call == nil {
					call = &FunctionCall{}
					partial[delta.Index] = call
				}
				if delta.ID != "" {
					call.ID = delta.ID
				}
				if delta.Function.Name != "" {
					call.Name = delta.Function.Name
				}
				if delta.Function.Arguments != "" {
					if argBuffs[delta.Index] == nil {
						argBuffs[delta.Index] = &strings.Builder{}
					}
					argBuffs[delta.Index].WriteString(delta.Function.Arguments)
				}
			}
		}
		if chunk.Usage != nil {
			result.Usage = UsageMetadata{
				PromptTokenCount:      chunk.Usage.PromptTokens,
				CandidatesTokenCount:  chunk.Usage.CompletionTokens,
				TotalTokenCount:       chunk.Usage.TotalTokens,
				PromptTokensDetails:   []TokenCount{{Modality: "TEXT", TokenCount: chunk.Usage.PromptTokens}},
				CandidateTokenDetails: []TokenCount{{Modality: "TEXT", TokenCount: chunk.Usage.CompletionTokens}},
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return result, err
	}
	flush()
	return result, nil
}
