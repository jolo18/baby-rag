package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// AnthropicProvider talks to https://api.anthropic.com/v1/messages.
//
// Prompt caching is enabled via cache_control breakpoints on the system prompt
// and the profile/history block (per spec section 6).
type AnthropicProvider struct {
	APIKey     string
	BaseURL    string // override for tests; defaults to api.anthropic.com
	HTTPClient *http.Client
	// AnthropicVersion sent in the header.
	APIVersion string
	// DefaultModel used when SynthesizeRequest.Model is empty.
	DefaultModel string
}

// NewAnthropicProvider builds a provider with sensible defaults.
func NewAnthropicProvider(apiKey string) *AnthropicProvider {
	return &AnthropicProvider{
		APIKey:       apiKey,
		BaseURL:      "https://api.anthropic.com",
		HTTPClient:   &http.Client{Timeout: 60 * time.Second},
		APIVersion:   "2023-06-01",
		DefaultModel: "claude-haiku-4-5-20251001",
	}
}

func (a *AnthropicProvider) Name() string { return "anthropic" }

// anthropicMessage is the wire format.
type anthropicMessage struct {
	Role    string             `json:"role"`
	Content []anthropicContent `json:"content"`
}

type anthropicContent struct {
	Type         string                  `json:"type"`
	Text         string                  `json:"text,omitempty"`
	CacheControl *anthropicCacheControl  `json:"cache_control,omitempty"`
	ToolUseID    string                  `json:"tool_use_id,omitempty"`
	Content      string                  `json:"content,omitempty"` // for tool_result
	ID           string                  `json:"id,omitempty"`      // for tool_use
	Name         string                  `json:"name,omitempty"`
	Input        map[string]any          `json:"input,omitempty"`
}

type anthropicCacheControl struct {
	Type string `json:"type"` // "ephemeral"
}

type anthropicSystem struct {
	Type         string                 `json:"type"`
	Text         string                 `json:"text"`
	CacheControl *anthropicCacheControl `json:"cache_control,omitempty"`
}

type anthropicTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"input_schema"`
}

type anthropicRequest struct {
	Model       string             `json:"model"`
	MaxTokens   int                `json:"max_tokens"`
	System      []anthropicSystem  `json:"system,omitempty"`
	Messages    []anthropicMessage `json:"messages"`
	Tools       []anthropicTool    `json:"tools,omitempty"`
	Temperature float64            `json:"temperature,omitempty"`
	Stream      bool               `json:"stream,omitempty"`
}

type anthropicResponse struct {
	ID      string `json:"id"`
	Model   string `json:"model"`
	Content []struct {
		Type  string         `json:"type"`
		Text  string         `json:"text,omitempty"`
		ID    string         `json:"id,omitempty"`
		Name  string         `json:"name,omitempty"`
		Input map[string]any `json:"input,omitempty"`
	} `json:"content"`
	StopReason string `json:"stop_reason"`
	Usage      struct {
		InputTokens              int `json:"input_tokens"`
		OutputTokens             int `json:"output_tokens"`
		CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
		CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	} `json:"usage"`
}

func (a *AnthropicProvider) buildRequest(req SynthesizeRequest) anthropicRequest {
	model := req.Model
	if model == "" {
		model = a.DefaultModel
	}
	maxTok := req.MaxTokens
	if maxTok == 0 {
		maxTok = 1024
	}

	out := anthropicRequest{
		Model:       model,
		MaxTokens:   maxTok,
		Temperature: req.Temperature,
	}

	// System: if a custom system was provided use it, else the canonical one.
	sys := req.System
	if sys == "" {
		sys = SystemPrompt
	}
	out.System = []anthropicSystem{{
		Type:         "text",
		Text:         sys,
		CacheControl: &anthropicCacheControl{Type: "ephemeral"},
	}}

	// Build the cacheable user-side prefix (profile + history) and the
	// volatile suffix (chunks + query).
	prefix := FormatProfile(req.Profile)
	if h := FormatHistory(req.History); h != "" {
		prefix += "\n\n" + h
	}
	suffix := FormatChunks(req.Chunks) + "\n\nUSER QUESTION: " + req.UserQuery

	out.Messages = []anthropicMessage{{
		Role: "user",
		Content: []anthropicContent{
			{
				Type:         "text",
				Text:         prefix,
				CacheControl: &anthropicCacheControl{Type: "ephemeral"},
			},
			{
				Type: "text",
				Text: suffix,
			},
		},
	}}

	for _, t := range req.Tools {
		out.Tools = append(out.Tools, anthropicTool{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: t.Schema,
		})
	}
	return out
}

func (a *AnthropicProvider) Synthesize(ctx context.Context, req SynthesizeRequest) (*SynthesizeResponse, error) {
	body, err := json.Marshal(a.buildRequest(req))
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, a.BaseURL+"/v1/messages", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("x-api-key", a.APIKey)
	httpReq.Header.Set("anthropic-version", a.APIVersion)

	resp, err := a.HTTPClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	rb, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		return nil, fmt.Errorf("anthropic %d: %s", resp.StatusCode, string(rb))
	}
	var ar anthropicResponse
	if err := json.Unmarshal(rb, &ar); err != nil {
		return nil, fmt.Errorf("decode: %w (body=%s)", err, string(rb))
	}
	out := &SynthesizeResponse{
		Model:      ar.Model,
		StopReason: ar.StopReason,
		TokensIn:   ar.Usage.InputTokens,
		TokensOut:  ar.Usage.OutputTokens,
		CacheRead:  ar.Usage.CacheReadInputTokens,
		CacheWrite: ar.Usage.CacheCreationInputTokens,
	}
	for _, c := range ar.Content {
		switch c.Type {
		case "text":
			out.Text += c.Text
		case "tool_use":
			out.ToolCalls = append(out.ToolCalls, ToolCall{ID: c.ID, Name: c.Name, Input: c.Input})
		}
	}
	return out, nil
}

// StreamSynthesize uses Anthropic's SSE streaming protocol.
func (a *AnthropicProvider) StreamSynthesize(ctx context.Context, req SynthesizeRequest) (<-chan StreamEvent, error) {
	wire := a.buildRequest(req)
	wire.Stream = true
	body, err := json.Marshal(wire)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, a.BaseURL+"/v1/messages", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("x-api-key", a.APIKey)
	httpReq.Header.Set("anthropic-version", a.APIVersion)
	httpReq.Header.Set("Accept", "text/event-stream")

	resp, err := a.HTTPClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		rb, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		return nil, fmt.Errorf("anthropic stream %d: %s", resp.StatusCode, string(rb))
	}
	out := make(chan StreamEvent, 16)
	go a.readSSE(resp.Body, out)
	return out, nil
}

// readSSE parses Anthropic's "event: ... \n data: {...}" stream.
func (a *AnthropicProvider) readSSE(body io.ReadCloser, out chan<- StreamEvent) {
	defer body.Close()
	defer close(out)
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1<<20)

	var currentToolCall *ToolCall
	var partialJSON strings.Builder
	usage := &Usage{}

	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		payload := strings.TrimPrefix(line, "data: ")
		if payload == "[DONE]" {
			out <- StreamEvent{Done: true, Usage: usage}
			return
		}
		var evt struct {
			Type    string `json:"type"`
			Index   int    `json:"index"`
			Delta   struct {
				Type        string `json:"type"`
				Text        string `json:"text"`
				PartialJSON string `json:"partial_json"`
				StopReason  string `json:"stop_reason"`
			} `json:"delta"`
			ContentBlock struct {
				Type  string         `json:"type"`
				ID    string         `json:"id"`
				Name  string         `json:"name"`
				Input map[string]any `json:"input"`
				Text  string         `json:"text"`
			} `json:"content_block"`
			Usage struct {
				InputTokens              int `json:"input_tokens"`
				OutputTokens             int `json:"output_tokens"`
				CacheReadInputTokens     int `json:"cache_read_input_tokens"`
				CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal([]byte(payload), &evt); err != nil {
			continue
		}
		switch evt.Type {
		case "content_block_start":
			if evt.ContentBlock.Type == "tool_use" {
				currentToolCall = &ToolCall{ID: evt.ContentBlock.ID, Name: evt.ContentBlock.Name, Input: map[string]any{}}
				partialJSON.Reset()
			}
		case "content_block_delta":
			if evt.Delta.Type == "text_delta" && evt.Delta.Text != "" {
				out <- StreamEvent{TextDelta: evt.Delta.Text}
			}
			if evt.Delta.Type == "input_json_delta" {
				partialJSON.WriteString(evt.Delta.PartialJSON)
			}
		case "content_block_stop":
			if currentToolCall != nil {
				if partialJSON.Len() > 0 {
					_ = json.Unmarshal([]byte(partialJSON.String()), &currentToolCall.Input)
				}
				out <- StreamEvent{ToolCall: currentToolCall}
				currentToolCall = nil
				partialJSON.Reset()
			}
		case "message_delta":
			usage.Output += evt.Usage.OutputTokens
		case "message_start":
			usage.Input = evt.Usage.InputTokens
			usage.CacheRead = evt.Usage.CacheReadInputTokens
			usage.CacheWrite = evt.Usage.CacheCreationInputTokens
		case "message_stop":
			out <- StreamEvent{Done: true, Usage: usage}
			return
		}
	}
	if err := scanner.Err(); err != nil {
		out <- StreamEvent{Err: err}
	}
	out <- StreamEvent{Done: true, Usage: usage}
}

var _ Provider = (*AnthropicProvider)(nil)
