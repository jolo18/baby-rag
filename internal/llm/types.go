// Package llm provides the LLM Gateway: a provider-agnostic abstraction over
// chat-completion APIs with prompt caching, tool use, and streaming.
package llm

import (
	"context"

	"github.com/jolo18/baby-rag/internal/memory"
)

// Role is the speaker of a message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// Message is a single chat-style message.
type Message struct {
	Role     Role
	Content  string
	CacheHit bool // true if the provider reported a cache read for this block
	// Cache marks this message as a cache breakpoint. Order matters; cacheable
	// blocks should appear before non-cacheable ones.
	Cache bool
	// ToolCalls is populated when the assistant invokes tools.
	ToolCalls []ToolCall
	// ToolCallID identifies which tool call this message is responding to (Role=Tool).
	ToolCallID string
}

// ToolDefinition is provider-agnostic.
type ToolDefinition struct {
	Name        string
	Description string
	// Schema is a JSON Schema object (encoded as map).
	Schema map[string]any
}

// ToolCall is the model's request to invoke a tool.
type ToolCall struct {
	ID    string
	Name  string
	Input map[string]any
}

// SynthesizeRequest carries everything needed for one LLM turn.
type SynthesizeRequest struct {
	Model       string
	System      string
	Profile     *memory.CallerProfile
	History     []memory.Turn
	Chunks      []memory.SearchResult
	UserQuery   string
	Tools       []ToolDefinition
	MaxTokens   int
	Temperature float64
	// Voice indicates the response will be spoken; some providers can ignore this.
	Voice bool
}

// SynthesizeResponse is the full result (non-streaming).
type SynthesizeResponse struct {
	Text       string
	ToolCalls  []ToolCall
	Model      string
	TokensIn   int
	TokensOut  int
	CacheRead  int
	CacheWrite int
	StopReason string
}

// StreamEvent is one chunk in a streamed response.
type StreamEvent struct {
	// One of these will be set.
	TextDelta string
	ToolCall  *ToolCall
	Done      bool
	Err       error
	Usage     *Usage
}

// Usage is the per-request token + cache accounting.
type Usage struct {
	Input      int
	Output     int
	CacheRead  int
	CacheWrite int
}

// Provider is the abstraction over LLM backends.
type Provider interface {
	// Synthesize executes a single non-streaming completion.
	Synthesize(ctx context.Context, req SynthesizeRequest) (*SynthesizeResponse, error)
	// StreamSynthesize emits StreamEvents as they arrive. The channel is
	// closed by the implementation when done.
	StreamSynthesize(ctx context.Context, req SynthesizeRequest) (<-chan StreamEvent, error)
	// Name identifies the backend (e.g., "anthropic", "stub").
	Name() string
}
