package llm

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/jolo18/baby-rag/internal/memory"
)

// StubProvider is an offline LLM. It writes a deterministic response built
// from the caller's query and the highest-scoring retrieved chunk. Useful
// for tests, eval baselines, and the demo path when no API key is configured.
type StubProvider struct {
	// Latency simulates time-to-first-token.
	Latency time.Duration
	// Chunks streams output as N text deltas.
	Chunks int
}

// NewStubProvider builds a stub with sensible defaults.
func NewStubProvider() *StubProvider {
	return &StubProvider{Latency: 0, Chunks: 4}
}

func (s *StubProvider) Name() string { return "stub" }

func (s *StubProvider) Synthesize(ctx context.Context, req SynthesizeRequest) (*SynthesizeResponse, error) {
	if s.Latency > 0 {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(s.Latency):
		}
	}
	body := s.compose(req)
	return &SynthesizeResponse{
		Text:       body,
		Model:      "stub",
		TokensIn:   approxTokens(req),
		TokensOut:  approxTokens(SynthesizeRequest{UserQuery: body}),
		StopReason: "end_turn",
	}, nil
}

func (s *StubProvider) StreamSynthesize(ctx context.Context, req SynthesizeRequest) (<-chan StreamEvent, error) {
	out := make(chan StreamEvent, 8)
	go func() {
		defer close(out)
		body := s.compose(req)
		// Split on whitespace so deltas resemble token boundaries.
		parts := splitN(body, max(s.Chunks, 1))
		for _, p := range parts {
			select {
			case <-ctx.Done():
				out <- StreamEvent{Err: ctx.Err()}
				return
			case out <- StreamEvent{TextDelta: p}:
			}
		}
		out <- StreamEvent{Done: true, Usage: &Usage{Input: approxTokens(req), Output: len(strings.Fields(body))}}
	}()
	return out, nil
}

func (s *StubProvider) compose(req SynthesizeRequest) string {
	var b strings.Builder
	if len(req.Chunks) > 0 {
		c := req.Chunks[0].Chunk
		fmt.Fprintf(&b, "Per the %s doc, ", or(c.Title, "Stripe documentation"))
		// Take the first sentence-ish span from the chunk, or up to 240 chars.
		excerpt := c.Content
		if i := strings.IndexAny(excerpt, ".!?"); i > 30 && i < 280 {
			excerpt = excerpt[:i+1]
		} else if len(excerpt) > 240 {
			excerpt = excerpt[:240]
		}
		b.WriteString(excerpt)
	} else {
		b.WriteString("I don't have a specific doc for that, but here's what I know: ")
		b.WriteString(req.UserQuery)
		b.WriteString(". If you need an authoritative answer, check the Stripe docs.")
	}
	if req.Profile != nil && req.Profile.SDK != "" {
		fmt.Fprintf(&b, " Since you're on the %s SDK, the conventions match.", req.Profile.SDK)
	}
	return strings.TrimSpace(b.String())
}

func approxTokens(req SynthesizeRequest) int {
	// Rough token estimate: 1 token ~ 4 chars.
	chars := len(req.System) + len(req.UserQuery)
	for _, c := range req.Chunks {
		chars += len(c.Chunk.Content)
	}
	for _, t := range req.History {
		chars += len(t.Content)
	}
	return chars / 4
}

func splitN(s string, n int) []string {
	if n <= 1 || len(s) == 0 {
		return []string{s}
	}
	step := len(s) / n
	if step == 0 {
		step = 1
	}
	out := make([]string, 0, n)
	for i := 0; i < len(s); i += step {
		end := i + step
		if end > len(s) {
			end = len(s)
		}
		out = append(out, s[i:end])
	}
	return out
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// _ asserts at compile time that StubProvider satisfies Provider.
var _ Provider = (*StubProvider)(nil)

// FormatRequest is a small helper that builds the user-side prompt block from
// a SynthesizeRequest. Useful for snapshot tests and for adapters that
// concatenate everything into a single text body.
func FormatRequest(req SynthesizeRequest) string {
	var b strings.Builder
	b.WriteString(FormatProfile(req.Profile))
	b.WriteString("\n\n")
	if h := FormatHistory(req.History); h != "" {
		b.WriteString(h)
		b.WriteString("\n\n")
	}
	b.WriteString(FormatChunks(req.Chunks))
	b.WriteString("\n\nUSER QUESTION: ")
	b.WriteString(req.UserQuery)
	return b.String()
}

// _ asserts at compile-time that we can pass a memory.SearchResult slice in.
var _ = memory.SearchResult{}
