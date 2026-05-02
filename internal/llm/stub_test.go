package llm

import (
	"context"
	"strings"
	"testing"

	"github.com/jolo18/baby-rag/internal/memory"
)

func TestStubProvider_SynthesizeUsesChunkTitle(t *testing.T) {
	p := NewStubProvider()
	req := SynthesizeRequest{
		UserQuery: "what's the test card",
		Chunks: []memory.SearchResult{
			{Chunk: &memory.Chunk{Title: "Test Cards", Content: "Use 4242 4242 4242 4242 with any future expiration."}},
		},
	}
	resp, err := p.Synthesize(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(resp.Text, "Test Cards") {
		t.Fatalf("expected chunk title cited, got %q", resp.Text)
	}
	if resp.Model != "stub" {
		t.Fatalf("want stub model, got %s", resp.Model)
	}
}

func TestStubProvider_StreamEmitsChunks(t *testing.T) {
	p := NewStubProvider()
	p.Chunks = 3
	req := SynthesizeRequest{
		UserQuery: "anything",
		Chunks: []memory.SearchResult{
			{Chunk: &memory.Chunk{Title: "X", Content: "hello world abc def ghi jkl mno pqr stu vwx yz."}},
		},
	}
	ch, err := p.StreamSynthesize(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	var deltas []string
	var done bool
	for ev := range ch {
		if ev.Err != nil {
			t.Fatal(ev.Err)
		}
		if ev.Done {
			done = true
			continue
		}
		if ev.TextDelta != "" {
			deltas = append(deltas, ev.TextDelta)
		}
	}
	if !done {
		t.Fatal("never got Done event")
	}
	if len(deltas) < 2 {
		t.Fatalf("want multiple deltas, got %v", deltas)
	}
}

func TestStubProvider_FallbackWithoutChunks(t *testing.T) {
	p := NewStubProvider()
	resp, err := p.Synthesize(context.Background(), SynthesizeRequest{UserQuery: "what is 2+2"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.ToLower(resp.Text), "stripe") {
		t.Fatalf("fallback should mention Stripe, got %q", resp.Text)
	}
}

func TestFormatProfile(t *testing.T) {
	p := &memory.CallerProfile{CallerID: "abc", SDK: "stripe-node", SDKVersion: "18.2.0"}
	out := FormatProfile(p)
	if !strings.Contains(out, "stripe-node") {
		t.Fatalf("missing sdk: %q", out)
	}
	if !strings.Contains(out, "18.2.0") {
		t.Fatalf("missing version: %q", out)
	}
}

func TestFormatChunks_EmptySafe(t *testing.T) {
	out := FormatChunks(nil)
	if !strings.Contains(out, "none") {
		t.Fatalf("want 'none', got %q", out)
	}
}

func TestFormatRequest_Combines(t *testing.T) {
	req := SynthesizeRequest{
		UserQuery: "ping",
		Profile:   &memory.CallerProfile{CallerID: "c1", SDK: "stripe-go"},
		History:   []memory.Turn{{Role: "user", Content: "hi"}, {Role: "assistant", Content: "hey"}},
		Chunks:    []memory.SearchResult{{Chunk: &memory.Chunk{Title: "X", Content: "y"}}},
	}
	out := FormatRequest(req)
	for _, want := range []string{"stripe-go", "RECENT TURNS", "RETRIEVED DOCS", "USER QUESTION: ping"} {
		if !strings.Contains(out, want) {
			t.Errorf("missing %q in:\n%s", want, out)
		}
	}
}
