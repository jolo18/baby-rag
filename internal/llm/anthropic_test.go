package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/jolo18/baby-rag/internal/memory"
)

func TestAnthropic_BuildRequestUsesCacheBreakpoints(t *testing.T) {
	a := NewAnthropicProvider("k")
	req := SynthesizeRequest{
		UserQuery: "what is sca",
		Profile:   &memory.CallerProfile{CallerID: "c1", SDK: "stripe-node"},
		Chunks: []memory.SearchResult{
			{Chunk: &memory.Chunk{Title: "SCA", Content: "Strong customer auth."}},
		},
	}
	wire := a.buildRequest(req)
	if len(wire.System) != 1 || wire.System[0].CacheControl == nil {
		t.Fatal("system block must be cacheable")
	}
	msg := wire.Messages[0]
	if len(msg.Content) != 2 {
		t.Fatalf("want 2 content blocks (cached prefix + volatile suffix), got %d", len(msg.Content))
	}
	if msg.Content[0].CacheControl == nil {
		t.Fatal("first user block (profile+history) must be cacheable")
	}
	if msg.Content[1].CacheControl != nil {
		t.Fatal("second user block (chunks+query) must NOT be cached")
	}
	if !strings.Contains(msg.Content[0].Text, "stripe-node") {
		t.Fatalf("profile not in cached prefix: %q", msg.Content[0].Text)
	}
	if !strings.Contains(msg.Content[1].Text, "what is sca") {
		t.Fatalf("query missing in volatile suffix: %q", msg.Content[1].Text)
	}
}

func TestAnthropic_SynthesizeRoundtrip(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("x-api-key"); got != "test-key" {
			t.Errorf("x-api-key not forwarded: %q", got)
		}
		body, _ := io.ReadAll(r.Body)
		var got map[string]any
		_ = json.Unmarshal(body, &got)
		if got["model"] != "claude-haiku-4-5-20251001" {
			t.Errorf("default model not used: %v", got["model"])
		}
		_, _ = w.Write([]byte(`{"id":"m1","model":"claude-haiku-4-5-20251001","stop_reason":"end_turn","content":[{"type":"text","text":"hello there"}],"usage":{"input_tokens":10,"output_tokens":3,"cache_read_input_tokens":7,"cache_creation_input_tokens":0}}`))
	}))
	defer srv.Close()
	a := NewAnthropicProvider("test-key")
	a.BaseURL = srv.URL

	resp, err := a.Synthesize(context.Background(), SynthesizeRequest{UserQuery: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Text != "hello there" {
		t.Fatalf("text=%q", resp.Text)
	}
	if resp.CacheRead != 7 {
		t.Fatalf("want cache_read=7, got %d", resp.CacheRead)
	}
}

func TestAnthropic_StreamSSE(t *testing.T) {
	body := `event: message_start
data: {"type":"message_start","usage":{"input_tokens":12,"cache_read_input_tokens":10}}

event: content_block_delta
data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hello "}}

event: content_block_delta
data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"world"}}

event: message_delta
data: {"type":"message_delta","usage":{"output_tokens":5}}

event: message_stop
data: {"type":"message_stop"}

`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	a := NewAnthropicProvider("k")
	a.BaseURL = srv.URL

	ch, err := a.StreamSynthesize(context.Background(), SynthesizeRequest{UserQuery: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	var collected string
	var done bool
	for ev := range ch {
		if ev.Err != nil {
			t.Fatal(ev.Err)
		}
		collected += ev.TextDelta
		if ev.Done {
			done = true
			if ev.Usage == nil || ev.Usage.Output != 5 {
				t.Fatalf("usage not aggregated: %+v", ev.Usage)
			}
		}
	}
	if !done {
		t.Fatal("no Done event")
	}
	if collected != "hello world" {
		t.Fatalf("want 'hello world', got %q", collected)
	}
}

func TestAnthropic_ErrorPropagated(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(429)
		_, _ = w.Write([]byte(`{"error":"rate limited"}`))
	}))
	defer srv.Close()
	a := NewAnthropicProvider("k")
	a.BaseURL = srv.URL
	_, err := a.Synthesize(context.Background(), SynthesizeRequest{UserQuery: "x"})
	if err == nil || !strings.Contains(err.Error(), "429") {
		t.Fatalf("want 429 in error, got %v", err)
	}
}
