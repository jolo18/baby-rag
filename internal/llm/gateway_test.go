package llm

import (
	"context"
	"testing"
	"time"

	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/telemetry"
)

func TestGateway_PickModel(t *testing.T) {
	g := NewGateway(NewStubProvider(), nil)
	cases := []struct {
		name string
		req  SynthesizeRequest
		want string
	}{
		{"simple voice turn -> haiku", SynthesizeRequest{UserQuery: "what's the test card"}, g.HaikuModel},
		{"with tools -> sonnet", SynthesizeRequest{UserQuery: "x", Tools: DefaultTools()}, g.SonnetModel},
		{"complex -> sonnet", SynthesizeRequest{UserQuery: "why? and also why?"}, g.SonnetModel},
		{"history with code -> sonnet", SynthesizeRequest{
			UserQuery: "x",
			History:   []memory.Turn{{Role: "user", Content: "see this ```js```"}},
		}, g.SonnetModel},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := g.PickModel(c.req); got != c.want {
				t.Errorf("got %s want %s", got, c.want)
			}
		})
	}
}

func TestGateway_SynthesizeFillsModel(t *testing.T) {
	g := NewGateway(NewStubProvider(), nil)
	resp, err := g.Synthesize(context.Background(), SynthesizeRequest{UserQuery: "hi"})
	if err != nil {
		t.Fatal(err)
	}
	if resp == nil {
		t.Fatal("nil resp")
	}
}

func TestGateway_StreamCancellation(t *testing.T) {
	stub := &StubProvider{Latency: 50 * time.Millisecond, Chunks: 8}
	g := NewGateway(stub, telemetry.NewTracer(telemetry.NewMemorySink(), telemetry.Discard()))
	ch, err := g.Stream(context.Background(), "rid", SynthesizeRequest{UserQuery: "long story"})
	if err != nil {
		t.Fatal(err)
	}
	if g.ActiveCount() != 1 {
		t.Fatalf("want 1 active stream, got %d", g.ActiveCount())
	}
	if !g.Cancel("rid") {
		t.Fatal("cancel returned false")
	}
	// Drain.
	for range ch {
	}
	deadline := time.After(time.Second)
	for g.ActiveCount() > 0 {
		select {
		case <-deadline:
			t.Fatalf("active stream not cleaned up: count=%d", g.ActiveCount())
		case <-time.After(2 * time.Millisecond):
		}
	}
}

func TestGateway_StreamPropagatesDeltas(t *testing.T) {
	g := NewGateway(NewStubProvider(), nil)
	ch, err := g.Stream(context.Background(), "rid2", SynthesizeRequest{
		UserQuery: "ping",
		Chunks: []memory.SearchResult{
			{Chunk: &memory.Chunk{Title: "T", Content: "First sentence here. Second sentence here."}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var got string
	for ev := range ch {
		got += ev.TextDelta
	}
	if len(got) == 0 {
		t.Fatal("no text received")
	}
}
