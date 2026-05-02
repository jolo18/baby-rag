package orchestrator

import (
	"context"
	"testing"

	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/voice"
)

// BenchmarkTurn_Tier1 measures end-to-end turn latency on the cache-hit path.
// This excludes external network: it's the floor of what voice latency can be.
func BenchmarkTurn_Tier1(b *testing.B) {
	estore := memory.NewMemoryEngramStore()
	_ = estore.PutEntry(context.Background(), &memory.FAQEntry{
		ID: "x", Keywords: []string{"test card"},
		CanonicalQuery: "test", Answer: "ok", VoiceAnswer: "ok",
	})
	eng := memory.NewEngram(estore)
	r := memory.NewRouter(eng, nil, nil, nil)
	g := llm.NewGateway(llm.NewStubProvider(), nil)
	o := NewOrchestrator(r, g, voice.NewStubTTS(), NewMemoryHistoryStore(), nil, nil)
	o.CallerID = "c"
	o.ConvoID = "x"

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		events := make(chan Event, 16)
		done := make(chan struct{})
		go func() {
			_, _ = o.Turn(context.Background(), "test", events)
			close(events)
			close(done)
		}()
		for range events {
		}
		<-done
	}
}

func BenchmarkTurn_Tier23WithStubLLM(b *testing.B) {
	emb := memory.NewHashEmbedder(256)
	cs := memory.NewInMemoryChunkStore()
	chunks := []*memory.Chunk{
		{ID: "c1", Title: "Subscription Proration", Content: "Stripe prorates by default mid-cycle. Set proration_behavior to none."},
		{ID: "c2", Title: "Webhooks", Content: "Use the raw request body to verify signatures."},
	}
	texts := []string{chunks[0].Title + " " + chunks[0].Content, chunks[1].Title + " " + chunks[1].Content}
	vecs, _ := emb.Embed(context.Background(), texts)
	for i := range chunks {
		chunks[i].Embedding = vecs[i]
	}
	_ = cs.UpsertChunks(context.Background(), chunks)
	hs := memory.NewHybridSearcher(cs, emb)
	estore := memory.NewMemoryEngramStore()
	eng := memory.NewEngram(estore)
	r := memory.NewRouter(eng, hs, nil, nil)
	g := llm.NewGateway(llm.NewStubProvider(), nil)
	o := NewOrchestrator(r, g, voice.NewStubTTS(), NewMemoryHistoryStore(), nil, nil)
	o.CallerID = "c"
	o.ConvoID = "x"

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		events := make(chan Event, 64)
		done := make(chan struct{})
		go func() {
			_, _ = o.Turn(context.Background(), "How does subscription proration work?", events)
			close(events)
			close(done)
		}()
		for range events {
		}
		<-done
	}
}
