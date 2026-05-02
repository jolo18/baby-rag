package memory

import (
	"context"
	"fmt"
	"math/rand"
	"testing"
)

// BenchmarkEngramLookup_Hit measures the Tier 1 fast-path latency.
// Target (per spec section 3): < 10ms p50.
func BenchmarkEngramLookup_Hit(b *testing.B) {
	store := NewMemoryEngramStore()
	for _, e := range sampleEntries() {
		_ = store.PutEntry(context.Background(), e)
	}
	eng := NewEngram(store)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		hit, err := eng.Lookup(context.Background(), "What's the test card number for Stripe?")
		if err != nil {
			b.Fatal(err)
		}
		if hit == nil {
			b.Fatal("expected hit")
		}
	}
}

func BenchmarkEngramLookup_Miss(b *testing.B) {
	store := NewMemoryEngramStore()
	for _, e := range sampleEntries() {
		_ = store.PutEntry(context.Background(), e)
	}
	eng := NewEngram(store)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = eng.Lookup(context.Background(), "completely unrelated query about the weather today")
	}
}

func BenchmarkBM25_Search_1k(b *testing.B) {
	idx := buildBM25(1000)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		idx.Search("webhook signature verification", 5)
	}
}

func BenchmarkHybridSearch_100(b *testing.B) {
	emb := NewHashEmbedder(256)
	store := NewInMemoryChunkStore()
	chunks := make([]*Chunk, 100)
	for i := range chunks {
		c := &Chunk{ID: fmt.Sprintf("c%d", i), Title: fmt.Sprintf("Doc %d", i), Content: randomText(80)}
		chunks[i] = c
	}
	texts := make([]string, len(chunks))
	for i, c := range chunks {
		texts[i] = c.Title + " " + c.Content
	}
	vecs, _ := emb.Embed(context.Background(), texts)
	for i := range chunks {
		chunks[i].Embedding = vecs[i]
	}
	_ = store.UpsertChunks(context.Background(), chunks)
	hs := NewHybridSearcher(store, emb)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := hs.Search(context.Background(), "webhook signature failing", 5)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkRRF(b *testing.B) {
	a := make([]string, 50)
	c := make([]string, 50)
	for i := range a {
		a[i] = fmt.Sprintf("a%d", i)
		c[i] = fmt.Sprintf("a%d", (i*7)%50)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = RRF(60, a, c)
	}
}

func BenchmarkHashEmbedder_64(b *testing.B) {
	e := NewHashEmbedder(256)
	texts := []string{"quick brown fox jumped over the lazy dog"}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = e.Embed(context.Background(), texts)
	}
}

func BenchmarkRouter_Tier1Path(b *testing.B) {
	store := NewMemoryEngramStore()
	for _, e := range sampleEntries() {
		_ = store.PutEntry(context.Background(), e)
	}
	eng := NewEngram(store)
	r := NewRouter(eng, nil, nil, nil)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := r.Route(context.Background(), RouteRequest{Query: "What's the test card number for Stripe?"})
		if err != nil {
			b.Fatal(err)
		}
	}
}

func buildBM25(n int) *BM25Index {
	idx := NewBM25Index()
	for i := 0; i < n; i++ {
		idx.AddDocument(fmt.Sprintf("d%d", i), randomText(60))
	}
	idx.AddDocument("targetdoc", "stripe webhook signature verification using raw request body")
	return idx
}

var rng = rand.New(rand.NewSource(42))

var lex = []string{
	"stripe", "webhook", "signature", "verify", "payment", "intent", "subscription",
	"refund", "charge", "card", "test", "express", "raw", "body", "endpoint",
	"secret", "header", "session", "checkout", "connect", "account", "onboarding",
	"sca", "3ds", "3d", "secure", "idempotency", "key", "currency", "amount",
}

func randomText(n int) string {
	out := ""
	for i := 0; i < n; i++ {
		if i > 0 {
			out += " "
		}
		out += lex[rng.Intn(len(lex))]
	}
	return out
}
