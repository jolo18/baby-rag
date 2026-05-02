package memory

import (
	"context"
	"testing"
)

func sampleChunks(t *testing.T, e Embedder) []*Chunk {
	t.Helper()
	chunks := []*Chunk{
		{ID: "c1", Title: "Webhook Signature Verification", Content: "Verify the Stripe-Signature header using the raw request body and the endpoint secret. Express middleware that parses JSON will break this; use express.raw."},
		{ID: "c2", Title: "Test Cards", Content: "Use 4242 4242 4242 4242 with any future expiration and any 3-digit CVC. For 3D Secure use 4000 0027 6000 3184."},
		{ID: "c3", Title: "Subscription Proration", Content: "When upgrading or downgrading a subscription mid-cycle, Stripe prorates by default. Set proration_behavior to none to disable."},
		{ID: "c4", Title: "Connect Account Onboarding", Content: "Use Account Links for hosted onboarding. Connect Express accounts handle most KYC for you."},
		{ID: "c5", Title: "Refunds", Content: "Refunds can be issued for any successful charge. Partial refunds are supported by setting amount."},
	}
	texts := make([]string, len(chunks))
	for i, c := range chunks {
		texts[i] = c.Title + " " + c.Content
	}
	vecs, err := e.Embed(context.Background(), texts)
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	for i, c := range chunks {
		c.Embedding = vecs[i]
	}
	return chunks
}

func TestHybridSearch_FindsRelevantChunk(t *testing.T) {
	emb := NewHashEmbedder(256)
	store := NewInMemoryChunkStore()
	if err := store.UpsertChunks(context.Background(), sampleChunks(t, emb)); err != nil {
		t.Fatal(err)
	}
	hs := NewHybridSearcher(store, emb)
	hs.PreK = 10

	res, err := hs.Search(context.Background(), "why is my webhook signature failing", 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 {
		t.Fatal("no results")
	}
	if res[0].Chunk.ID != "c1" {
		t.Fatalf("expected webhook chunk first, got %s", res[0].Chunk.ID)
	}
}

func TestHybridSearch_EmptyStore(t *testing.T) {
	emb := NewHashEmbedder(64)
	store := NewInMemoryChunkStore()
	hs := NewHybridSearcher(store, emb)
	res, err := hs.Search(context.Background(), "anything", 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) != 0 {
		t.Fatalf("want empty, got %v", res)
	}
}

func TestHybridSearch_BM25OnlyWhenNoEmbedder(t *testing.T) {
	emb := NewHashEmbedder(64)
	store := NewInMemoryChunkStore()
	if err := store.UpsertChunks(context.Background(), sampleChunks(t, emb)); err != nil {
		t.Fatal(err)
	}
	hs := NewHybridSearcher(store, nil) // no embedder -> only BM25
	res, err := hs.Search(context.Background(), "test card 4242", 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 || res[0].Chunk.ID != "c2" {
		t.Fatalf("expected test cards chunk, got %v", res)
	}
}

func TestHybridSearch_RanksContainPositions(t *testing.T) {
	emb := NewHashEmbedder(256)
	store := NewInMemoryChunkStore()
	if err := store.UpsertChunks(context.Background(), sampleChunks(t, emb)); err != nil {
		t.Fatal(err)
	}
	hs := NewHybridSearcher(store, emb)

	res, err := hs.Search(context.Background(), "subscription proration", 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(res) == 0 {
		t.Fatal("no results")
	}
	if res[0].BM25Rank == 0 && res[0].DenseRank == 0 {
		t.Fatalf("expected at least one of BM25/Dense rank populated, got %+v", res[0])
	}
}

func TestInMemoryChunkStore_DefensiveCopy(t *testing.T) {
	emb := NewHashEmbedder(64)
	store := NewInMemoryChunkStore()
	chunks := []*Chunk{{ID: "x", Content: "hello", Embedding: []float32{1, 0, 0}}}
	_ = emb // unused but kept symmetrical
	if err := store.UpsertChunks(context.Background(), chunks); err != nil {
		t.Fatal(err)
	}
	got, _ := store.Get(context.Background(), "x")
	got.Content = "MUTATED"
	again, _ := store.Get(context.Background(), "x")
	if again.Content == "MUTATED" {
		t.Fatal("alias leak")
	}
}
