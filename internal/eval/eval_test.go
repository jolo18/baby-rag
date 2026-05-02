package eval

import (
	"context"
	"encoding/json"
	"os"
	"testing"

	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/orchestrator"
	"github.com/jolo18/baby-rag/internal/voice"
)

func TestRecallAndNDCG(t *testing.T) {
	got := []string{"a", "b", "c", "d", "e"}
	gold := []string{"c"}
	if !recallAt(got, gold, 5) {
		t.Fatal("expected recall hit")
	}
	if recallAt(got, gold, 2) {
		t.Fatal("expected miss at k=2")
	}
	if got := ndcgAt(got, gold, 10); got <= 0 {
		t.Fatal("nDCG should be positive when relevant doc present")
	}
	if got := ndcgAt([]string{"x", "y"}, []string{"z"}, 10); got != 0 {
		t.Fatalf("nDCG should be 0 with no overlap, got %v", got)
	}
}

func TestPercentile(t *testing.T) {
	xs := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	if got := percentile(xs, 0.5); got != 5 && got != 6 {
		// idx=4 -> 5 by our rule
		t.Errorf("p50 unexpected: %v", got)
	}
	if got := percentile(xs, 0.95); got < 9 || got > 10 {
		t.Errorf("p95 want ~10, got %v", got)
	}
	if got := percentile(nil, 0.5); got != 0 {
		t.Errorf("nil -> 0, got %v", got)
	}
}

func TestLoadGoldQuestions(t *testing.T) {
	tmp, err := os.CreateTemp(t.TempDir(), "g*.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tmp.WriteString(`{"id":"x","question":"q","gold_doc_ids":["d1"]}` + "\n"); err != nil {
		t.Fatal(err)
	}
	tmp.Close()
	got, err := LoadGoldQuestions(tmp.Name())
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].ID != "x" {
		t.Fatalf("got %+v", got)
	}
}

func setupCorpus(t *testing.T) (memory.ChunkStore, memory.Embedder) {
	t.Helper()
	emb := memory.NewHashEmbedder(256)
	store := memory.NewInMemoryChunkStore()
	chunks := []*memory.Chunk{
		{ID: "docs_testing_cards_0", Title: "Testing cards", Content: "Use 4242 4242 4242 4242 for testing."},
		{ID: "docs_webhooks_signatures_0", Title: "Webhook signatures", Content: "Verify webhook signatures with the raw request body."},
		{ID: "docs_subscriptions_proration_0", Title: "Subscription proration", Content: "Stripe prorates subscription changes by default."},
		{ID: "noise_1", Title: "Noise", Content: "Random words about other topics."},
	}
	texts := make([]string, len(chunks))
	for i, c := range chunks {
		texts[i] = c.Title + " " + c.Content
	}
	vecs, _ := emb.Embed(context.Background(), texts)
	for i, c := range chunks {
		c.Embedding = vecs[i]
	}
	_ = store.UpsertChunks(context.Background(), chunks)
	return store, emb
}

func TestRunRetrieval_Hybrid(t *testing.T) {
	store, emb := setupCorpus(t)
	hs := memory.NewHybridSearcher(store, emb)
	gold := []GoldQuestion{
		{ID: "q1", Question: "Where is the test card 4242", GoldDocIDs: []string{"docs_testing_cards_0"}},
		{ID: "q2", Question: "Why does my webhook signature fail", GoldDocIDs: []string{"docs_webhooks_signatures_0"}},
	}
	rep := RunRetrieval(context.Background(), &HybridSearcherWrapper{HS: hs}, gold)
	if rep.RecallAt5 < 0.99 {
		t.Errorf("recall should be 1.0 on this synthetic set, got %v", rep.RecallAt5)
	}
	if rep.Variant != "hybrid" {
		t.Errorf("variant=%s", rep.Variant)
	}
}

func TestRunRetrieval_BaselinesDiffer(t *testing.T) {
	store, emb := setupCorpus(t)
	bm := memory.NewBM25Index()
	for _, id := range []string{"docs_testing_cards_0", "docs_webhooks_signatures_0", "docs_subscriptions_proration_0", "noise_1"} {
		c, _ := store.Get(context.Background(), id)
		bm.AddDocument(c.ID, c.Title+" "+c.Content)
	}
	gold := []GoldQuestion{{ID: "q1", Question: "test card 4242", GoldDocIDs: []string{"docs_testing_cards_0"}}}
	bmRep := RunRetrieval(context.Background(), &BM25OnlySearcher{Idx: bm}, gold)
	dnRep := RunRetrieval(context.Background(), &DenseOnlySearcher{Embedder: emb, Store: store}, gold)
	if bmRep.RecallAt5 == 0 && dnRep.RecallAt5 == 0 {
		t.Fatal("at least one baseline should hit")
	}
}

func TestHeuristicScorer(t *testing.T) {
	s := HeuristicScorer{}
	q := GoldQuestion{GoldAnswer: "Use 4242 4242 4242 4242 for testing"}
	good := s.Score(q, "use 4242 4242 4242 4242 for testing in dev")
	bad := s.Score(q, "completely unrelated answer about refunds")
	if good <= bad {
		t.Fatalf("good=%v should beat bad=%v", good, bad)
	}
	if good > 5 || bad < 1 {
		t.Fatalf("scores out of range: good=%v bad=%v", good, bad)
	}
}

func buildOrchForEval(t *testing.T) *orchestrator.Orchestrator {
	t.Helper()
	store, emb := setupCorpus(t)
	estore := memory.NewMemoryEngramStore()
	_ = estore.PutEntry(context.Background(), &memory.FAQEntry{
		ID: "test_card_basics", Keywords: []string{"test card"},
		CanonicalQuery: "What's the test card number for Stripe?",
		Answer:         "Use 4242 4242 4242 4242 with any future expiration date.",
	})
	eng := memory.NewEngram(estore)
	hs := memory.NewHybridSearcher(store, emb)
	r := memory.NewRouter(eng, hs, nil, nil)
	g := llm.NewGateway(llm.NewStubProvider(), nil)
	hist := orchestrator.NewMemoryHistoryStore()
	o := orchestrator.NewOrchestrator(r, g, voice.NewStubTTS(), hist, nil, nil)
	o.CallerID = "c"
	o.ConvoID = "conv"
	return o
}

func TestRunAnswerQuality_Tier1AndTier23(t *testing.T) {
	o := buildOrchForEval(t)
	gold := []GoldQuestion{
		{ID: "g1", Question: "What's the test card number for Stripe?", GoldAnswer: "Use 4242 4242 4242 4242"},
		{ID: "g2", Question: "Webhook signature failing", GoldAnswer: "Use raw request body to verify webhook signatures"},
	}
	rep := RunAnswerQuality(context.Background(), o, HeuristicScorer{}, gold)
	if rep.N != 2 {
		t.Fatalf("want 2, got %d", rep.N)
	}
	if rep.Tier1Hits == 0 {
		t.Fatal("expected at least one tier-1 hit")
	}
	if rep.Mean < 1 || rep.Mean > 5 {
		t.Fatalf("mean out of range: %v", rep.Mean)
	}
}

func TestWriteJSON(t *testing.T) {
	tmp, _ := os.CreateTemp(t.TempDir(), "out*.json")
	defer tmp.Close()
	if err := WriteJSON(tmp, map[string]int{"a": 1}); err != nil {
		t.Fatal(err)
	}
	tmp.Seek(0, 0)
	dec := json.NewDecoder(tmp)
	var got map[string]int
	if err := dec.Decode(&got); err != nil {
		t.Fatal(err)
	}
	if got["a"] != 1 {
		t.Fatalf("got %v", got)
	}
}
