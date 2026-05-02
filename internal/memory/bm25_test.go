package memory

import "testing"

func TestBM25_BasicRanking(t *testing.T) {
	idx := NewBM25Index()
	idx.AddDocument("d1", "stripe webhook signature verification")
	idx.AddDocument("d2", "stripe checkout session creation flow")
	idx.AddDocument("d3", "node sdk installation guide")
	idx.AddDocument("d4", "webhook signature failed how to debug")

	got := idx.Search("webhook signature", 5)
	if len(got) < 2 {
		t.Fatalf("want at least 2 results, got %v", got)
	}
	// d1 and d4 mention both terms, d2 only stripe; d3 has neither.
	if got[0].ID != "d1" && got[0].ID != "d4" {
		t.Fatalf("expected webhook+signature doc on top, got %v", got)
	}
	for _, r := range got {
		if r.ID == "d3" {
			t.Errorf("d3 has no query terms; should not appear, got score=%f", r.Score)
		}
	}
}

func TestBM25_RareTermBoost(t *testing.T) {
	idx := NewBM25Index()
	idx.AddDocument("d1", "common common common")
	idx.AddDocument("d2", "common common rare")
	idx.AddDocument("d3", "common")
	idx.AddDocument("d4", "common")
	res := idx.Search("rare", 5)
	if len(res) != 1 || res[0].ID != "d2" {
		t.Fatalf("rare term should pin d2, got %v", res)
	}
}

func TestBM25_ReplaceDocument(t *testing.T) {
	idx := NewBM25Index()
	idx.AddDocument("d1", "alpha beta")
	idx.AddDocument("d1", "gamma delta") // replace
	if idx.Size() != 1 {
		t.Fatalf("size should be 1, got %d", idx.Size())
	}
	if got := idx.Search("alpha", 1); len(got) != 0 {
		t.Fatalf("old terms leaked: %v", got)
	}
	if got := idx.Search("gamma", 1); len(got) != 1 || got[0].ID != "d1" {
		t.Fatalf("new terms missing: %v", got)
	}
}

func TestBM25_EmptyQuery(t *testing.T) {
	idx := NewBM25Index()
	idx.AddDocument("d1", "anything")
	if got := idx.Search("", 5); got != nil {
		t.Fatalf("empty query should return nil, got %v", got)
	}
}
