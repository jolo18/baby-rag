package storage

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/jolo18/baby-rag/internal/memory"
)

func TestLoadCorpus(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "c.jsonl")
	body := `{"id":"a","title":"A","section_path":["X"],"content":"alpha","source_url":"u"}` + "\n" +
		`{"id":"b","title":"B","section_path":[],"content":"beta","source_url":"u2"}` + "\n"
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := LoadCorpus(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].ID != "a" || got[1].Content != "beta" {
		t.Fatalf("got %+v", got)
	}
}

func TestLoadFAQs(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "faq.jsonl")
	body := `{"id":"x","keywords":["foo","bar"],"canonical_query":"q","answer":"a","voice_answer":"va","version":1}` + "\n"
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := LoadFAQs(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].ID != "x" || len(got[0].Keywords) != 2 {
		t.Fatalf("got %+v", got)
	}
}

func TestEmbedAndUpsert(t *testing.T) {
	emb := memory.NewHashEmbedder(64)
	store := memory.NewInMemoryChunkStore()
	chunks := []*memory.Chunk{
		{ID: "c1", Title: "T", Content: "alpha"},
		{ID: "c2", Title: "T", Content: "beta"},
	}
	if err := EmbedAndUpsert(context.Background(), store, emb, chunks); err != nil {
		t.Fatal(err)
	}
	if n, _ := store.Size(context.Background()); n != 2 {
		t.Fatalf("want 2, got %d", n)
	}
	c, _ := store.Get(context.Background(), "c1")
	if len(c.Embedding) == 0 {
		t.Fatal("embedding not populated")
	}
}

func TestLoadCorpus_FileMissing(t *testing.T) {
	if _, err := LoadCorpus("/nonexistent/x.jsonl"); err == nil {
		t.Fatal("want error")
	}
}
