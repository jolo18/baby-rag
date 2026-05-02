// Package storage provides JSONL loaders that bridge dataset files into the
// in-memory data structures used by the CLIs and eval harness.
package storage

import (
	"bufio"
	"context"
	"encoding/json"
	"os"

	"github.com/jolo18/baby-rag/internal/memory"
)

// CorpusRow is the wire shape of corpus.jsonl.
type CorpusRow struct {
	ID          string   `json:"id"`
	Title       string   `json:"title"`
	SectionPath []string `json:"section_path"`
	Content     string   `json:"content"`
	SourceURL   string   `json:"source_url"`
}

// LoadCorpus reads chunks from a JSONL file and returns memory.Chunks. They
// are NOT embedded; callers should embed and upsert them.
func LoadCorpus(path string) ([]*memory.Chunk, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []*memory.Chunk
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	for sc.Scan() {
		var r CorpusRow
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			return nil, err
		}
		out = append(out, &memory.Chunk{
			ID: r.ID, Title: r.Title, SectionPath: r.SectionPath,
			Content: r.Content, SourceURL: r.SourceURL, SourceType: "docs",
		})
	}
	return out, sc.Err()
}

// LoadFAQs reads FAQ entries from a JSONL file.
func LoadFAQs(path string) ([]*memory.FAQEntry, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []*memory.FAQEntry
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	for sc.Scan() {
		var e memory.FAQEntry
		if err := json.Unmarshal(sc.Bytes(), &e); err != nil {
			return nil, err
		}
		out = append(out, &e)
	}
	return out, sc.Err()
}

// EmbedAndUpsert embeds chunks via emb and writes them to store.
func EmbedAndUpsert(ctx context.Context, store memory.ChunkStore, emb memory.Embedder, chunks []*memory.Chunk) error {
	if len(chunks) == 0 {
		return nil
	}
	const batch = 64
	for i := 0; i < len(chunks); i += batch {
		end := i + batch
		if end > len(chunks) {
			end = len(chunks)
		}
		texts := make([]string, end-i)
		for j, c := range chunks[i:end] {
			texts[j] = c.Title + " " + c.Content
		}
		vecs, err := emb.Embed(ctx, texts)
		if err != nil {
			return err
		}
		for j := range chunks[i:end] {
			chunks[i+j].Embedding = vecs[j]
		}
		if err := store.UpsertChunks(ctx, chunks[i:end]); err != nil {
			return err
		}
	}
	return nil
}
