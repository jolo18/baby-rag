// Command ingest builds a search index from a corpus.jsonl and (optionally)
// from raw markdown files via the chunker. It exists primarily so the eval
// pipeline can reproduce a corpus index from source.
package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"

	"github.com/jolo18/baby-rag/internal/chunker"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/storage"
	"github.com/jolo18/baby-rag/internal/telemetry"
)

func main() {
	var corpusPath, mdDir, faqPath string
	var dryRun bool
	flag.StringVar(&corpusPath, "corpus", "eval/datasets/corpus.jsonl", "JSONL of pre-built chunks")
	flag.StringVar(&mdDir, "md", "", "directory of .md files to chunk (optional)")
	flag.StringVar(&faqPath, "faq", "eval/datasets/faq_seed.jsonl", "FAQ JSONL")
	flag.BoolVar(&dryRun, "dry-run", false, "report counts without persisting (no Redis or Postgres yet)")
	flag.Parse()

	logger := telemetry.NewLogger(os.Stderr, slog.LevelInfo)
	emb := memory.NewHashEmbedder(256)
	store := memory.NewInMemoryChunkStore()
	estore := memory.NewMemoryEngramStore()

	// JSONL corpus.
	if corpus, err := storage.LoadCorpus(corpusPath); err == nil {
		if err := storage.EmbedAndUpsert(context.Background(), store, emb, corpus); err != nil {
			logger.Error("upsert", "err", err)
			os.Exit(1)
		}
		logger.Info("loaded jsonl corpus", "count", len(corpus))
	} else {
		logger.Warn("corpus jsonl unavailable", "path", corpusPath, "err", err)
	}

	// Markdown directory.
	if mdDir != "" {
		md, err := loadMarkdown(mdDir, emb, store)
		if err != nil {
			logger.Error("md ingest", "err", err)
			os.Exit(1)
		}
		logger.Info("ingested markdown", "files", md.Files, "chunks", md.Chunks)
	}

	// FAQs.
	if faqs, err := storage.LoadFAQs(faqPath); err == nil {
		for _, e := range faqs {
			_ = estore.PutEntry(context.Background(), e)
		}
		logger.Info("loaded faqs", "count", len(faqs))
	}

	if dryRun {
		fmt.Printf("dry-run: %d chunks, %d faqs\n", mustSize(store), estore.Size())
		return
	}
	fmt.Printf("OK: %d chunks indexed, %d faq entries\n", mustSize(store), estore.Size())
}

func mustSize(s memory.ChunkStore) int {
	n, _ := s.Size(context.Background())
	return n
}

type mdResult struct {
	Files  int
	Chunks int
}

func loadMarkdown(dir string, emb memory.Embedder, store memory.ChunkStore) (mdResult, error) {
	var res mdResult
	err := filepath.Walk(dir, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if info.IsDir() {
			return nil
		}
		if !strings.HasSuffix(strings.ToLower(path), ".md") {
			return nil
		}
		body, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		id := strings.TrimSuffix(filepath.Base(path), ".md")
		chunks := chunker.Chunk(string(body), "file://"+path, id, chunker.DefaultOptions())
		if err := storage.EmbedAndUpsert(context.Background(), store, emb, chunks); err != nil {
			return err
		}
		res.Files++
		res.Chunks += len(chunks)
		return nil
	})
	return res, err
}
