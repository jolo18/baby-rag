// Command eval runs the retrieval + answer-quality suites and writes a
// JSON report. It is the single entrypoint exercised by `make eval`.
package main

import (
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"time"

	"github.com/jolo18/baby-rag/internal/config"
	"github.com/jolo18/baby-rag/internal/eval"
	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/orchestrator"
	"github.com/jolo18/baby-rag/internal/storage"
	"github.com/jolo18/baby-rag/internal/telemetry"
	"github.com/jolo18/baby-rag/internal/voice"
)

func main() {
	var suite, outDir string
	flag.StringVar(&suite, "suite", "all", "retrieval|answers|all")
	flag.StringVar(&outDir, "out", "eval/reports", "output directory")
	flag.Parse()

	cfg := config.Load()
	logger := telemetry.NewLogger(os.Stderr, slog.LevelInfo)
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		logger.Error("mkdir", "err", err)
		os.Exit(1)
	}

	gold, err := eval.LoadGoldQuestions(cfg.GoldQuestions)
	if err != nil {
		logger.Error("load gold", "err", err)
		os.Exit(1)
	}
	corpus, err := storage.LoadCorpus(cfg.CorpusPath)
	if err != nil {
		logger.Error("load corpus", "err", err)
		os.Exit(1)
	}
	faqs, _ := storage.LoadFAQs(cfg.FAQSeed)

	emb := memory.NewHashEmbedder(256)
	store := memory.NewInMemoryChunkStore()
	if err := storage.EmbedAndUpsert(context.Background(), store, emb, corpus); err != nil {
		logger.Error("upsert", "err", err)
		os.Exit(1)
	}
	hs := memory.NewHybridSearcher(store, emb)

	ts := time.Now().Format("20060102-150405")
	if suite == "retrieval" || suite == "all" {
		bm := memory.NewBM25Index()
		for _, c := range corpus {
			bm.AddDocument(c.ID, c.Title+" "+c.Content)
		}
		variants := []eval.RetrievalSearcher{
			&eval.BM25OnlySearcher{Idx: bm},
			&eval.DenseOnlySearcher{Embedder: emb, Store: store},
			&eval.HybridSearcherWrapper{HS: hs},
		}
		all := map[string]eval.RetrievalReport{}
		for _, v := range variants {
			rep := eval.RunRetrieval(context.Background(), v, gold)
			rep.PerQuestion = nil // keep aggregate report compact
			all[v.Variant()] = rep
			fmt.Printf("[retrieval %-8s] N=%d recall@5=%.3f nDCG@10=%.3f p50=%.2fms p95=%.2fms\n",
				v.Variant(), rep.N, rep.RecallAt5, rep.NDCGAt10, rep.LatencyP50, rep.LatencyP95)
		}
		path := filepath.Join(outDir, "retrieval-"+ts+".json")
		f, _ := os.Create(path)
		_ = eval.WriteJSON(f, all)
		f.Close()
		fmt.Printf("wrote %s\n", path)
	}

	if suite == "answers" || suite == "all" {
		// Build full orchestrator with stub provider.
		estore := memory.NewMemoryEngramStore()
		for _, e := range faqs {
			_ = estore.PutEntry(context.Background(), e)
		}
		eng := memory.NewEngram(estore)
		router := memory.NewRouter(eng, hs, nil, nil)

		var provider llm.Provider = llm.NewStubProvider()
		if cfg.AnthropicKey != "" && !cfg.UseStubLLM {
			provider = llm.NewAnthropicProvider(cfg.AnthropicKey)
		}
		gateway := llm.NewGateway(provider, nil)
		hist := orchestrator.NewMemoryHistoryStore()
		orch := orchestrator.NewOrchestrator(router, gateway, voice.NewStubTTS(), hist, nil, nil)
		orch.CallerID = "eval"
		orch.ConvoID = "eval-" + ts

		rep := eval.RunAnswerQuality(context.Background(), orch, eval.HeuristicScorer{}, gold)
		fmt.Printf("[answers] N=%d mean=%.2f median=%.2f tier1=%d tier23=%d\n",
			rep.N, rep.Mean, rep.Median, rep.Tier1Hits, rep.Tier23Hits)

		st := router.Stats()
		fmt.Printf("[router] tier1_rate=%.2f (target ≥0.25)  tier1=%d tier23=%d tier3=%d\n",
			st.Tier1HitRate, st.Tier1, st.Tier23, st.Tier3Only)

		path := filepath.Join(outDir, "answers-"+ts+".json")
		f, _ := os.Create(path)
		_ = eval.WriteJSON(f, struct {
			Report eval.AnswerReport      `json:"report"`
			Stats  memory.RouterStats     `json:"router_stats"`
		}{Report: rep, Stats: st})
		f.Close()
		fmt.Printf("wrote %s\n", path)
	}
}
