// Command ask is a text-mode REPL for the StackEcho memory + LLM stack.
// It loads the corpus and FAQ seed, builds the full router, and runs queries
// either from stdin (interactive) or from -q on the command line.
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"time"

	"github.com/jolo18/baby-rag/internal/config"
	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/orchestrator"
	"github.com/jolo18/baby-rag/internal/storage"
	"github.com/jolo18/baby-rag/internal/telemetry"
	"github.com/jolo18/baby-rag/internal/voice"
)

func main() {
	var query, callerID, convoID string
	flag.StringVar(&query, "q", "", "single query; omit for interactive mode")
	flag.StringVar(&callerID, "caller", "anon", "caller id")
	flag.StringVar(&convoID, "convo", "", "conversation id (default: timestamp)")
	flag.Parse()

	cfg := config.Load()
	if convoID == "" {
		convoID = fmt.Sprintf("conv-%d", time.Now().Unix())
	}

	logger := telemetry.NewLogger(os.Stderr, slog.LevelInfo)
	tracer := telemetry.NewTracer(telemetry.NewStdoutSink(os.Stderr), logger)

	// Load data.
	corpus, err := storage.LoadCorpus(cfg.CorpusPath)
	if err != nil {
		fail(logger, "load corpus", err)
	}
	faqs, err := storage.LoadFAQs(cfg.FAQSeed)
	if err != nil {
		fail(logger, "load faqs", err)
	}
	logger.Info("loaded data", "chunks", len(corpus), "faqs", len(faqs))

	// Build memory layer.
	emb := memory.NewHashEmbedder(256)
	chunks := memory.NewInMemoryChunkStore()
	if err := storage.EmbedAndUpsert(context.Background(), chunks, emb, corpus); err != nil {
		fail(logger, "embed corpus", err)
	}
	hs := memory.NewHybridSearcher(chunks, emb)

	estore := memory.NewMemoryEngramStore()
	for _, e := range faqs {
		_ = estore.PutEntry(context.Background(), e)
	}
	eng := memory.NewEngram(estore)
	router := memory.NewRouter(eng, hs, nil, tracer)

	// LLM Gateway: Anthropic if key set, otherwise stub.
	var provider llm.Provider = llm.NewStubProvider()
	if cfg.AnthropicKey != "" && !cfg.UseStubLLM {
		provider = llm.NewAnthropicProvider(cfg.AnthropicKey)
		logger.Info("using anthropic provider")
	} else {
		logger.Info("using stub LLM provider (set ANTHROPIC_API_KEY and STACKECHO_STUB_LLM=0 for live)")
	}
	gateway := llm.NewGateway(provider, tracer)

	hist := orchestrator.NewMemoryHistoryStore()
	orch := orchestrator.NewOrchestrator(router, gateway, voice.NewStubTTS(), hist, tracer, slogAdapter{logger})
	orch.CallerID = callerID
	orch.ConvoID = convoID

	if query != "" {
		runQuery(orch, router, query)
		return
	}
	runREPL(orch, router)
}

func runREPL(o *orchestrator.Orchestrator, r *memory.Router) {
	fmt.Println("StackEcho text REPL (type 'exit' to quit, 'stats' for tier counters)")
	scan := bufio.NewScanner(os.Stdin)
	for {
		fmt.Print("> ")
		if !scan.Scan() {
			return
		}
		q := strings.TrimSpace(scan.Text())
		if q == "" {
			continue
		}
		switch q {
		case "exit", "quit":
			return
		case "stats":
			st := r.Stats()
			fmt.Printf("tier1=%d tier23=%d tier3only=%d hit_rate=%.2f\n",
				st.Tier1, st.Tier23, st.Tier3Only, st.Tier1HitRate)
			continue
		}
		runQuery(o, r, q)
	}
}

func runQuery(o *orchestrator.Orchestrator, r *memory.Router, q string) {
	t0 := time.Now()
	events := make(chan orchestrator.Event, 256)
	resCh := make(chan *orchestrator.TurnResult, 1)
	errCh := make(chan error, 1)
	go func() {
		res, err := o.Turn(context.Background(), q, events)
		close(events)
		resCh <- res
		errCh <- err
	}()
	for ev := range events {
		switch ev.Type {
		case orchestrator.EventTierDecision:
			fmt.Printf("[tier %d %s] %dms\n", ev.Tier, ev.TierLabel, ev.LatencyMs)
		case orchestrator.EventRetrievedChunks:
			for _, c := range ev.Chunks {
				fmt.Printf("  chunk %s: %s (%s)\n", c.Chunk.ID, c.Chunk.Title, strings.Join(c.Chunk.SectionPath, " > "))
			}
		case orchestrator.EventTextDelta:
			fmt.Print(ev.Text)
		}
	}
	res := <-resCh
	err := <-errCh
	if err != nil {
		fmt.Fprintf(os.Stderr, "\nERROR: %v\n", err)
		return
	}
	if res.Tier == memory.Tier1 {
		fmt.Println(res.Answer)
	} else {
		fmt.Println()
	}
	fmt.Printf("[total %dms tokens_in=%d tokens_out=%d cache_read=%d]\n",
		time.Since(t0).Milliseconds(), res.TokensIn, res.TokensOut, res.CacheRead)
}

func fail(logger *slog.Logger, msg string, err error) {
	logger.Error(msg, "err", err)
	os.Exit(1)
}

type slogAdapter struct{ l *slog.Logger }

func (s slogAdapter) Info(msg string, args ...any)  { s.l.Info(msg, args...) }
func (s slogAdapter) Warn(msg string, args ...any)  { s.l.Warn(msg, args...) }
func (s slogAdapter) Error(msg string, args ...any) { s.l.Error(msg, args...) }
