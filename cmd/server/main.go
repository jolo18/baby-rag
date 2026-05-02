// Command server is the all-in-one StackEcho process: it serves the web
// frontend, the WebSocket Voice Gateway, and an HTTP /ask endpoint for
// text-mode debugging. Backed by the same memory + LLM stack as cmd/ask.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/jolo18/baby-rag/internal/config"
	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/orchestrator"
	"github.com/jolo18/baby-rag/internal/storage"
	"github.com/jolo18/baby-rag/internal/telemetry"
	"github.com/jolo18/baby-rag/internal/voice"
	"github.com/jolo18/baby-rag/internal/voicegw"
)

func main() {
	var listen, webDir string
	flag.StringVar(&listen, "listen", "", "override HTTP_LISTEN")
	flag.StringVar(&webDir, "web", "web/public", "static web directory")
	flag.Parse()

	cfg := config.Load()
	if listen != "" {
		cfg.HTTPListen = listen
	}
	logger := telemetry.NewLogger(os.Stderr, slog.LevelInfo)
	tracer := telemetry.NewTracer(telemetry.NewStdoutSink(os.Stderr), logger)

	corpus, err := storage.LoadCorpus(cfg.CorpusPath)
	if err != nil {
		logger.Error("load corpus", "err", err)
		os.Exit(1)
	}
	faqs, _ := storage.LoadFAQs(cfg.FAQSeed)

	emb := memory.NewHashEmbedder(256)
	store := memory.NewInMemoryChunkStore()
	_ = storage.EmbedAndUpsert(context.Background(), store, emb, corpus)
	hs := memory.NewHybridSearcher(store, emb)

	estore := memory.NewMemoryEngramStore()
	for _, e := range faqs {
		_ = estore.PutEntry(context.Background(), e)
	}
	eng := memory.NewEngram(estore)
	router := memory.NewRouter(eng, hs, nil, tracer)

	var provider llm.Provider = llm.NewStubProvider()
	if cfg.AnthropicKey != "" && !cfg.UseStubLLM {
		provider = llm.NewAnthropicProvider(cfg.AnthropicKey)
	}
	gateway := llm.NewGateway(provider, tracer)

	// Per-conversation history. We share one in-memory store across calls.
	hist := orchestrator.NewMemoryHistoryStore()

	var sttProvider voice.STT
	var ttsProvider voice.TTS = voice.NewStubTTS()
	if cfg.UseStubVoice || cfg.DeepgramKey == "" {
		sttProvider = &voice.StubSTT{Script: []voice.ScriptedTranscript{}}
	} else {
		sttProvider = voice.NewDeepgramSTT(cfg.DeepgramKey)
	}
	if !cfg.UseStubVoice && cfg.CartesiaKey != "" && cfg.CartesiaVoice != "" {
		ttsProvider = voice.NewCartesiaTTS(cfg.CartesiaKey, cfg.CartesiaVoice)
	}

	orchFactory := func(callerID, convoID string) *orchestrator.Orchestrator {
		o := orchestrator.NewOrchestrator(router, gateway, ttsProvider, hist, tracer, slogAdapter{logger})
		o.CallerID = callerID
		o.ConvoID = convoID
		return o
	}

	gw := voicegw.NewGateway(voicegw.GatewayConfig{
		STT:                 sttProvider,
		TTS:                 ttsProvider,
		Tracer:              tracer,
		Logger:              slogAdapter{logger},
		OrchestratorFactory: orchFactory,
	})

	mux := http.NewServeMux()
	mux.Handle("/ws", gw.Handler())
	mux.HandleFunc("/api/ask", askHandler(router, gateway, hist, ttsProvider, tracer, logger))
	mux.HandleFunc("/api/stats", statsHandler(router))
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) { fmt.Fprintln(w, "ok") })

	if abs, err := filepath.Abs(webDir); err == nil {
		if _, err := os.Stat(abs); err == nil {
			mux.Handle("/", http.FileServer(http.Dir(abs)))
			logger.Info("serving static", "dir", abs)
		}
	}

	server := &http.Server{Addr: cfg.HTTPListen, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	logger.Info("listening", "addr", cfg.HTTPListen, "stub_llm", cfg.UseStubLLM, "stub_voice", cfg.UseStubVoice)
	if err := server.ListenAndServe(); err != nil {
		logger.Error("server", "err", err)
		os.Exit(1)
	}
}

// askHandler exposes the orchestrator over a simple JSON HTTP endpoint:
// POST /api/ask {query, caller_id, conversation_id} -> JSON answer + tier.
func askHandler(r *memory.Router, g *llm.Gateway, hist orchestrator.HistoryStore, t voice.TTS, tr *telemetry.Tracer, log *slog.Logger) http.HandlerFunc {
	var mu sync.Mutex
	return func(w http.ResponseWriter, req *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		if req.Method != http.MethodPost {
			http.Error(w, "POST", http.StatusMethodNotAllowed)
			return
		}
		var body struct {
			Query          string `json:"query"`
			CallerID       string `json:"caller_id"`
			ConversationID string `json:"conversation_id"`
		}
		if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
			http.Error(w, "bad json", http.StatusBadRequest)
			return
		}
		if body.CallerID == "" {
			body.CallerID = "anon"
		}
		if body.ConversationID == "" {
			body.ConversationID = fmt.Sprintf("conv-%d", time.Now().Unix())
		}

		o := orchestrator.NewOrchestrator(r, g, t, hist, tr, slogAdapter{log})
		o.CallerID = body.CallerID
		o.ConvoID = body.ConversationID
		events := make(chan orchestrator.Event, 256)
		var chunks []map[string]any
		go func() {
			for ev := range events {
				switch ev.Type {
				case orchestrator.EventRetrievedChunks:
					for _, c := range ev.Chunks {
						chunks = append(chunks, map[string]any{
							"id":           c.Chunk.ID,
							"title":        c.Chunk.Title,
							"section_path": c.Chunk.SectionPath,
						})
					}
				}
			}
		}()
		res, err := o.Turn(req.Context(), body.Query, events)
		close(events)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"answer":      res.Answer,
			"tier":        res.Tier,
			"tier_label":  res.TierLabel,
			"latency_ms":  res.LatencyMs,
			"tokens_in":   res.TokensIn,
			"tokens_out":  res.TokensOut,
			"cache_read":  res.CacheRead,
			"chunks":      chunks,
			"chunks_used": res.ChunksUsed,
			"router_stats": r.Stats(),
		})
	}
}

func statsHandler(r *memory.Router) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(r.Stats())
	}
}

type slogAdapter struct{ l *slog.Logger }

func (s slogAdapter) Info(msg string, args ...any)  { s.l.Info(msg, args...) }
func (s slogAdapter) Warn(msg string, args ...any)  { s.l.Warn(msg, args...) }
func (s slogAdapter) Error(msg string, args ...any) { s.l.Error(msg, args...) }
