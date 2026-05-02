# StackEcho

A voice support engineer for Stripe developers. Phone-callable, browser-callable,
sub-1s latency, with a three-tier memory system inspired by DeepSeek V4's
Engram.

This repository is the implementation of the technical spec in `SPEC.md`.

## Architecture

```
                                    ┌───────────────┐
                                    │ Memory Router │
                                    └───┬───┬───┬───┘
                                        │   │   │
                                        ▼   ▼   ▼
                                Tier 1   Tier 2   Tier 3
                                Engram   Hybrid   LLM
                                Redis    pgvector Anthropic
```

Every turn first attempts a deterministic O(1) Engram lookup. Misses fall
through to BM25 + dense retrieval fused via RRF, then LLM synthesis through
the LLM Gateway. The router records hit-rate so we can measure conformance
to DeepSeek's Sparsity Allocation Law (target Tier‑1 rate ≥ 25%).

## Layout

```
cmd/                 service binaries
  ask/               text REPL for the full stack
  ingest/            JSONL + markdown -> in-memory index
  eval/              retrieval + answer-quality suites
  server/            web UI + WebSocket Voice Gateway + /api/ask
internal/
  memory/            Engram, BM25, hybrid retrieval, router
  llm/               Provider interface + Anthropic + stub + tools + prompts
  voice/             STT/TTS/VAD interfaces, Deepgram, Cartesia, mulaw, VAD
  voicegw/           WebSocket Voice Gateway (browser ↔ orchestrator)
  orchestrator/      per-call state machine: route → LLM → TTS → history
  chunker/           code-block-aware Markdown chunker
  storage/           JSONL loaders for corpus/FAQ/gold-set
  config/            env-var configuration
  telemetry/         slog + lightweight tracing
  eval/              eval suites (retrieval/answers + scorers)
eval/datasets/       gold questions, FAQ seed, corpus
web/public/          static frontend (HTML/CSS/JS, memory panel)
```

## Quick start

```bash
# 1. unit tests (no external deps; Redis tests skip if not reachable)
make test

# 2. benchmarks (engram lookup, hybrid retrieval, orchestrator end-to-end)
make bench

# 3. retrieval + answer-quality eval against eval/datasets/gold_questions.jsonl
make eval

# 4. text REPL — ask questions, see tier decisions + traces inline
make ask
# or one-off:
go run ./cmd/ask -q "What's the test card number?"

# 5. web UI + voice gateway on http://127.0.0.1:8080
make server
```

The default configuration uses a stub LLM provider (`StubProvider`) and a
script-driven STT, so the whole system runs with no API keys. To enable the
production providers, set:

```bash
export ANTHROPIC_API_KEY=...
export DEEPGRAM_API_KEY=...
export CARTESIA_API_KEY=...
export CARTESIA_VOICE_ID=...
export STACKECHO_STUB_LLM=0
export STACKECHO_STUB_VOICE=0
```

Redis is optional for the in-memory eval/REPL paths. To use the durable
Tier‑1 store (production), point `REDIS_ADDR` at a running Redis instance and
swap `memory.NewRedisEngramStore(...)` for the in-memory store in
`cmd/server` or `cmd/ask`.

## Eval results (local dataset, hash embedder)

Eval is reproducible via `make eval`:

```
[retrieval bm25    ] N=12 recall@5=1.000 nDCG@10=1.000 p50=0.00ms p95=0.01ms
[retrieval dense   ] N=12 recall@5=1.000 nDCG@10=0.866 p50=0.00ms p95=0.01ms
[retrieval hybrid  ] N=12 recall@5=1.000 nDCG@10=0.969 p50=0.03ms p95=0.07ms
[answers] N=12 mean=3.18 median=3.00 tier1=5 tier23=7
[router] tier1_rate=0.42 (target ≥0.25)  tier1=5 tier23=7 tier3=0
```

Production runs swap `memory.HashEmbedder` for `voyage-3-lite` in
`cmd/eval/main.go` (see `internal/llm` for the provider abstraction; a Voyage
adapter follows the same `Embedder` shape).

## Benchmarks (Linux, 1 vCPU)

```
BenchmarkEngramLookup_Hit      592 ns/op     384 B/op    6 allocs
BenchmarkEngramLookup_Miss   1,213 ns/op     464 B/op    7 allocs
BenchmarkBM25_Search_1k    338,810 ns/op
BenchmarkHybridSearch_100   85,687 ns/op
BenchmarkRRF                 9,049 ns/op
BenchmarkRouter_Tier1Path    2,739 ns/op
BenchmarkTurn_Tier1          9,133 ns/op
BenchmarkTurn_Tier23(stub)  37,650 ns/op
BenchmarkClauseStreamer      5,162 ns/op
```

The Tier‑1 path (Engram lookup → router → orchestrator → TTS dispatch) is
under 10µs. The voice latency budget (spec section 14) is dominated by STT
finalization and LLM TTFT, both bounded by external services.

## Telemetry

The `internal/telemetry` package supplies slog-style structured logging plus
a self-contained span tracer. Spans for every router decision, engram
lookup, retrieval call, and LLM round-trip are emitted to stderr as JSON
lines (one per span) with trace/span/parent ids — pipe to `jq` or to a
sink of your choice (Langfuse, Tempo, Honeycomb).

```
{"trace":"…","span":"…","parent":"…","name":"engram.Lookup","ms":0.007,"status":"ok"}
{"trace":"…","span":"…","parent":"…","name":"router.Route","ms":0.046,"status":"ok"}
{"trace":"…","span":"…","parent":"0000…","name":"orchestrator.Turn","ms":0.088,"status":"ok"}
```

## Voice gateway protocol

Browser ↔ server messages over `/ws` follow spec section 8: a `hello`
handshake then PCM 16kHz binary audio frames; server replies with JSON
control envelopes (`tier_decision`, `retrieved_chunks`, `text_delta`,
`speech_done`) and binary PCM audio out.

## What's stubbed

External SaaS clients are wired but pluggable:

- **Anthropic**: `internal/llm/anthropic.go` (real HTTP client, prompt-cached system + profile blocks; tested against an `httptest.Server`).
- **Deepgram**: `internal/voice/deepgram.go` (real WebSocket client).
- **Cartesia**: `internal/voice/cartesia.go` (real WebSocket client).
- **Voyage embeddings**: pluggable via `memory.Embedder`. Default `HashEmbedder` is a deterministic 256-dim FNV/log-TF embedder for offline eval; for production, drop in a Voyage HTTP client behind the same interface.
- **Twilio Media Streams**: not wired in this drop. The Voice Gateway accepts WebSocket frames at 16kHz PCM directly. Twilio support is a thin adapter (`mulaw → pcm16k → audioIn`) on top of the existing pipeline; `internal/voice/audio.go` already has `MulawDecode` / `Resample` helpers.
- **Postgres + pgvector**: the `ChunkStore` interface is the seam; `InMemoryChunkStore` ships and a pgvector adapter follows the same shape (one production implementation away).
