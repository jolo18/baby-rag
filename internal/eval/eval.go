// Package eval implements the three evaluation suites: retrieval, answer
// quality, and voice. Suites consume a JSONL dataset and produce a JSON report.
package eval

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"time"

	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/orchestrator"
)

// GoldQuestion is one row in the retrieval/answer-quality dataset.
type GoldQuestion struct {
	ID         string   `json:"id"`
	Question   string   `json:"question"`
	GoldDocIDs []string `json:"gold_doc_ids"`
	GoldAnswer string   `json:"gold_answer,omitempty"`
}

// LoadGoldQuestions reads a JSONL file.
func LoadGoldQuestions(path string) ([]GoldQuestion, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []GoldQuestion
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1<<20)
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var q GoldQuestion
		if err := json.Unmarshal(line, &q); err != nil {
			return nil, fmt.Errorf("decode: %w", err)
		}
		out = append(out, q)
	}
	return out, sc.Err()
}

// RetrievalReport summarizes retrieval performance.
type RetrievalReport struct {
	Variant     string             `json:"variant"`
	N           int                `json:"n"`
	RecallAt5   float64            `json:"recall_at_5"`
	NDCGAt10    float64            `json:"ndcg_at_10"`
	LatencyP50  float64            `json:"latency_p50_ms"`
	LatencyP95  float64            `json:"latency_p95_ms"`
	PerQuestion []QuestionResult   `json:"per_question,omitempty"`
}

// QuestionResult is per-question retrieval detail.
type QuestionResult struct {
	ID         string   `json:"id"`
	Got        []string `json:"got"`
	Hit        bool     `json:"hit"`
	NDCG       float64  `json:"ndcg"`
	LatencyMs  float64  `json:"latency_ms"`
}

// RetrievalSearcher abstracts what an eval variant does for one query.
type RetrievalSearcher interface {
	SearchIDs(ctx context.Context, query string, k int) ([]string, error)
	Variant() string
}

// BM25OnlySearcher exposes a BM25-only baseline.
type BM25OnlySearcher struct{ Idx *memory.BM25Index }

func (b *BM25OnlySearcher) Variant() string { return "bm25" }
func (b *BM25OnlySearcher) SearchIDs(_ context.Context, q string, k int) ([]string, error) {
	res := b.Idx.Search(q, k)
	out := make([]string, len(res))
	for i, r := range res {
		out[i] = r.ID
	}
	return out, nil
}

// DenseOnlySearcher uses an embedder + ChunkStore.
type DenseOnlySearcher struct {
	Embedder memory.Embedder
	Store    memory.ChunkStore
}

func (d *DenseOnlySearcher) Variant() string { return "dense" }
func (d *DenseOnlySearcher) SearchIDs(ctx context.Context, q string, k int) ([]string, error) {
	v, err := d.Embedder.Embed(ctx, []string{q})
	if err != nil || len(v) == 0 {
		return nil, err
	}
	res, err := d.Store.DenseSearch(ctx, v[0], k)
	if err != nil {
		return nil, err
	}
	out := make([]string, len(res))
	for i, r := range res {
		out[i] = r.ID
	}
	return out, nil
}

// HybridSearcherWrapper wraps memory.HybridSearcher.
type HybridSearcherWrapper struct{ HS *memory.HybridSearcher }

func (h *HybridSearcherWrapper) Variant() string { return "hybrid" }
func (h *HybridSearcherWrapper) SearchIDs(ctx context.Context, q string, k int) ([]string, error) {
	res, err := h.HS.Search(ctx, q, k)
	if err != nil {
		return nil, err
	}
	out := make([]string, len(res))
	for i, r := range res {
		out[i] = r.Chunk.ID
	}
	return out, nil
}

// RunRetrieval runs the suite for one searcher variant.
func RunRetrieval(ctx context.Context, searcher RetrievalSearcher, gold []GoldQuestion) RetrievalReport {
	r := RetrievalReport{Variant: searcher.Variant(), N: len(gold)}
	var lat []float64
	var totalRec, totalNDCG float64
	r.PerQuestion = make([]QuestionResult, 0, len(gold))
	for _, q := range gold {
		t0 := time.Now()
		got, _ := searcher.SearchIDs(ctx, q.Question, 10)
		ms := float64(time.Since(t0).Microseconds()) / 1000.0
		lat = append(lat, ms)

		hit := recallAt(got, q.GoldDocIDs, 5)
		ndcg := ndcgAt(got, q.GoldDocIDs, 10)
		if hit {
			totalRec++
		}
		totalNDCG += ndcg
		r.PerQuestion = append(r.PerQuestion, QuestionResult{ID: q.ID, Got: got, Hit: hit, NDCG: ndcg, LatencyMs: ms})
	}
	if r.N > 0 {
		r.RecallAt5 = totalRec / float64(r.N)
		r.NDCGAt10 = totalNDCG / float64(r.N)
	}
	r.LatencyP50 = percentile(lat, 0.5)
	r.LatencyP95 = percentile(lat, 0.95)
	return r
}

// recallAt returns true if any gold ID appears in got[:k].
func recallAt(got, gold []string, k int) bool {
	if k > len(got) {
		k = len(got)
	}
	set := make(map[string]struct{}, len(gold))
	for _, g := range gold {
		set[g] = struct{}{}
	}
	for i := 0; i < k; i++ {
		if _, ok := set[got[i]]; ok {
			return true
		}
	}
	return false
}

// ndcgAt computes nDCG@k with binary relevance. Gold IDs have rel=1.
func ndcgAt(got, gold []string, k int) float64 {
	if k > len(got) {
		k = len(got)
	}
	set := make(map[string]struct{}, len(gold))
	for _, g := range gold {
		set[g] = struct{}{}
	}
	var dcg float64
	for i := 0; i < k; i++ {
		if _, ok := set[got[i]]; ok {
			dcg += 1.0 / math.Log2(float64(i+2))
		}
	}
	// Ideal DCG: gold count up to k.
	idealCount := len(gold)
	if idealCount > k {
		idealCount = k
	}
	var idcg float64
	for i := 0; i < idealCount; i++ {
		idcg += 1.0 / math.Log2(float64(i+2))
	}
	if idcg == 0 {
		return 0
	}
	return dcg / idcg
}

func percentile(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	idx := int(float64(len(cp)-1) * p)
	return cp[idx]
}

// AnswerReport summarizes answer-quality runs.
type AnswerReport struct {
	N           int             `json:"n"`
	Mean        float64         `json:"mean"`
	Median      float64         `json:"median"`
	Tier1Hits   int             `json:"tier1_hits"`
	Tier23Hits  int             `json:"tier23_hits"`
	Per         []AnswerRecord  `json:"per_question,omitempty"`
}

// AnswerRecord is one answer's score components.
type AnswerRecord struct {
	ID        string  `json:"id"`
	Tier      int     `json:"tier"`
	LatencyMs int     `json:"latency_ms"`
	Answer    string  `json:"answer"`
	Score     float64 `json:"score"`
}

// AnswerScorer is a pluggable evaluator: the heuristic scorer keeps the
// suite runnable offline; the LLM judge replaces it for production runs.
type AnswerScorer interface {
	Score(q GoldQuestion, answer string) float64
}

// HeuristicScorer is a cheap baseline scorer: 1 point per gold-answer
// keyword that appears in the agent's answer.
type HeuristicScorer struct{}

func (HeuristicScorer) Score(q GoldQuestion, answer string) float64 {
	if q.GoldAnswer == "" {
		return 3.0 // neutral baseline when no gold answer is provided
	}
	goldTokens := memory.Tokens(q.GoldAnswer)
	ansTokens := map[string]struct{}{}
	for _, t := range memory.Tokens(answer) {
		ansTokens[t] = struct{}{}
	}
	if len(goldTokens) == 0 {
		return 3.0
	}
	matched := 0
	for _, t := range goldTokens {
		if _, ok := ansTokens[t]; ok {
			matched++
		}
	}
	overlap := float64(matched) / float64(len(goldTokens))
	// Map [0,1] -> [1,5].
	return 1.0 + 4.0*overlap
}

// RunAnswerQuality drives the orchestrator across the gold set.
func RunAnswerQuality(ctx context.Context, orch *orchestrator.Orchestrator, scorer AnswerScorer, gold []GoldQuestion) AnswerReport {
	r := AnswerReport{N: len(gold)}
	var scores []float64
	for _, q := range gold {
		events := make(chan orchestrator.Event, 256)
		var tr *orchestrator.TurnResult
		var err error
		done := make(chan struct{})
		go func() {
			tr, err = orch.Turn(ctx, q.Question, events)
			close(events)
			close(done)
		}()
		// Drain events.
		for range events {
		}
		<-done
		if err != nil {
			r.Per = append(r.Per, AnswerRecord{ID: q.ID, Score: 1, Answer: "ERROR: " + err.Error()})
			scores = append(scores, 1)
			continue
		}
		s := scorer.Score(q, tr.Answer)
		scores = append(scores, s)
		switch tr.Tier {
		case memory.Tier1:
			r.Tier1Hits++
		case memory.Tier23:
			r.Tier23Hits++
		}
		r.Per = append(r.Per, AnswerRecord{ID: q.ID, Tier: tr.Tier, LatencyMs: tr.LatencyMs, Answer: tr.Answer, Score: s})
	}
	if len(scores) > 0 {
		var sum float64
		for _, s := range scores {
			sum += s
		}
		r.Mean = sum / float64(len(scores))
		r.Median = percentile(scores, 0.5)
	}
	return r
}

// LLMScorer uses the LLM Gateway to grade answers via the judge prompt.
type LLMScorer struct {
	Gateway *llm.Gateway
	Model   string
}

// Score asks the model to grade and parses the JSON envelope.
func (s LLMScorer) Score(q GoldQuestion, answer string) float64 {
	if s.Gateway == nil {
		return 3.0
	}
	prompt := llm.JudgePrompt + "\n\nQUESTION: " + q.Question + "\nGOLD ANSWER: " + q.GoldAnswer + "\nAGENT ANSWER: " + answer
	req := llm.SynthesizeRequest{System: "You are a strict evaluator. Respond with valid JSON.", UserQuery: prompt, Model: s.Model}
	resp, err := s.Gateway.Synthesize(context.Background(), req)
	if err != nil || resp == nil {
		return 3.0
	}
	var parsed struct {
		Overall float64 `json:"overall"`
	}
	_ = json.Unmarshal([]byte(resp.Text), &parsed)
	if parsed.Overall == 0 {
		return 3.0
	}
	return parsed.Overall
}

// WriteJSON writes a value to w as indented JSON.
func WriteJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}
