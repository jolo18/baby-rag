package memory

import (
	"math"
	"sort"
	"sync"
)

// BM25Index is an in-memory inverted index implementing Okapi BM25.
// Concurrency: lock-protected; reads are O(|query terms| * postings).
type BM25Index struct {
	mu       sync.RWMutex
	postings map[string]map[string]int // term -> docID -> tf
	docLen   map[string]int            // docID -> token count (post-normalize)
	avgDL    float64
	k1, b    float64
}

// NewBM25Index constructs a BM25 index with the standard k1=1.5, b=0.75.
func NewBM25Index() *BM25Index {
	return &BM25Index{
		postings: make(map[string]map[string]int),
		docLen:   make(map[string]int),
		k1:       1.5,
		b:        0.75,
	}
}

// AddDocument indexes a document under id. Re-adding the same id replaces it.
func (b *BM25Index) AddDocument(id, text string) {
	tokens := Tokens(text)
	b.mu.Lock()
	defer b.mu.Unlock()
	// If we already have this doc, remove its postings first.
	if _, ok := b.docLen[id]; ok {
		for term, posting := range b.postings {
			if _, ok := posting[id]; ok {
				delete(posting, id)
				if len(posting) == 0 {
					delete(b.postings, term)
				}
			}
		}
	}
	for _, t := range tokens {
		posting, ok := b.postings[t]
		if !ok {
			posting = make(map[string]int)
			b.postings[t] = posting
		}
		posting[id]++
	}
	b.docLen[id] = len(tokens)
	b.recomputeAvg()
}

func (b *BM25Index) recomputeAvg() {
	if len(b.docLen) == 0 {
		b.avgDL = 0
		return
	}
	var total int
	for _, n := range b.docLen {
		total += n
	}
	b.avgDL = float64(total) / float64(len(b.docLen))
}

// Search returns the top-k document ids for the query, ranked by BM25 score.
func (b *BM25Index) Search(query string, k int) []ScoredID {
	tokens := Tokens(query)
	if len(tokens) == 0 || k <= 0 {
		return nil
	}
	b.mu.RLock()
	defer b.mu.RUnlock()
	N := float64(len(b.docLen))
	if N == 0 {
		return nil
	}
	scores := make(map[string]float64)
	seen := make(map[string]struct{}, len(tokens))
	for _, t := range tokens {
		if _, ok := seen[t]; ok {
			continue
		}
		seen[t] = struct{}{}
		posting, ok := b.postings[t]
		if !ok {
			continue
		}
		df := float64(len(posting))
		idf := math.Log((N-df+0.5)/(df+0.5) + 1.0)
		for docID, tf := range posting {
			tff := float64(tf)
			dl := float64(b.docLen[docID])
			denom := tff + b.k1*(1.0-b.b+b.b*dl/b.avgDL)
			scores[docID] += idf * (tff * (b.k1 + 1)) / denom
		}
	}
	out := make([]ScoredID, 0, len(scores))
	for id, sc := range scores {
		out = append(out, ScoredID{ID: id, Score: sc})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score == out[j].Score {
			return out[i].ID < out[j].ID
		}
		return out[i].Score > out[j].Score
	})
	if len(out) > k {
		out = out[:k]
	}
	return out
}

// Size returns the number of indexed documents.
func (b *BM25Index) Size() int {
	b.mu.RLock()
	defer b.mu.RUnlock()
	return len(b.docLen)
}
