package memory

import (
	"context"
	"errors"
	"sort"
	"sync"
)

// ChunkStore is the Tier 2 storage interface. Production: Postgres+pgvector.
// Tests/eval: InMemoryChunkStore.
type ChunkStore interface {
	UpsertChunks(ctx context.Context, chunks []*Chunk) error
	Get(ctx context.Context, id string) (*Chunk, error)
	BM25Search(ctx context.Context, query string, k int) ([]ScoredID, error)
	DenseSearch(ctx context.Context, queryVec []float32, k int) ([]ScoredID, error)
	Size(ctx context.Context) (int, error)
}

// HybridSearcher composes a ChunkStore with an Embedder and exposes a single
// Search() method that runs BM25 + dense in parallel, fuses with RRF, and
// returns the top results with chunk metadata attached.
type HybridSearcher struct {
	Store    ChunkStore
	Embedder Embedder
	K        float64 // RRF constant
	PreK     int     // candidates per branch
}

// NewHybridSearcher builds a sensible default (RRF k=60, 50 candidates each).
func NewHybridSearcher(store ChunkStore, e Embedder) *HybridSearcher {
	return &HybridSearcher{Store: store, Embedder: e, K: 60, PreK: 50}
}

// Search returns the top-N chunks for the query.
func (h *HybridSearcher) Search(ctx context.Context, query string, n int) ([]SearchResult, error) {
	if h == nil || h.Store == nil {
		return nil, errors.New("hybrid: not configured")
	}
	if n <= 0 {
		n = 5
	}

	// Issue both searches concurrently. The embedding call dominates the
	// dense path's wall-clock; BM25 is local and fast.
	type bm25R struct {
		ids []ScoredID
		err error
	}
	type denseR struct {
		ids []ScoredID
		err error
	}
	bmCh := make(chan bm25R, 1)
	dnCh := make(chan denseR, 1)

	go func() {
		ids, err := h.Store.BM25Search(ctx, query, h.PreK)
		bmCh <- bm25R{ids, err}
	}()
	go func() {
		if h.Embedder == nil {
			dnCh <- denseR{}
			return
		}
		vecs, err := h.Embedder.Embed(ctx, []string{query})
		if err != nil || len(vecs) == 0 {
			dnCh <- denseR{nil, err}
			return
		}
		ids, err := h.Store.DenseSearch(ctx, vecs[0], h.PreK)
		dnCh <- denseR{ids, err}
	}()

	bm := <-bmCh
	dn := <-dnCh
	if bm.err != nil {
		return nil, bm.err
	}
	if dn.err != nil {
		return nil, dn.err
	}

	bmList := idsOnly(bm.ids)
	dnList := idsOnly(dn.ids)
	bmRank := rankMap(bmList)
	dnRank := rankMap(dnList)

	fused := RRFScored(h.K, bmList, dnList)
	if len(fused) > n {
		fused = fused[:n]
	}

	out := make([]SearchResult, 0, len(fused))
	for _, sc := range fused {
		c, err := h.Store.Get(ctx, sc.ID)
		if err != nil {
			return nil, err
		}
		if c == nil {
			continue
		}
		r := SearchResult{Chunk: c, Score: sc.Score}
		if rk, ok := bmRank[sc.ID]; ok {
			r.BM25Rank = rk
		}
		if rk, ok := dnRank[sc.ID]; ok {
			r.DenseRank = rk
		}
		out = append(out, r)
	}
	return out, nil
}

func idsOnly(ss []ScoredID) []string {
	out := make([]string, len(ss))
	for i, s := range ss {
		out[i] = s.ID
	}
	return out
}

func rankMap(ids []string) map[string]int {
	m := make(map[string]int, len(ids))
	for i, id := range ids {
		m[id] = i + 1
	}
	return m
}

// InMemoryChunkStore stores chunks in a map and uses a BM25Index plus a
// linear-scan dense search. Fine for tens of thousands of chunks.
type InMemoryChunkStore struct {
	mu     sync.RWMutex
	chunks map[string]*Chunk
	bm25   *BM25Index
}

// NewInMemoryChunkStore builds an empty store.
func NewInMemoryChunkStore() *InMemoryChunkStore {
	return &InMemoryChunkStore{
		chunks: make(map[string]*Chunk),
		bm25:   NewBM25Index(),
	}
}

func (m *InMemoryChunkStore) UpsertChunks(_ context.Context, chunks []*Chunk) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, c := range chunks {
		if c == nil || c.ID == "" {
			continue
		}
		// Defensive copy of the fields we control; embeddings can be large.
		cp := *c
		cp.SectionPath = append([]string(nil), c.SectionPath...)
		cp.Embedding = append([]float32(nil), c.Embedding...)
		m.chunks[c.ID] = &cp
		m.bm25.AddDocument(c.ID, c.Title+" "+c.Content)
	}
	return nil
}

func (m *InMemoryChunkStore) Get(_ context.Context, id string) (*Chunk, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	c, ok := m.chunks[id]
	if !ok {
		return nil, nil
	}
	cp := *c
	return &cp, nil
}

func (m *InMemoryChunkStore) BM25Search(_ context.Context, query string, k int) ([]ScoredID, error) {
	return m.bm25.Search(query, k), nil
}

func (m *InMemoryChunkStore) DenseSearch(_ context.Context, qvec []float32, k int) ([]ScoredID, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if len(qvec) == 0 {
		return nil, nil
	}
	out := make([]ScoredID, 0, len(m.chunks))
	for id, c := range m.chunks {
		if len(c.Embedding) == 0 {
			continue
		}
		out = append(out, ScoredID{ID: id, Score: float64(CosineSimilarity(qvec, c.Embedding))})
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
	return out, nil
}

func (m *InMemoryChunkStore) Size(_ context.Context) (int, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.chunks), nil
}
