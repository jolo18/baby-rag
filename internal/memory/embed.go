package memory

import (
	"context"
	"hash/fnv"
	"math"
)

// Embedder produces dense vectors for text. Implementations:
//   - HashEmbedder (deterministic, no external calls; for tests + offline eval)
//   - VoyageEmbedder (production; in internal/llm/voyage.go)
type Embedder interface {
	Embed(ctx context.Context, texts []string) ([][]float32, error)
	Dim() int
}

// HashEmbedder maps tokens to dimensions via a 64-bit hash modulo Dim, sums
// the weighted columns and L2-normalizes. Deterministic and fast (~µs per
// chunk). Quality is much lower than a real embedding model but it is enough
// to exercise hybrid retrieval, RRF, and the eval harness without hitting an
// external API.
type HashEmbedder struct {
	D int
}

// NewHashEmbedder defaults to 256 dims if d <= 0.
func NewHashEmbedder(d int) *HashEmbedder {
	if d <= 0 {
		d = 256
	}
	return &HashEmbedder{D: d}
}

func (h *HashEmbedder) Dim() int { return h.D }

func (h *HashEmbedder) Embed(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, text := range texts {
		v := make([]float32, h.D)
		toks := Tokens(text)
		// Sub-linear TF dampening: log(1+tf) per dimension.
		tf := make(map[uint32]float32, len(toks))
		for _, tok := range toks {
			h32 := fnv.New32a()
			h32.Write([]byte(tok))
			idx := h32.Sum32() % uint32(h.D)
			tf[idx]++
		}
		for idx, n := range tf {
			v[idx] = float32(math.Log1p(float64(n)))
		}
		l2Normalize(v)
		out[i] = v
	}
	return out, nil
}

// CosineSimilarity returns the dot product of L2-normalized vectors a and b.
// Inputs are expected to be normalized; if not, this becomes uncosine'd dot.
func CosineSimilarity(a, b []float32) float32 {
	if len(a) != len(b) {
		return 0
	}
	var sum float32
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

func l2Normalize(v []float32) {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return
	}
	inv := float32(1.0 / math.Sqrt(sum))
	for i := range v {
		v[i] *= inv
	}
}
