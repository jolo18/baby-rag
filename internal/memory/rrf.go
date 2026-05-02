package memory

import "sort"

// RRF (Reciprocal Rank Fusion) merges ranked lists into a single ranking.
// k is the standard hyperparameter (k=60 is a sound default).
//
// Inputs: lists of chunk IDs in rank order (best first).
// Output: chunk IDs ordered by descending fused score.
func RRF(k float64, lists ...[]string) []string {
	scores := make(map[string]float64)
	for _, list := range lists {
		for rank, id := range list {
			scores[id] += 1.0 / (k + float64(rank+1))
		}
	}
	type pair struct {
		id    string
		score float64
	}
	pairs := make([]pair, 0, len(scores))
	for id, sc := range scores {
		pairs = append(pairs, pair{id, sc})
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].score == pairs[j].score {
			return pairs[i].id < pairs[j].id
		}
		return pairs[i].score > pairs[j].score
	})
	out := make([]string, len(pairs))
	for i, p := range pairs {
		out[i] = p.id
	}
	return out
}

// RRFScored is like RRF but also returns the per-id score.
func RRFScored(k float64, lists ...[]string) []ScoredID {
	scores := make(map[string]float64)
	for _, list := range lists {
		for rank, id := range list {
			scores[id] += 1.0 / (k + float64(rank+1))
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
	return out
}

// ScoredID is a (id, score) pair.
type ScoredID struct {
	ID    string
	Score float64
}
