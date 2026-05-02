package memory

import (
	"context"
	"errors"
	"sort"
	"strings"
)

// MatchThreshold is the minimum normalized score for Tier 1 to claim a hit.
// Below this, the lookup falls through to Tier 2. Tuned in eval; see
// docs/spec section 4.
const MatchThreshold = 0.6

// EngramStore is the storage interface for Tier 1. Implementations: Redis,
// in-memory (testing).
type EngramStore interface {
	// LoadEntry returns the entry for an id (nil, nil when not found).
	LoadEntry(ctx context.Context, id string) (*FAQEntry, error)
	// LookupExact returns the entry id matching the canonical hash (or "" if none).
	LookupExact(ctx context.Context, hash string) (string, error)
	// KeywordEntries returns ids associated with a keyword.
	KeywordEntries(ctx context.Context, keyword string) ([]string, error)
	// AllEntryIDs is used at startup or for full scan in tests.
	AllEntryIDs(ctx context.Context) ([]string, error)
	// PutEntry installs (or replaces) an entry.
	PutEntry(ctx context.Context, e *FAQEntry) error
}

// Engram is the Tier 1 lookup engine. Pure logic; no I/O beyond Store calls.
type Engram struct {
	Store     EngramStore
	Threshold float64
}

// NewEngram builds an Engram with sensible defaults.
func NewEngram(s EngramStore) *Engram {
	return &Engram{Store: s, Threshold: MatchThreshold}
}

// Lookup attempts to satisfy the query from cache. Returns hit==nil for miss.
func (e *Engram) Lookup(ctx context.Context, query string) (*EngramHit, error) {
	if e == nil || e.Store == nil {
		return nil, errors.New("engram: not configured")
	}
	if strings.TrimSpace(query) == "" {
		return nil, nil
	}

	// Step 1: exact hash hit.
	if id, err := e.Store.LookupExact(ctx, HashQuery(query)); err != nil {
		return nil, err
	} else if id != "" {
		entry, err := e.Store.LoadEntry(ctx, id)
		if err != nil || entry == nil {
			return nil, err
		}
		return &EngramHit{Entry: entry, Score: 1.0}, nil
	}

	// Step 2: keyword-set candidate gathering.
	tokens := Tokens(query)
	if len(tokens) == 0 {
		return nil, nil
	}

	// Per-token candidate sets. Track size for the intersection/union heuristic.
	sets := make([]map[string]struct{}, 0, len(tokens))
	smallestSize := -1
	for _, tok := range tokens {
		ids, err := e.Store.KeywordEntries(ctx, tok)
		if err != nil {
			return nil, err
		}
		if len(ids) == 0 {
			continue
		}
		s := make(map[string]struct{}, len(ids))
		for _, id := range ids {
			s[id] = struct{}{}
		}
		sets = append(sets, s)
		if smallestSize == -1 || len(ids) < smallestSize {
			smallestSize = len(ids)
		}
	}
	if len(sets) == 0 {
		return nil, nil
	}

	// Heuristic from spec section 4: intersect when any set is small (< 5),
	// otherwise union.
	candidates := mergeSets(sets, smallestSize < 5)

	// Score each candidate against the normalized query.
	normQuery := Normalize(query)
	queryTokens := strings.Fields(normQuery)
	queryTokenSet := make(map[string]struct{}, len(queryTokens))
	for _, t := range queryTokens {
		queryTokenSet[t] = struct{}{}
	}

	var best *EngramHit
	for id := range candidates {
		entry, err := e.Store.LoadEntry(ctx, id)
		if err != nil {
			return nil, err
		}
		if entry == nil {
			continue
		}
		score := scoreEntry(normQuery, queryTokenSet, entry)
		if score >= e.Threshold && (best == nil || score > best.Score) {
			best = &EngramHit{Entry: entry, Score: score}
		}
	}
	return best, nil
}

func mergeSets(sets []map[string]struct{}, intersect bool) map[string]struct{} {
	if len(sets) == 0 {
		return nil
	}
	if intersect {
		// Start with smallest for efficiency.
		sort.Slice(sets, func(i, j int) bool { return len(sets[i]) < len(sets[j]) })
		out := make(map[string]struct{}, len(sets[0]))
		for k := range sets[0] {
			present := true
			for _, other := range sets[1:] {
				if _, ok := other[k]; !ok {
					present = false
					break
				}
			}
			if present {
				out[k] = struct{}{}
			}
		}
		return out
	}
	out := make(map[string]struct{})
	for _, s := range sets {
		for k := range s {
			out[k] = struct{}{}
		}
	}
	return out
}

// scoreEntry computes a 0..1 match score.
//
// Keywords in an FAQ entry are alternative phrasings of the same intent
// ("test card", "fake card", "sandbox card") rather than co-required terms.
// We therefore take the *best* keyword match (highest fraction of its tokens
// found in the query), then add a phrase bonus that pushes a near-miss over
// the threshold when an exact phrase is present.
func scoreEntry(normQuery string, queryTokens map[string]struct{}, entry *FAQEntry) float64 {
	bestKw := 0.0
	for _, kw := range entry.Keywords {
		nkw := Normalize(kw)
		if nkw == "" {
			continue
		}
		kwTokens := strings.Fields(nkw)
		if len(kwTokens) == 0 {
			continue
		}
		matched := 0
		for _, kt := range kwTokens {
			if _, ok := queryTokens[kt]; ok {
				matched++
			}
		}
		// Multi-word keywords additionally require contiguous substring match
		// to award a perfect score; otherwise cap at proportional overlap.
		ratio := float64(matched) / float64(len(kwTokens))
		if len(kwTokens) > 1 && ratio == 1.0 {
			if !strings.Contains(normQuery, nkw) {
				ratio = float64(matched) / float64(len(kwTokens)+1) // demote slightly
			}
		}
		if ratio > bestKw {
			bestKw = ratio
		}
	}

	phraseBonus := 0.0
	for _, p := range entry.ExactPhrases {
		np := Normalize(p)
		if np == "" {
			continue
		}
		if strings.Contains(normQuery, np) {
			phraseBonus += 0.5
		}
	}

	score := bestKw + phraseBonus
	if score > 1.0 {
		score = 1.0
	}
	return score
}
