package memory

import (
	"context"
	"sync"
)

// MemoryEngramStore is an in-process EngramStore. Useful for tests and for
// the eval harness, which doesn't need Redis to demonstrate Tier 1 hits.
type MemoryEngramStore struct {
	mu       sync.RWMutex
	entries  map[string]*FAQEntry
	keywords map[string]map[string]struct{} // keyword -> set of entry ids
	exact    map[string]string              // hash(canonical_query) -> entry id
}

func NewMemoryEngramStore() *MemoryEngramStore {
	return &MemoryEngramStore{
		entries:  make(map[string]*FAQEntry),
		keywords: make(map[string]map[string]struct{}),
		exact:    make(map[string]string),
	}
}

func (m *MemoryEngramStore) PutEntry(_ context.Context, e *FAQEntry) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.entries[e.ID] = e
	for _, kw := range e.Keywords {
		key := Normalize(kw)
		if key == "" {
			continue
		}
		// Index single tokens for kw set membership.
		for _, tok := range Tokens(key) {
			if m.keywords[tok] == nil {
				m.keywords[tok] = make(map[string]struct{})
			}
			m.keywords[tok][e.ID] = struct{}{}
		}
	}
	if e.CanonicalQuery != "" {
		m.exact[HashQuery(e.CanonicalQuery)] = e.ID
	}
	return nil
}

func (m *MemoryEngramStore) LoadEntry(_ context.Context, id string) (*FAQEntry, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if e, ok := m.entries[id]; ok {
		// Return a defensive copy so mutation in tests doesn't affect store.
		cp := *e
		return &cp, nil
	}
	return nil, nil
}

func (m *MemoryEngramStore) LookupExact(_ context.Context, hash string) (string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.exact[hash], nil
}

func (m *MemoryEngramStore) KeywordEntries(_ context.Context, kw string) ([]string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	set, ok := m.keywords[kw]
	if !ok {
		return nil, nil
	}
	ids := make([]string, 0, len(set))
	for id := range set {
		ids = append(ids, id)
	}
	return ids, nil
}

func (m *MemoryEngramStore) AllEntryIDs(_ context.Context) ([]string, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	ids := make([]string, 0, len(m.entries))
	for id := range m.entries {
		ids = append(ids, id)
	}
	return ids, nil
}

// Size returns the number of cached entries (cheap diagnostic).
func (m *MemoryEngramStore) Size() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.entries)
}
