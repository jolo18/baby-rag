package memory

import (
	"context"
	"errors"
	"testing"

	"github.com/jolo18/baby-rag/internal/telemetry"
)

type mockProfile struct {
	p   *CallerProfile
	err error
}

func (m mockProfile) LoadProfile(_ context.Context, _ string) (*CallerProfile, error) {
	return m.p, m.err
}

func buildRouter(t *testing.T) *Router {
	t.Helper()
	estore := NewMemoryEngramStore()
	loadEntries(t, estore, sampleEntries())
	eng := NewEngram(estore)

	emb := NewHashEmbedder(256)
	cs := NewInMemoryChunkStore()
	if err := cs.UpsertChunks(context.Background(), sampleChunks(t, emb)); err != nil {
		t.Fatal(err)
	}
	hs := NewHybridSearcher(cs, emb)

	tr := telemetry.NewTracer(telemetry.NewMemorySink(), telemetry.Discard())
	return NewRouter(eng, hs, mockProfile{p: &CallerProfile{CallerID: "c1", SDK: "stripe-node"}}, tr)
}

func TestRouter_Tier1Hit(t *testing.T) {
	r := buildRouter(t)
	resp, err := r.Route(context.Background(), RouteRequest{
		Query: "What's the test card number for Stripe?", CallerID: "c1",
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Tier != Tier1 {
		t.Fatalf("want tier 1, got %d", resp.Tier)
	}
	if resp.NeedsLLM {
		t.Fatal("tier 1 should not need LLM")
	}
	if resp.Answer == "" {
		t.Fatal("answer empty")
	}
	if resp.Profile == nil || resp.Profile.SDK != "stripe-node" {
		t.Fatal("profile not attached")
	}
}

func TestRouter_Tier23WithChunks(t *testing.T) {
	r := buildRouter(t)
	resp, err := r.Route(context.Background(), RouteRequest{
		Query: "How do I prorate a subscription change?", CallerID: "c1",
	})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Tier != Tier23 {
		t.Fatalf("want tier 23, got %d (label=%s)", resp.Tier, resp.TierLabel)
	}
	if !resp.NeedsLLM {
		t.Fatal("tier 23 must need LLM")
	}
	if len(resp.Chunks) == 0 {
		t.Fatal("expected chunks")
	}
}

func TestRouter_Tier3OnlyOnEmptyStore(t *testing.T) {
	estore := NewMemoryEngramStore()
	loadEntries(t, estore, sampleEntries())
	eng := NewEngram(estore)
	cs := NewInMemoryChunkStore() // empty
	emb := NewHashEmbedder(64)
	hs := NewHybridSearcher(cs, emb)
	r := NewRouter(eng, hs, mockProfile{}, nil)

	resp, err := r.Route(context.Background(), RouteRequest{Query: "completely uncovered topic"})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Tier != Tier3Only {
		t.Fatalf("want tier 3 only, got %d", resp.Tier)
	}
	if !resp.NeedsLLM {
		t.Fatal("tier 3 should need LLM")
	}
}

func TestRouter_StatsHitRate(t *testing.T) {
	r := buildRouter(t)
	queries := []string{
		"What's the test card number for Stripe?", // tier 1
		"What's the test card number for Stripe?", // tier 1
		"How do I prorate a subscription change?", // tier 23
		"Tell me about Connect onboarding flows",  // tier 23
	}
	for _, q := range queries {
		if _, err := r.Route(context.Background(), RouteRequest{Query: q}); err != nil {
			t.Fatal(err)
		}
	}
	st := r.Stats()
	if st.Tier1 != 2 {
		t.Fatalf("want 2 tier1 hits, got %d", st.Tier1)
	}
	if st.Tier1HitRate < 0.49 || st.Tier1HitRate > 0.51 {
		t.Fatalf("want ~50%% hit rate, got %v", st.Tier1HitRate)
	}
}

func TestRouter_ProfileErrorIsNonFatal(t *testing.T) {
	r := buildRouter(t)
	r.Profiles = mockProfile{err: errors.New("redis down")}
	resp, err := r.Route(context.Background(), RouteRequest{Query: "How do I prorate?", CallerID: "c1"})
	if err != nil {
		t.Fatalf("profile error should not fail routing: %v", err)
	}
	if resp.Profile != nil {
		t.Fatal("profile should be nil on error")
	}
}
