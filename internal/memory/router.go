package memory

import (
	"context"
	"fmt"
	"time"

	"github.com/jolo18/baby-rag/internal/telemetry"
)

// Tier labels.
const (
	Tier1     = 1
	Tier2     = 2
	Tier23    = 23 // retrieval + LLM (the common case)
	Tier3Only = 3
)

// RouteRequest is the input to the router.
type RouteRequest struct {
	Query          string
	CallerID       string
	ConversationID string
	History        []Turn
	TopK           int // override default top-k for retrieval; 0 = default
}

// RouteResponse is the verdict from the router.
type RouteResponse struct {
	Tier      int
	TierLabel string
	Answer    string         // populated only when Tier == 1
	Hit       *EngramHit     // populated only when Tier == 1
	Chunks    []SearchResult // populated for Tier 2/23
	Profile   *CallerProfile // attached for context regardless of tier
	NeedsLLM  bool
	LatencyMs int
}

// ProfileLoader fetches caller profiles for inline context.
type ProfileLoader interface {
	LoadProfile(ctx context.Context, callerID string) (*CallerProfile, error)
}

// Router routes a turn through Tier 1 -> Tier 2/3.
type Router struct {
	Engram   *Engram
	Hybrid   *HybridSearcher
	Profiles ProfileLoader
	Tracer   *telemetry.Tracer
	TopK     int

	// Metrics counters (atomic-friendly access via the methods below).
	tier1Count  uint64
	tier23Count uint64
	tier3Count  uint64
}

// NewRouter wires the dependencies. Tracer may be nil for tests.
func NewRouter(eng *Engram, hs *HybridSearcher, p ProfileLoader, tr *telemetry.Tracer) *Router {
	return &Router{Engram: eng, Hybrid: hs, Profiles: p, Tracer: tr, TopK: 5}
}

// Route is the canonical decision function. Always returns a non-nil response;
// errors are surfaced separately.
func (r *Router) Route(ctx context.Context, req RouteRequest) (*RouteResponse, error) {
	start := time.Now()
	ctx, span := r.span(ctx, "router.Route")
	defer span.End()
	span.SetAttr("query.len", len(req.Query))
	span.SetAttr("caller_id", req.CallerID)

	resp := &RouteResponse{}

	// Profile fetch is parallel with the rest. Cheap, but we don't want to
	// block on it if it fails — log and continue.
	profileCh := make(chan *CallerProfile, 1)
	go func() {
		if r.Profiles == nil || req.CallerID == "" {
			profileCh <- nil
			return
		}
		p, err := r.Profiles.LoadProfile(ctx, req.CallerID)
		if err != nil {
			profileCh <- nil
			return
		}
		profileCh <- p
	}()

	// Tier 1 attempt.
	if r.Engram != nil {
		_, t1span := r.span(ctx, "engram.Lookup")
		hit, err := r.Engram.Lookup(ctx, req.Query)
		if err != nil {
			t1span.SetError(err)
			t1span.End()
			return nil, fmt.Errorf("engram lookup: %w", err)
		}
		t1span.SetAttr("hit", hit != nil)
		if hit != nil {
			t1span.SetAttr("entry_id", hit.Entry.ID)
			t1span.SetAttr("score", hit.Score)
		}
		t1span.End()
		if hit != nil {
			resp.Tier = Tier1
			resp.TierLabel = "engram:" + hit.Entry.ID
			resp.Answer = preferVoice(hit.Entry)
			resp.Hit = hit
			resp.NeedsLLM = false
			resp.Profile = <-profileCh
			resp.LatencyMs = int(time.Since(start).Milliseconds())
			r.tier1Count++
			span.SetAttr("tier", 1)
			return resp, nil
		}
	}

	// Tier 2 retrieval.
	if r.Hybrid != nil {
		topK := req.TopK
		if topK <= 0 {
			topK = r.TopK
		}
		_, t2span := r.span(ctx, "hybrid.Search")
		chunks, err := r.Hybrid.Search(ctx, req.Query, topK)
		if err != nil {
			t2span.SetError(err)
			t2span.End()
			return nil, fmt.Errorf("hybrid search: %w", err)
		}
		t2span.SetAttr("chunks", len(chunks))
		t2span.End()
		resp.Chunks = chunks
		if len(chunks) > 0 {
			resp.Tier = Tier23
			resp.TierLabel = fmt.Sprintf("rag+llm:%d_chunks", len(chunks))
			r.tier23Count++
		} else {
			resp.Tier = Tier3Only
			resp.TierLabel = "llm_only"
			r.tier3Count++
		}
		resp.NeedsLLM = true
	} else {
		resp.Tier = Tier3Only
		resp.TierLabel = "llm_only"
		resp.NeedsLLM = true
		r.tier3Count++
	}

	resp.Profile = <-profileCh
	resp.LatencyMs = int(time.Since(start).Milliseconds())
	span.SetAttr("tier", resp.Tier)
	span.SetAttr("chunks", len(resp.Chunks))
	return resp, nil
}

// Stats returns hit counters for the Sparsity Allocation Law metric.
func (r *Router) Stats() RouterStats {
	total := r.tier1Count + r.tier23Count + r.tier3Count
	hitRate := 0.0
	if total > 0 {
		hitRate = float64(r.tier1Count) / float64(total)
	}
	return RouterStats{
		Tier1:        r.tier1Count,
		Tier23:       r.tier23Count,
		Tier3Only:    r.tier3Count,
		Tier1HitRate: hitRate,
	}
}

// RouterStats summarizes router behavior across calls.
type RouterStats struct {
	Tier1        uint64
	Tier23       uint64
	Tier3Only    uint64
	Tier1HitRate float64
}

func (r *Router) span(ctx context.Context, name string) (context.Context, *telemetry.Span) {
	if r.Tracer == nil {
		// Build a no-op span attached to ctx.
		return ctx, &telemetry.Span{Name: name, Start: time.Now()}
	}
	return r.Tracer.Start(ctx, name)
}

// preferVoice returns the voice answer if available, falling back to the text answer.
func preferVoice(e *FAQEntry) string {
	if e == nil {
		return ""
	}
	if e.VoiceAnswer != "" {
		return e.VoiceAnswer
	}
	return e.Answer
}
