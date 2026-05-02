package llm

import (
	"context"
	"errors"
	"strings"
	"sync"
	"time"

	"github.com/jolo18/baby-rag/internal/telemetry"
)

// Gateway wraps a Provider with model routing, prompt assembly, and the
// tool-use loop. Cancellation is supported: calling Cancel(requestID) on a
// streaming run will close the underlying ctx.
type Gateway struct {
	Provider Provider
	Tracer   *telemetry.Tracer

	// Model routing knobs (per spec section 6).
	HaikuModel  string
	SonnetModel string

	// MaxToolIterations bounds the tool-use loop.
	MaxToolIterations int

	mu     sync.Mutex
	active map[string]context.CancelFunc
}

// NewGateway builds a gateway with default models matching the spec.
func NewGateway(p Provider, tr *telemetry.Tracer) *Gateway {
	return &Gateway{
		Provider:          p,
		Tracer:            tr,
		HaikuModel:        "claude-haiku-4-5-20251001",
		SonnetModel:       "claude-sonnet-4-6",
		MaxToolIterations: 4,
		active:            make(map[string]context.CancelFunc),
	}
}

// PickModel routes a request to Haiku or Sonnet (per spec section 6).
func (g *Gateway) PickModel(req SynthesizeRequest) string {
	if len(req.Tools) > 0 {
		return g.SonnetModel
	}
	if hasComplexIndicators(req.UserQuery) {
		return g.SonnetModel
	}
	for _, t := range req.History {
		if hasComplexIndicators(t.Content) {
			return g.SonnetModel
		}
	}
	return g.HaikuModel
}

func hasComplexIndicators(s string) bool {
	low := strings.ToLower(s)
	if strings.Count(low, "?") > 1 {
		return true
	}
	for _, marker := range []string{" and also ", " also ", "stack trace", "traceback", "```"} {
		if strings.Contains(low, marker) {
			return true
		}
	}
	return false
}

// Synthesize fills in the model and runs a single completion.
func (g *Gateway) Synthesize(ctx context.Context, req SynthesizeRequest) (*SynthesizeResponse, error) {
	if g.Provider == nil {
		return nil, errors.New("gateway: no provider")
	}
	if req.Model == "" {
		req.Model = g.PickModel(req)
	}
	if req.System == "" {
		req.System = SystemPrompt
	}
	ctx, span := g.span(ctx, "llm.Synthesize")
	span.SetAttr("model", req.Model)
	span.SetAttr("provider", g.Provider.Name())
	defer span.End()
	t0 := time.Now()
	resp, err := g.Provider.Synthesize(ctx, req)
	if err != nil {
		span.SetError(err)
		return nil, err
	}
	span.SetAttr("ttft_ms", time.Since(t0).Milliseconds())
	span.SetAttr("tokens_in", resp.TokensIn)
	span.SetAttr("tokens_out", resp.TokensOut)
	span.SetAttr("cache_read", resp.CacheRead)
	return resp, nil
}

// Stream wraps StreamSynthesize, registering the run under requestID so it
// can be cancelled from another goroutine via Cancel(id).
func (g *Gateway) Stream(parent context.Context, requestID string, req SynthesizeRequest) (<-chan StreamEvent, error) {
	if g.Provider == nil {
		return nil, errors.New("gateway: no provider")
	}
	if req.Model == "" {
		req.Model = g.PickModel(req)
	}
	ctx, cancel := context.WithCancel(parent)
	g.mu.Lock()
	g.active[requestID] = cancel
	g.mu.Unlock()

	ctx, span := g.span(ctx, "llm.Stream")
	span.SetAttr("model", req.Model)
	span.SetAttr("request_id", requestID)

	src, err := g.Provider.StreamSynthesize(ctx, req)
	if err != nil {
		cancel()
		g.mu.Lock()
		delete(g.active, requestID)
		g.mu.Unlock()
		span.SetError(err)
		span.End()
		return nil, err
	}
	out := make(chan StreamEvent, 16)
	go func() {
		defer close(out)
		defer span.End()
		defer func() {
			g.mu.Lock()
			delete(g.active, requestID)
			g.mu.Unlock()
		}()
		var deltaCount int
		for ev := range src {
			deltaCount++
			out <- ev
		}
		span.SetAttr("deltas", deltaCount)
	}()
	return out, nil
}

// Cancel terminates the run associated with requestID, if any.
func (g *Gateway) Cancel(requestID string) bool {
	g.mu.Lock()
	cancel, ok := g.active[requestID]
	delete(g.active, requestID)
	g.mu.Unlock()
	if ok && cancel != nil {
		cancel()
	}
	return ok
}

// ActiveCount reports running streams (for tests).
func (g *Gateway) ActiveCount() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return len(g.active)
}

func (g *Gateway) span(ctx context.Context, name string) (context.Context, *telemetry.Span) {
	if g.Tracer == nil {
		return ctx, &telemetry.Span{Name: name, Start: time.Now()}
	}
	return g.Tracer.Start(ctx, name)
}
