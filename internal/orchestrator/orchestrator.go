// Package orchestrator owns the per-turn lifecycle: receive a final
// transcript, run it through the Memory Router, optionally invoke the LLM
// Gateway, stream output through the clause-boundary streamer to TTS, and
// persist the turn to history.
package orchestrator

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/google/uuid"

	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/telemetry"
	"github.com/jolo18/baby-rag/internal/voice"
)

// State is the turn-taking finite-state machine.
type State int

const (
	StateIdle State = iota
	StateListening
	StateProcessing
	StateSpeaking
)

func (s State) String() string {
	return [...]string{"idle", "listening", "processing", "speaking"}[s]
}

// HistoryStore persists per-conversation turns. Implementations: Redis (prod),
// in-memory (tests/eval).
type HistoryStore interface {
	AppendTurn(ctx context.Context, convoID string, t memory.Turn, maxLen int64) error
	LoadHistory(ctx context.Context, convoID string, n int64) ([]memory.Turn, error)
}

// Event is what the Orchestrator emits to the Voice Gateway / web frontend.
type Event struct {
	Type      EventType
	Text      string
	Tier      int
	TierLabel string
	LatencyMs int
	Chunks    []memory.SearchResult
	Audio     voice.AudioFrame
	Err       error
}

// EventType enumerates the orchestrator's outbound channel.
type EventType int

const (
	EventTranscriptPartial EventType = iota
	EventTranscriptFinal
	EventTierDecision
	EventRetrievedChunks
	EventTextDelta
	EventAudio
	EventSpeechDone
	EventError
)

// TurnResult is the summary returned by Turn() for unit tests / eval.
type TurnResult struct {
	Tier        int
	TierLabel   string
	Answer      string
	LatencyMs   int
	TokensIn    int
	TokensOut   int
	CacheRead   int
	UsedLLM     bool
	ChunksUsed  []string
}

// Orchestrator is the per-call state machine.
type Orchestrator struct {
	Router  *memory.Router
	LLM     *llm.Gateway
	TTS     voice.TTS
	History HistoryStore
	Tracer  *telemetry.Tracer
	Logger  Logger

	CallerID string
	ConvoID  string

	// MaxHistory caps how many recent turns are loaded for context.
	MaxHistory int64

	state atomic.Int32
	mu    sync.Mutex
}

// Logger is a tiny abstraction so tests can inject a captured logger.
type Logger interface {
	Info(msg string, args ...any)
	Warn(msg string, args ...any)
	Error(msg string, args ...any)
}

// NewOrchestrator wires the components.
func NewOrchestrator(r *memory.Router, l *llm.Gateway, t voice.TTS, h HistoryStore, tr *telemetry.Tracer, log Logger) *Orchestrator {
	if log == nil {
		log = noopLogger{}
	}
	return &Orchestrator{Router: r, LLM: l, TTS: t, History: h, Tracer: tr, Logger: log, MaxHistory: 6}
}

// SetState atomically updates the state.
func (o *Orchestrator) SetState(s State) { o.state.Store(int32(s)) }

// State reports the current state.
func (o *Orchestrator) State() State { return State(o.state.Load()) }

// Turn handles one user transcript end-to-end. The events channel receives
// orchestrator events as they happen; the result is returned synchronously
// once the LLM has finished (or Tier 1 returned immediately).
func (o *Orchestrator) Turn(ctx context.Context, query string, events chan<- Event) (*TurnResult, error) {
	if o.Router == nil {
		return nil, errors.New("orchestrator: no router")
	}
	o.SetState(StateProcessing)
	defer o.SetState(StateIdle)

	turnStart := time.Now()
	ctx, span := o.span(ctx, "orchestrator.Turn")
	defer span.End()
	span.SetAttr("query.len", len(query))

	// Load recent history for context.
	var history []memory.Turn
	if o.History != nil && o.ConvoID != "" {
		h, err := o.History.LoadHistory(ctx, o.ConvoID, o.MaxHistory)
		if err == nil {
			history = h
		} else {
			o.Logger.Warn("history load failed", "err", err)
		}
	}

	// Route.
	routed, err := o.Router.Route(ctx, memory.RouteRequest{
		Query: query, CallerID: o.CallerID, ConversationID: o.ConvoID, History: history,
	})
	if err != nil {
		return nil, fmt.Errorf("route: %w", err)
	}
	emit(events, Event{Type: EventTierDecision, Tier: routed.Tier, TierLabel: routed.TierLabel, LatencyMs: routed.LatencyMs})
	if len(routed.Chunks) > 0 {
		emit(events, Event{Type: EventRetrievedChunks, Chunks: routed.Chunks})
	}

	tr := &TurnResult{Tier: routed.Tier, TierLabel: routed.TierLabel, LatencyMs: routed.LatencyMs}

	if routed.Tier == memory.Tier1 {
		// Direct answer; no LLM hop.
		tr.Answer = routed.Answer
		o.SetState(StateSpeaking)
		o.streamTTS(ctx, []string{routed.Answer}, events)
		o.SetState(StateIdle)
		o.persistTurns(ctx, query, routed.Answer, routed.Tier, routed.TierLabel, nil)
		emit(events, Event{Type: EventSpeechDone})
		tr.LatencyMs = int(time.Since(turnStart).Milliseconds())
		return tr, nil
	}

	if o.LLM == nil {
		return nil, errors.New("orchestrator: tier 2/3 requires LLM gateway")
	}

	// Stream from the LLM, paced through the clause streamer to TTS.
	requestID := uuid.NewString()
	llmReq := llm.SynthesizeRequest{
		Profile:   routed.Profile,
		History:   history,
		Chunks:    routed.Chunks,
		UserQuery: query,
		Voice:     true,
	}
	stream, err := o.LLM.Stream(ctx, requestID, llmReq)
	if err != nil {
		return nil, fmt.Errorf("llm stream: %w", err)
	}

	tr.UsedLLM = true
	for _, c := range routed.Chunks {
		tr.ChunksUsed = append(tr.ChunksUsed, c.Chunk.ID)
	}

	// TTS pump: clause streamer -> ttsIn channel -> TTS.Speak -> audio frames.
	ttsIn := make(chan string, 8)
	o.SetState(StateSpeaking)
	ttsOut, ttsErr := o.startTTS(ctx, ttsIn)
	streamer := voice.NewClauseStreamer()

	var fullAnswer []byte
	for ev := range stream {
		if ev.Err != nil {
			emit(events, Event{Type: EventError, Err: ev.Err})
			break
		}
		if ev.TextDelta != "" {
			fullAnswer = append(fullAnswer, ev.TextDelta...)
			emit(events, Event{Type: EventTextDelta, Text: ev.TextDelta})
			for _, clause := range streamer.Push(ev.TextDelta) {
				ttsIn <- clause
			}
		}
		if ev.Done {
			if final := streamer.Flush(); final != "" {
				ttsIn <- final
			}
			if ev.Usage != nil {
				tr.TokensIn = ev.Usage.Input
				tr.TokensOut = ev.Usage.Output
				tr.CacheRead = ev.Usage.CacheRead
			}
			break
		}
	}
	close(ttsIn)
	// Drain TTS output (forward audio frames).
	if ttsOut != nil {
		for f := range ttsOut {
			emit(events, Event{Type: EventAudio, Audio: f})
		}
	}
	if ttsErr != nil {
		if e, ok := <-ttsErr; ok && e != nil {
			emit(events, Event{Type: EventError, Err: e})
		}
	}
	o.SetState(StateIdle)

	tr.Answer = string(fullAnswer)
	o.persistTurns(ctx, query, tr.Answer, routed.Tier, routed.TierLabel, tr.ChunksUsed)
	emit(events, Event{Type: EventSpeechDone})
	tr.LatencyMs = int(time.Since(turnStart).Milliseconds())
	span.SetAttr("tier", tr.Tier)
	span.SetAttr("answer.len", len(tr.Answer))
	span.SetAttr("ms", tr.LatencyMs)
	return tr, nil
}

func (o *Orchestrator) startTTS(ctx context.Context, in <-chan string) (<-chan voice.AudioFrame, <-chan error) {
	if o.TTS == nil {
		// Drain sender to avoid deadlock.
		go func() {
			for range in {
			}
		}()
		return nil, nil
	}
	out, err := o.TTS.Speak(ctx, in)
	errCh := make(chan error, 1)
	if err != nil {
		errCh <- err
		close(errCh)
	} else {
		close(errCh)
	}
	return out, errCh
}

func (o *Orchestrator) streamTTS(ctx context.Context, clauses []string, events chan<- Event) {
	if o.TTS == nil {
		return
	}
	in := make(chan string, len(clauses))
	for _, c := range clauses {
		in <- c
	}
	close(in)
	out, err := o.TTS.Speak(ctx, in)
	if err != nil {
		emit(events, Event{Type: EventError, Err: err})
		return
	}
	for f := range out {
		emit(events, Event{Type: EventAudio, Audio: f})
	}
}

func (o *Orchestrator) persistTurns(ctx context.Context, userText, answer string, tier int, tierLabel string, chunkIDs []string) {
	if o.History == nil || o.ConvoID == "" {
		return
	}
	_ = chunkIDs // reserved for future analytics
	now := time.Now()
	if err := o.History.AppendTurn(ctx, o.ConvoID, memory.Turn{Role: "user", Content: userText, At: now}, 50); err != nil {
		o.Logger.Warn("append user turn", "err", err)
	}
	if err := o.History.AppendTurn(ctx, o.ConvoID, memory.Turn{Role: "assistant", Content: answer, Tier: tier, TierLabel: tierLabel, At: now}, 50); err != nil {
		o.Logger.Warn("append assistant turn", "err", err)
	}
}

func (o *Orchestrator) span(ctx context.Context, name string) (context.Context, *telemetry.Span) {
	if o.Tracer == nil {
		return ctx, &telemetry.Span{Name: name, Start: time.Now()}
	}
	return o.Tracer.Start(ctx, name)
}

func emit(ch chan<- Event, e Event) {
	if ch == nil {
		return
	}
	// Drop if full to keep the orchestrator non-blocking.
	select {
	case ch <- e:
	default:
	}
}

type noopLogger struct{}

func (noopLogger) Info(string, ...any)  {}
func (noopLogger) Warn(string, ...any)  {}
func (noopLogger) Error(string, ...any) {}

// MemoryHistoryStore is an in-memory HistoryStore for tests + eval.
type MemoryHistoryStore struct {
	mu      sync.Mutex
	convos  map[string][]memory.Turn
}

func NewMemoryHistoryStore() *MemoryHistoryStore {
	return &MemoryHistoryStore{convos: map[string][]memory.Turn{}}
}

func (m *MemoryHistoryStore) AppendTurn(_ context.Context, id string, t memory.Turn, maxLen int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.convos[id] = append(m.convos[id], t)
	if int64(len(m.convos[id])) > maxLen {
		m.convos[id] = m.convos[id][int64(len(m.convos[id]))-maxLen:]
	}
	return nil
}

func (m *MemoryHistoryStore) LoadHistory(_ context.Context, id string, n int64) ([]memory.Turn, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	turns := m.convos[id]
	if int64(len(turns)) > n {
		turns = turns[int64(len(turns))-n:]
	}
	out := make([]memory.Turn, len(turns))
	copy(out, turns)
	return out, nil
}
