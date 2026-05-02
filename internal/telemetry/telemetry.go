// Package telemetry provides structured logging and lightweight tracing.
//
// Design: we keep this self-contained (no OTel SDK dependency) so the
// demo runs anywhere. Spans are emitted as structured slog records;
// downstream they can be shipped to Langfuse / Tempo via a Sink.
package telemetry

import (
	"context"
	"encoding/hex"
	"io"
	"log/slog"
	"math/rand"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

type ctxKey int

const (
	ctxKeySpan ctxKey = iota
	ctxKeyTrace
)

// TraceID and SpanID are 8-byte hex identifiers (compact, OTel-compatible).
type TraceID [8]byte
type SpanID [8]byte

func (t TraceID) String() string { return hex.EncodeToString(t[:]) }
func (s SpanID) String() string  { return hex.EncodeToString(s[:]) }

// NewTraceID returns a fresh trace id seeded from the global PRNG.
func NewTraceID() TraceID {
	var t TraceID
	idMu.Lock()
	idRand.Read(t[:])
	idMu.Unlock()
	return t
}

// NewSpanID returns a fresh span id.
func NewSpanID() SpanID {
	var s SpanID
	idMu.Lock()
	idRand.Read(s[:])
	idMu.Unlock()
	return s
}

var (
	idMu   sync.Mutex
	idRand = rand.New(rand.NewSource(time.Now().UnixNano()))
)

// Span is a single timed unit of work.
type Span struct {
	TraceID  TraceID
	SpanID   SpanID
	ParentID SpanID
	Name     string
	Start    time.Time
	EndTime  time.Time
	Attrs    map[string]any
	Status   string // "ok" or "error"
	ErrMsg   string

	tracer *Tracer
	mu     sync.Mutex
	ended  atomic.Bool
}

// SetAttr attaches a key/value to the span.
func (s *Span) SetAttr(k string, v any) {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.Attrs == nil {
		s.Attrs = map[string]any{}
	}
	s.Attrs[k] = v
	s.mu.Unlock()
}

// SetError marks the span as failed and records the error message.
func (s *Span) SetError(err error) {
	if s == nil || err == nil {
		return
	}
	s.mu.Lock()
	s.Status = "error"
	s.ErrMsg = err.Error()
	s.mu.Unlock()
}

// End closes the span; safe to call multiple times.
func (s *Span) End() {
	if s == nil {
		return
	}
	if !s.ended.CompareAndSwap(false, true) {
		return
	}
	s.EndTime = time.Now()
	if s.Status == "" {
		s.Status = "ok"
	}
	if s.tracer != nil {
		s.tracer.emit(s)
	}
}

// Duration returns the wall-clock duration of the span. Pre-End it
// returns time-since-start.
func (s *Span) Duration() time.Duration {
	if s == nil {
		return 0
	}
	if s.EndTime.IsZero() {
		return time.Since(s.Start)
	}
	return s.EndTime.Sub(s.Start)
}

// Tracer issues spans and routes their completion records to a Sink.
type Tracer struct {
	sink   Sink
	logger *slog.Logger
}

// Sink consumes finished spans. Implementations: StdoutSink, MemorySink, MultiSink.
type Sink interface {
	Record(*Span)
}

// NewTracer wires a tracer to a sink and a logger. logger may be nil.
func NewTracer(sink Sink, logger *slog.Logger) *Tracer {
	if logger == nil {
		logger = slog.Default()
	}
	return &Tracer{sink: sink, logger: logger}
}

// Start opens a span. If ctx already carries a span, the new span becomes
// a child; otherwise it's a root and a fresh trace id is allocated.
func (t *Tracer) Start(ctx context.Context, name string) (context.Context, *Span) {
	span := &Span{
		Name:   name,
		Start:  time.Now(),
		SpanID: NewSpanID(),
		tracer: t,
	}
	if parent, ok := SpanFromContext(ctx); ok {
		span.TraceID = parent.TraceID
		span.ParentID = parent.SpanID
	} else {
		span.TraceID = NewTraceID()
	}
	ctx = context.WithValue(ctx, ctxKeySpan, span)
	return ctx, span
}

func (t *Tracer) emit(s *Span) {
	if t.sink != nil {
		t.sink.Record(s)
	}
	if t.logger != nil {
		attrs := []any{
			slog.String("trace_id", s.TraceID.String()),
			slog.String("span_id", s.SpanID.String()),
			slog.String("name", s.Name),
			slog.Duration("dur", s.Duration()),
			slog.String("status", s.Status),
		}
		if s.ErrMsg != "" {
			attrs = append(attrs, slog.String("err", s.ErrMsg))
		}
		for k, v := range s.Attrs {
			attrs = append(attrs, slog.Any(k, v))
		}
		t.logger.LogAttrs(context.Background(), slog.LevelDebug, "span.end", asAttrs(attrs)...)
	}
}

func asAttrs(args []any) []slog.Attr {
	out := make([]slog.Attr, 0, len(args))
	for _, a := range args {
		if at, ok := a.(slog.Attr); ok {
			out = append(out, at)
		}
	}
	return out
}

// SpanFromContext returns the active span on ctx if present.
func SpanFromContext(ctx context.Context) (*Span, bool) {
	if ctx == nil {
		return nil, false
	}
	s, ok := ctx.Value(ctxKeySpan).(*Span)
	return s, ok && s != nil
}

// StdoutSink writes spans as JSON-lines to w (defaults to os.Stderr).
type StdoutSink struct {
	w  io.Writer
	mu sync.Mutex
}

func NewStdoutSink(w io.Writer) *StdoutSink {
	if w == nil {
		w = os.Stderr
	}
	return &StdoutSink{w: w}
}

func (s *StdoutSink) Record(sp *Span) {
	s.mu.Lock()
	defer s.mu.Unlock()
	// Minimal JSON formatter to avoid encoding/json import cycles in tests.
	// Format: {"trace":"…","span":"…","parent":"…","name":"…","ms":…,"status":"…"}
	io.WriteString(s.w, `{"trace":"`)
	io.WriteString(s.w, sp.TraceID.String())
	io.WriteString(s.w, `","span":"`)
	io.WriteString(s.w, sp.SpanID.String())
	io.WriteString(s.w, `","parent":"`)
	io.WriteString(s.w, sp.ParentID.String())
	io.WriteString(s.w, `","name":"`)
	io.WriteString(s.w, sp.Name)
	io.WriteString(s.w, `","ms":`)
	io.WriteString(s.w, durMs(sp.Duration()))
	io.WriteString(s.w, `,"status":"`)
	io.WriteString(s.w, sp.Status)
	io.WriteString(s.w, "\"}\n")
}

func durMs(d time.Duration) string {
	ms := float64(d.Microseconds()) / 1000.0
	return strconvF(ms)
}

func strconvF(f float64) string {
	// Avoid strconv import in this file's hot path; minimal formatter.
	// Trims to 3 decimals.
	if f < 0 {
		return "-" + strconvF(-f)
	}
	intPart := int64(f)
	frac := int64((f - float64(intPart)) * 1000.0)
	return itoa(intPart) + "." + pad3(frac)
}

func itoa(i int64) string {
	if i == 0 {
		return "0"
	}
	if i < 0 {
		return "-" + itoa(-i)
	}
	var buf [20]byte
	pos := len(buf)
	for i > 0 {
		pos--
		buf[pos] = byte('0' + i%10)
		i /= 10
	}
	return string(buf[pos:])
}

func pad3(i int64) string {
	if i < 0 {
		i = -i
	}
	switch {
	case i < 10:
		return "00" + itoa(i)
	case i < 100:
		return "0" + itoa(i)
	default:
		return itoa(i)
	}
}

// MemorySink retains spans for inspection in tests.
type MemorySink struct {
	mu    sync.Mutex
	spans []*Span
}

func NewMemorySink() *MemorySink { return &MemorySink{} }

func (m *MemorySink) Record(sp *Span) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.spans = append(m.spans, sp)
}

func (m *MemorySink) Spans() []*Span {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]*Span, len(m.spans))
	copy(out, m.spans)
	return out
}

func (m *MemorySink) Reset() {
	m.mu.Lock()
	m.spans = nil
	m.mu.Unlock()
}

// MultiSink fans out spans to multiple sinks.
type MultiSink struct{ Sinks []Sink }

func (m *MultiSink) Record(sp *Span) {
	for _, s := range m.Sinks {
		s.Record(sp)
	}
}

// NewLogger returns a JSON slog logger writing to w. If w is nil, os.Stderr.
func NewLogger(w io.Writer, level slog.Level) *slog.Logger {
	if w == nil {
		w = os.Stderr
	}
	h := slog.NewJSONHandler(w, &slog.HandlerOptions{Level: level})
	return slog.New(h)
}

// Discard returns a logger that drops everything (for tests).
func Discard() *slog.Logger {
	return slog.New(slog.NewJSONHandler(io.Discard, &slog.HandlerOptions{Level: slog.LevelError}))
}
