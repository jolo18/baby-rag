package telemetry

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

func TestSpan_RecordsParentChild(t *testing.T) {
	mem := NewMemorySink()
	tr := NewTracer(mem, Discard())

	ctx, parent := tr.Start(context.Background(), "parent")
	_, child := tr.Start(ctx, "child")
	child.SetAttr("k", "v")
	child.End()
	parent.End()

	spans := mem.Spans()
	if len(spans) != 2 {
		t.Fatalf("want 2 spans, got %d", len(spans))
	}
	if spans[0].Name != "child" || spans[1].Name != "parent" {
		t.Fatalf("unexpected order: %s,%s", spans[0].Name, spans[1].Name)
	}
	if spans[0].TraceID != spans[1].TraceID {
		t.Fatal("trace ids should match")
	}
	if spans[0].ParentID != spans[1].SpanID {
		t.Fatal("child parent id should match parent span id")
	}
	if spans[0].Attrs["k"] != "v" {
		t.Fatal("attr lost")
	}
	if spans[0].Status != "ok" {
		t.Fatalf("want ok, got %s", spans[0].Status)
	}
}

func TestSpan_EndIsIdempotent(t *testing.T) {
	mem := NewMemorySink()
	tr := NewTracer(mem, Discard())
	_, sp := tr.Start(context.Background(), "x")
	sp.End()
	sp.End()
	if got := len(mem.Spans()); got != 1 {
		t.Fatalf("want 1 emit, got %d", got)
	}
}

func TestSpan_SetError(t *testing.T) {
	mem := NewMemorySink()
	tr := NewTracer(mem, Discard())
	_, sp := tr.Start(context.Background(), "fail")
	sp.SetError(errors.New("boom"))
	sp.End()
	if mem.Spans()[0].Status != "error" {
		t.Fatal("want error status")
	}
	if mem.Spans()[0].ErrMsg != "boom" {
		t.Fatal("want error message")
	}
}

func TestStdoutSink_WritesJSONLine(t *testing.T) {
	var buf bytes.Buffer
	tr := NewTracer(NewStdoutSink(&buf), Discard())
	_, sp := tr.Start(context.Background(), "io")
	time.Sleep(time.Millisecond)
	sp.End()
	out := buf.String()
	if !strings.Contains(out, `"name":"io"`) {
		t.Fatalf("missing name: %q", out)
	}
	if !strings.HasSuffix(out, "\n") {
		t.Fatal("want trailing newline")
	}
}

func TestSpan_FromContextNil(t *testing.T) {
	if _, ok := SpanFromContext(nil); ok {
		t.Fatal("want false on nil ctx")
	}
	if _, ok := SpanFromContext(context.Background()); ok {
		t.Fatal("want false on empty ctx")
	}
}

func TestNewTraceID_NonZero(t *testing.T) {
	a := NewTraceID()
	b := NewTraceID()
	if a == b {
		t.Fatal("ids collided")
	}
	zero := TraceID{}
	if a == zero {
		t.Fatal("trace id is zero")
	}
}

func TestSpan_DurationBeforeEnd(t *testing.T) {
	tr := NewTracer(NewMemorySink(), Discard())
	_, sp := tr.Start(context.Background(), "live")
	time.Sleep(2 * time.Millisecond)
	if sp.Duration() < time.Millisecond {
		t.Fatal("duration should reflect elapsed time")
	}
	sp.End()
}

func TestMultiSink_Fanout(t *testing.T) {
	a, b := NewMemorySink(), NewMemorySink()
	tr := NewTracer(&MultiSink{Sinks: []Sink{a, b}}, Discard())
	_, sp := tr.Start(context.Background(), "x")
	sp.End()
	if len(a.Spans()) != 1 || len(b.Spans()) != 1 {
		t.Fatal("fanout failed")
	}
}
