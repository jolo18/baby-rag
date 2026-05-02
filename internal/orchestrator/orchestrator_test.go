package orchestrator

import (
	"context"
	"testing"

	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/telemetry"
	"github.com/jolo18/baby-rag/internal/voice"
)

func sampleEntries() []*memory.FAQEntry {
	return []*memory.FAQEntry{
		{
			ID:             "test_card_basics",
			Keywords:       []string{"test card", "testing card", "fake card", "sandbox card", "dev card"},
			CanonicalQuery: "What's the test card number for Stripe?",
			Answer:         "Use 4242 4242 4242 4242 with any future expiration date.",
			VoiceAnswer:    "Use four two four two repeated four times with any future expiration date.",
		},
	}
}

func sampleChunks(t *testing.T, e memory.Embedder) []*memory.Chunk {
	t.Helper()
	chunks := []*memory.Chunk{
		{ID: "c1", Title: "Webhook Signature", Content: "Verify the Stripe-Signature header using the raw request body."},
		{ID: "c2", Title: "Subscription Proration", Content: "Stripe prorates by default mid-cycle. Set proration_behavior to none."},
	}
	texts := make([]string, len(chunks))
	for i, c := range chunks {
		texts[i] = c.Title + " " + c.Content
	}
	vecs, _ := e.Embed(context.Background(), texts)
	for i, c := range chunks {
		c.Embedding = vecs[i]
	}
	return chunks
}

func buildOrchestrator(t *testing.T) *Orchestrator {
	t.Helper()
	estore := memory.NewMemoryEngramStore()
	for _, e := range sampleEntries() {
		_ = estore.PutEntry(context.Background(), e)
	}
	eng := memory.NewEngram(estore)
	emb := memory.NewHashEmbedder(256)
	cs := memory.NewInMemoryChunkStore()
	_ = cs.UpsertChunks(context.Background(), sampleChunks(t, emb))
	hs := memory.NewHybridSearcher(cs, emb)
	r := memory.NewRouter(eng, hs, nil, nil)

	g := llm.NewGateway(llm.NewStubProvider(), nil)
	tts := voice.NewStubTTS()
	hist := NewMemoryHistoryStore()
	tr := telemetry.NewTracer(telemetry.NewMemorySink(), telemetry.Discard())
	o := NewOrchestrator(r, g, tts, hist, tr, nil)
	o.CallerID = "c1"
	o.ConvoID = "conv1"
	return o
}

func collect(events <-chan Event) []Event {
	var out []Event
	for e := range events {
		out = append(out, e)
	}
	return out
}

func TestOrchestrator_Tier1AnswerNoLLM(t *testing.T) {
	o := buildOrchestrator(t)
	events := make(chan Event, 64)
	go func() {
		_, err := o.Turn(context.Background(), "What's the test card number for Stripe?", events)
		if err != nil {
			t.Errorf("turn: %v", err)
		}
		close(events)
	}()
	all := collect(events)

	var sawTier1, sawAudio, sawDone bool
	for _, e := range all {
		switch e.Type {
		case EventTierDecision:
			if e.Tier == memory.Tier1 {
				sawTier1 = true
			}
		case EventAudio:
			sawAudio = true
		case EventSpeechDone:
			sawDone = true
		case EventTextDelta:
			t.Errorf("tier 1 should not emit text deltas (got %q)", e.Text)
		}
	}
	if !sawTier1 || !sawAudio || !sawDone {
		t.Fatalf("missing events: tier1=%v audio=%v done=%v", sawTier1, sawAudio, sawDone)
	}
}

func TestOrchestrator_Tier23StreamsLLM(t *testing.T) {
	o := buildOrchestrator(t)
	events := make(chan Event, 128)
	resultCh := make(chan *TurnResult, 1)
	go func() {
		r, err := o.Turn(context.Background(), "How does subscription proration work?", events)
		if err != nil {
			t.Errorf("turn: %v", err)
		}
		resultCh <- r
		close(events)
	}()
	all := collect(events)
	res := <-resultCh

	var sawTier23, sawDelta, sawAudio bool
	for _, e := range all {
		if e.Type == EventTierDecision && e.Tier == memory.Tier23 {
			sawTier23 = true
		}
		if e.Type == EventTextDelta {
			sawDelta = true
		}
		if e.Type == EventAudio {
			sawAudio = true
		}
	}
	if !sawTier23 || !sawDelta || !sawAudio {
		t.Fatalf("missing: tier23=%v delta=%v audio=%v", sawTier23, sawDelta, sawAudio)
	}
	if !res.UsedLLM {
		t.Fatal("UsedLLM should be true")
	}
	if len(res.ChunksUsed) == 0 {
		t.Fatal("expected ChunksUsed populated")
	}
}

func TestOrchestrator_HistoryPersistedAcrossTurns(t *testing.T) {
	o := buildOrchestrator(t)
	events := make(chan Event, 128)
	go func() {
		_, _ = o.Turn(context.Background(), "What's the test card number for Stripe?", events)
		close(events)
	}()
	for range events {
	}
	hist, err := o.History.LoadHistory(context.Background(), "conv1", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(hist) != 2 {
		t.Fatalf("want 2 turns persisted, got %d", len(hist))
	}
	if hist[1].Tier != memory.Tier1 {
		t.Fatalf("assistant turn should be tier 1, got %d", hist[1].Tier)
	}
}

func TestOrchestrator_StateMachine(t *testing.T) {
	o := buildOrchestrator(t)
	if o.State() != StateIdle {
		t.Fatal("initial state must be idle")
	}
	o.SetState(StateListening)
	if o.State() != StateListening {
		t.Fatal("transition failed")
	}
}
