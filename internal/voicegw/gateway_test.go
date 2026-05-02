package voicegw

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/jolo18/baby-rag/internal/llm"
	"github.com/jolo18/baby-rag/internal/memory"
	"github.com/jolo18/baby-rag/internal/orchestrator"
	"github.com/jolo18/baby-rag/internal/telemetry"
	"github.com/jolo18/baby-rag/internal/voice"
)

func buildOrchFactory(t *testing.T, finalText string) func(string, string) *orchestrator.Orchestrator {
	t.Helper()
	estore := memory.NewMemoryEngramStore()
	_ = estore.PutEntry(context.Background(), &memory.FAQEntry{
		ID: "test_card_basics", Keywords: []string{"test card"},
		CanonicalQuery: "What's the test card number for Stripe?",
		Answer:         "Use 4242 4242 4242 4242.", VoiceAnswer: "Use four two four two repeated four times.",
	})
	eng := memory.NewEngram(estore)
	emb := memory.NewHashEmbedder(64)
	cs := memory.NewInMemoryChunkStore()
	hs := memory.NewHybridSearcher(cs, emb)
	r := memory.NewRouter(eng, hs, nil, nil)
	g := llm.NewGateway(llm.NewStubProvider(), nil)
	tts := voice.NewStubTTS()
	hist := orchestrator.NewMemoryHistoryStore()
	tr := telemetry.NewTracer(telemetry.NewMemorySink(), telemetry.Discard())
	return func(callerID, convoID string) *orchestrator.Orchestrator {
		o := orchestrator.NewOrchestrator(r, g, tts, hist, tr, nil)
		o.CallerID = callerID
		o.ConvoID = convoID
		return o
	}
}

func TestGateway_HandshakeAndTier1Turn(t *testing.T) {
	factory := buildOrchFactory(t, "What's the test card number for Stripe?")
	stt := &voice.StubSTT{Script: []voice.ScriptedTranscript{
		{Delay: 5 * time.Millisecond, Text: "What's the test card number for Stripe?", IsFinal: true},
	}}
	gw := NewGateway(GatewayConfig{
		STT:                 stt,
		TTS:                 voice.NewStubTTS(),
		OrchestratorFactory: factory,
	})

	ts := httptest.NewServer(gw.Handler())
	defer ts.Close()

	wsURL := "ws://" + strings.TrimPrefix(ts.URL, "http://") + "/"
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	conn, _, err := websocket.Dial(ctx, wsURL, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close(websocket.StatusNormalClosure, "test done")

	// Send hello.
	hello := []byte(`{"type":"hello","caller_id":"c1","conversation_id":"conv1"}`)
	if err := conn.Write(ctx, websocket.MessageText, hello); err != nil {
		t.Fatal(err)
	}

	// Send a single audio frame so the STT sees input (script ignores frames).
	if err := conn.Write(ctx, websocket.MessageBinary, make([]byte, 320)); err != nil {
		t.Fatal(err)
	}

	// Read messages until we see speech_done.
	var sawReady, sawTier, sawDone bool
	for !sawDone {
		typ, data, err := conn.Read(ctx)
		if err != nil {
			t.Fatalf("read: %v (sawReady=%v sawTier=%v sawDone=%v)", err, sawReady, sawTier, sawDone)
		}
		if typ == websocket.MessageBinary {
			continue
		}
		var m map[string]any
		_ = json.Unmarshal(data, &m)
		switch m["type"] {
		case "ready":
			sawReady = true
		case "tier_decision":
			sawTier = true
			if int(m["tier"].(float64)) != memory.Tier1 {
				t.Errorf("expected tier 1, got %v", m["tier"])
			}
		case "speech_done":
			sawDone = true
		}
	}
	if !sawReady || !sawTier {
		t.Fatalf("missed events: ready=%v tier=%v", sawReady, sawTier)
	}
}

func TestGateway_RejectsBadHello(t *testing.T) {
	gw := NewGateway(GatewayConfig{
		STT:                 &voice.StubSTT{},
		TTS:                 voice.NewStubTTS(),
		OrchestratorFactory: buildOrchFactory(t, ""),
	})
	ts := httptest.NewServer(gw.Handler())
	defer ts.Close()
	wsURL := "ws://" + strings.TrimPrefix(ts.URL, "http://") + "/"
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	conn, _, err := websocket.Dial(ctx, wsURL, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close(websocket.StatusNormalClosure, "")
	if err := conn.Write(ctx, websocket.MessageText, []byte(`{"type":"hello"}`)); err != nil {
		t.Fatal(err)
	}
	// Server should close the connection.
	if _, _, err := conn.Read(ctx); err == nil {
		t.Fatal("expected close after bad hello")
	}
}
