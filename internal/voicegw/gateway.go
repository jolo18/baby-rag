// Package voicegw is the WebSocket Voice Gateway: the bridge between
// browser/Twilio audio and the Orchestrator.
package voicegw

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/coder/websocket"

	"github.com/jolo18/baby-rag/internal/orchestrator"
	"github.com/jolo18/baby-rag/internal/telemetry"
	"github.com/jolo18/baby-rag/internal/voice"
)

// GatewayConfig configures the WebSocket Voice Gateway.
type GatewayConfig struct {
	STT    voice.STT
	TTS    voice.TTS
	VAD    voice.VAD
	Tracer *telemetry.Tracer
	Logger orchestrator.Logger
	// OrchestratorFactory builds a per-connection orchestrator. The gateway
	// supplies the caller_id and convo_id from the handshake message.
	OrchestratorFactory func(callerID, convoID string) *orchestrator.Orchestrator
	// HandshakeTimeout bounds how long we wait for the hello message.
	HandshakeTimeout time.Duration
}

// Gateway is the WebSocket bridge between the browser/Twilio and the
// orchestrator. It speaks the protocol described in spec section 8.
type Gateway struct {
	cfg GatewayConfig

	mu      sync.Mutex
	clients map[string]*clientSession
}

// NewGateway builds a Voice Gateway.
func NewGateway(cfg GatewayConfig) *Gateway {
	if cfg.HandshakeTimeout == 0 {
		cfg.HandshakeTimeout = 5 * time.Second
	}
	return &Gateway{cfg: cfg, clients: map[string]*clientSession{}}
}

// Handler returns an http.Handler that upgrades to WebSocket and pumps audio
// + JSON events. Mount on a route such as /ws.
func (g *Gateway) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, &websocket.AcceptOptions{
			InsecureSkipVerify: true, // demo; production sets origin allowlist
		})
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusInternalError, "internal error")
		ctx, cancel := context.WithCancel(r.Context())
		defer cancel()
		if err := g.serve(ctx, conn); err != nil {
			if !errors.Is(err, context.Canceled) {
				g.logf("error", "gateway serve: %v", err)
			}
		}
		conn.Close(websocket.StatusNormalClosure, "bye")
	})
}

func (g *Gateway) logf(level, format string, args ...any) {
	if g.cfg.Logger == nil {
		return
	}
	switch level {
	case "info":
		g.cfg.Logger.Info(fmt.Sprintf(format, args...))
	case "warn":
		g.cfg.Logger.Warn(fmt.Sprintf(format, args...))
	default:
		g.cfg.Logger.Error(fmt.Sprintf(format, args...))
	}
}

// clientSession is per-connection state.
type clientSession struct {
	callerID string
	convoID  string
	cancel   context.CancelFunc
	orch     *orchestrator.Orchestrator
}

// inbound JSON message from the client.
type clientMessage struct {
	Type           string `json:"type"`
	CallerID       string `json:"caller_id"`
	ConversationID string `json:"conversation_id"`
	JWT            string `json:"jwt,omitempty"`
}

// outbound JSON envelope.
type serverMessage struct {
	Type      string `json:"type"`
	Text      string `json:"text,omitempty"`
	Tier      int    `json:"tier,omitempty"`
	TierLabel string `json:"label,omitempty"`
	LatencyMs int    `json:"latency_ms,omitempty"`
	Chunks    []struct {
		ID    string   `json:"id"`
		Title string   `json:"title"`
		Path  []string `json:"section_path"`
	} `json:"chunks,omitempty"`
	Code    string `json:"code,omitempty"`
	Message string `json:"message,omitempty"`
}

func (g *Gateway) serve(ctx context.Context, conn *websocket.Conn) error {
	// 1) Handshake.
	hsCtx, cancel := context.WithTimeout(ctx, g.cfg.HandshakeTimeout)
	typ, payload, err := conn.Read(hsCtx)
	cancel()
	if err != nil {
		return fmt.Errorf("handshake read: %w", err)
	}
	if typ != websocket.MessageText {
		return errors.New("first frame must be JSON hello")
	}
	var hello clientMessage
	if err := json.Unmarshal(payload, &hello); err != nil {
		return fmt.Errorf("hello decode: %w", err)
	}
	if hello.Type != "hello" || hello.CallerID == "" || hello.ConversationID == "" {
		return errors.New("hello: missing fields")
	}

	// 2) Build per-connection orchestrator.
	if g.cfg.OrchestratorFactory == nil {
		return errors.New("gateway: no orchestrator factory configured")
	}
	orch := g.cfg.OrchestratorFactory(hello.CallerID, hello.ConversationID)
	sess := &clientSession{callerID: hello.CallerID, convoID: hello.ConversationID, orch: orch}
	g.mu.Lock()
	g.clients[hello.CallerID+"/"+hello.ConversationID] = sess
	g.mu.Unlock()
	defer func() {
		g.mu.Lock()
		delete(g.clients, hello.CallerID+"/"+hello.ConversationID)
		g.mu.Unlock()
	}()

	if err := writeJSON(ctx, conn, serverMessage{Type: "ready"}); err != nil {
		return err
	}

	// 3) Wire STT pipeline: client audio frames -> STT -> finals -> orchestrator.
	audioIn := make(chan voice.AudioFrame, 32)
	defer close(audioIn)

	if g.cfg.STT == nil {
		return errors.New("gateway: STT not configured")
	}
	transcripts, err := g.cfg.STT.Recognize(ctx, audioIn)
	if err != nil {
		return fmt.Errorf("stt: %w", err)
	}

	// Reader goroutine: forward client frames into audioIn, JSON control to a channel.
	clientCtl := make(chan clientMessage, 4)
	go func() {
		for {
			t, data, err := conn.Read(ctx)
			if err != nil {
				close(clientCtl)
				return
			}
			switch t {
			case websocket.MessageBinary:
				select {
				case <-ctx.Done():
					return
				case audioIn <- voice.AudioFrame{PCM: data, SampleRate: 16000}:
				}
			case websocket.MessageText:
				var m clientMessage
				_ = json.Unmarshal(data, &m)
				clientCtl <- m
			}
		}
	}()

	// Transcript pump: when we see a final, run a turn.
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case m, ok := <-clientCtl:
			if !ok {
				return nil
			}
			if m.Type == "barge_in" {
				// Cancel any in-flight turn.
				if sess.cancel != nil {
					sess.cancel()
				}
			}
		case tr, ok := <-transcripts:
			if !ok {
				return nil
			}
			if !tr.IsFinal {
				_ = writeJSON(ctx, conn, serverMessage{Type: "transcript_partial", Text: tr.Text})
				continue
			}
			_ = writeJSON(ctx, conn, serverMessage{Type: "transcript_final", Text: tr.Text})
			// Run a turn.
			turnCtx, cancel := context.WithCancel(ctx)
			sess.cancel = cancel
			go g.runTurn(turnCtx, conn, orch, tr.Text)
		}
	}
}

func (g *Gateway) runTurn(ctx context.Context, conn *websocket.Conn, orch *orchestrator.Orchestrator, query string) {
	events := make(chan orchestrator.Event, 64)
	go func() {
		defer close(events)
		_, err := orch.Turn(ctx, query, events)
		if err != nil {
			events <- orchestrator.Event{Type: orchestrator.EventError, Err: err}
		}
	}()
	for ev := range events {
		switch ev.Type {
		case orchestrator.EventTierDecision:
			_ = writeJSON(ctx, conn, serverMessage{Type: "tier_decision", Tier: ev.Tier, TierLabel: ev.TierLabel, LatencyMs: ev.LatencyMs})
		case orchestrator.EventRetrievedChunks:
			out := serverMessage{Type: "retrieved_chunks"}
			for _, c := range ev.Chunks {
				out.Chunks = append(out.Chunks, struct {
					ID    string   `json:"id"`
					Title string   `json:"title"`
					Path  []string `json:"section_path"`
				}{ID: c.Chunk.ID, Title: c.Chunk.Title, Path: c.Chunk.SectionPath})
			}
			_ = writeJSON(ctx, conn, out)
		case orchestrator.EventTextDelta:
			_ = writeJSON(ctx, conn, serverMessage{Type: "text_delta", Text: ev.Text})
		case orchestrator.EventAudio:
			_ = conn.Write(ctx, websocket.MessageBinary, ev.Audio.PCM)
		case orchestrator.EventSpeechDone:
			_ = writeJSON(ctx, conn, serverMessage{Type: "speech_done"})
		case orchestrator.EventError:
			msg := ""
			if ev.Err != nil {
				msg = ev.Err.Error()
			}
			_ = writeJSON(ctx, conn, serverMessage{Type: "error", Code: "turn_failed", Message: msg})
		}
	}
}

func writeJSON(ctx context.Context, conn *websocket.Conn, m serverMessage) error {
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	return conn.Write(ctx, websocket.MessageText, b)
}
