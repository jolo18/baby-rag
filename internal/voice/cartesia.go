package voice

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"

	"github.com/coder/websocket"
)

// CartesiaTTS streams text to the Cartesia Sonic synthesizer over a WebSocket.
// Wire format (per spec section 7): JSON requests carrying text fragments,
// responses are JSON envelopes with base64 PCM 16kHz mono frames.
type CartesiaTTS struct {
	APIKey     string
	VoiceID    string
	Model      string
	BaseURL    string
	SampleRate int
}

func NewCartesiaTTS(apiKey, voiceID string) *CartesiaTTS {
	return &CartesiaTTS{
		APIKey:     apiKey,
		VoiceID:    voiceID,
		Model:      "sonic-english",
		BaseURL:    "wss://api.cartesia.ai",
		SampleRate: 16000,
	}
}

func (c *CartesiaTTS) Name() string { return "cartesia" }

type cartesiaReq struct {
	ContextID    string         `json:"context_id"`
	ModelID      string         `json:"model_id"`
	Voice        map[string]any `json:"voice"`
	Transcript   string         `json:"transcript"`
	Continue     bool           `json:"continue"`
	OutputFormat map[string]any `json:"output_format"`
	Language     string         `json:"language"`
}

type cartesiaResp struct {
	Type    string `json:"type"`
	Data    string `json:"data"` // base64 PCM
	Done    bool   `json:"done"`
	Message string `json:"message,omitempty"`
}

func (c *CartesiaTTS) Speak(ctx context.Context, text <-chan string) (<-chan AudioFrame, error) {
	v := url.Values{}
	v.Set("api_key", c.APIKey)
	v.Set("cartesia_version", "2024-11-13")
	conn, _, err := websocket.Dial(ctx, c.BaseURL+"/tts/websocket?"+v.Encode(), nil)
	if err != nil {
		return nil, fmt.Errorf("cartesia dial: %w", err)
	}

	out := make(chan AudioFrame, 8)

	// Writer: fragment requests until input closes, then send a continue=false sentinel.
	go func() {
		ctxID := newContextID()
		for {
			select {
			case <-ctx.Done():
				return
			case s, ok := <-text:
				if !ok {
					_ = conn.Write(ctx, websocket.MessageText, mustJSON(cartesiaReq{
						ContextID:    ctxID,
						ModelID:      c.Model,
						Transcript:   "",
						Continue:     false,
						Voice:        map[string]any{"mode": "id", "id": c.VoiceID},
						OutputFormat: map[string]any{"container": "raw", "encoding": "pcm_s16le", "sample_rate": c.SampleRate},
						Language:     "en",
					}))
					return
				}
				_ = conn.Write(ctx, websocket.MessageText, mustJSON(cartesiaReq{
					ContextID:    ctxID,
					ModelID:      c.Model,
					Transcript:   s,
					Continue:     true,
					Voice:        map[string]any{"mode": "id", "id": c.VoiceID},
					OutputFormat: map[string]any{"container": "raw", "encoding": "pcm_s16le", "sample_rate": c.SampleRate},
					Language:     "en",
				}))
			}
		}
	}()

	// Reader: collect audio frames.
	go func() {
		defer close(out)
		defer conn.Close(websocket.StatusNormalClosure, "tts done")
		for {
			_, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			var resp cartesiaResp
			if err := json.Unmarshal(data, &resp); err != nil {
				continue
			}
			switch resp.Type {
			case "chunk":
				pcm, err := b64decode(resp.Data)
				if err != nil {
					continue
				}
				select {
				case <-ctx.Done():
					return
				case out <- AudioFrame{PCM: pcm, SampleRate: c.SampleRate}:
				}
			case "done":
				out <- AudioFrame{Final: true, SampleRate: c.SampleRate}
				return
			case "error":
				return
			}
		}
	}()

	return out, nil
}

func mustJSON(v any) []byte {
	b, _ := json.Marshal(v)
	return b
}

func newContextID() string {
	// Cheap, opaque context ID; quality of randomness isn't security-relevant here.
	return fmt.Sprintf("ctx-%d", contextIDCounter.Add(1))
}
