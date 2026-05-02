package voice

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"

	"github.com/coder/websocket"
)

// DeepgramSTT is a streaming Deepgram Nova-3 client. Configuration matches
// spec section 7. The wire shape: client sends raw PCM frames as binary
// messages; server returns JSON transcripts as text messages.
type DeepgramSTT struct {
	APIKey string
	Model  string
	// Endpointing is the silence duration (ms) before Deepgram emits a final.
	Endpointing   int
	SampleRate    int
	BaseURL       string // override for tests
	InterimResult bool
}

// NewDeepgramSTT constructs a Deepgram client matching spec defaults.
func NewDeepgramSTT(apiKey string) *DeepgramSTT {
	return &DeepgramSTT{
		APIKey:        apiKey,
		Model:         "nova-3",
		Endpointing:   300,
		SampleRate:    16000,
		BaseURL:       "wss://api.deepgram.com",
		InterimResult: true,
	}
}

func (d *DeepgramSTT) Name() string { return "deepgram" }

func (d *DeepgramSTT) wsURL() string {
	v := url.Values{}
	v.Set("model", d.Model)
	v.Set("language", "en-US")
	v.Set("encoding", "linear16")
	v.Set("sample_rate", fmt.Sprintf("%d", d.SampleRate))
	v.Set("channels", "1")
	v.Set("endpointing", fmt.Sprintf("%d", d.Endpointing))
	v.Set("interim_results", fmt.Sprintf("%t", d.InterimResult))
	v.Set("smart_format", "false")
	return d.BaseURL + "/v1/listen?" + v.Encode()
}

func (d *DeepgramSTT) Recognize(ctx context.Context, in <-chan AudioFrame) (<-chan Transcript, error) {
	header := http.Header{}
	header.Set("Authorization", "Token "+d.APIKey)
	conn, _, err := websocket.Dial(ctx, d.wsURL(), &websocket.DialOptions{HTTPHeader: header})
	if err != nil {
		return nil, fmt.Errorf("deepgram dial: %w", err)
	}
	out := make(chan Transcript, 8)
	// Audio writer.
	go func() {
		defer conn.Close(websocket.StatusNormalClosure, "audio done")
		for {
			select {
			case <-ctx.Done():
				return
			case f, ok := <-in:
				if !ok {
					return
				}
				if err := conn.Write(ctx, websocket.MessageBinary, f.PCM); err != nil {
					return
				}
			}
		}
	}()
	// Transcript reader.
	go func() {
		defer close(out)
		for {
			typ, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			if typ != websocket.MessageText {
				continue
			}
			var msg struct {
				Type    string `json:"type"`
				IsFinal bool   `json:"is_final"`
				Channel struct {
					Alternatives []struct {
						Transcript string  `json:"transcript"`
						Confidence float64 `json:"confidence"`
					} `json:"alternatives"`
				} `json:"channel"`
			}
			if err := json.Unmarshal(data, &msg); err != nil {
				continue
			}
			if len(msg.Channel.Alternatives) == 0 {
				continue
			}
			alt := msg.Channel.Alternatives[0]
			if alt.Transcript == "" {
				continue
			}
			select {
			case <-ctx.Done():
				return
			case out <- Transcript{Text: alt.Transcript, IsFinal: msg.IsFinal, Confidence: alt.Confidence}:
			}
		}
	}()
	return out, nil
}
