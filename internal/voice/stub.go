package voice

import (
	"context"
	"strings"
	"time"
)

// StubSTT emits Transcripts produced from a script. Useful for the eval
// harness and for unit tests of the orchestrator.
type StubSTT struct {
	// Script is a sequence of (delay, text, isFinal) entries. Delays
	// simulate the time between speaking chunks. The recognizer drains
	// the input audio channel without inspecting frames.
	Script []ScriptedTranscript
}

type ScriptedTranscript struct {
	Delay   time.Duration
	Text    string
	IsFinal bool
}

func (s *StubSTT) Name() string { return "stub-stt" }

func (s *StubSTT) Recognize(ctx context.Context, in <-chan AudioFrame) (<-chan Transcript, error) {
	out := make(chan Transcript, 8)
	go func() {
		defer close(out)
		// Drain input concurrently.
		drainDone := make(chan struct{})
		go func() {
			for range in {
			}
			close(drainDone)
		}()
		for _, e := range s.Script {
			select {
			case <-ctx.Done():
				return
			case <-time.After(e.Delay):
			}
			select {
			case <-ctx.Done():
				return
			case out <- Transcript{Text: e.Text, IsFinal: e.IsFinal, Confidence: 0.95}:
			}
		}
		<-drainDone
	}()
	return out, nil
}

// StubTTS converts each text fragment to a fixed-size PCM frame so we can
// measure latency end-to-end without a real synthesizer.
type StubTTS struct {
	SampleRate int
	BytesPer   int
	Latency    time.Duration
}

func NewStubTTS() *StubTTS { return &StubTTS{SampleRate: 16000, BytesPer: 1280, Latency: 0} }

func (t *StubTTS) Name() string { return "stub-tts" }

func (t *StubTTS) Speak(ctx context.Context, text <-chan string) (<-chan AudioFrame, error) {
	out := make(chan AudioFrame, 4)
	go func() {
		defer close(out)
		for {
			select {
			case <-ctx.Done():
				return
			case s, ok := <-text:
				if !ok {
					out <- AudioFrame{Final: true, SampleRate: t.SampleRate}
					return
				}
				if t.Latency > 0 {
					select {
					case <-ctx.Done():
						return
					case <-time.After(t.Latency):
					}
				}
				// Frame size scales with text length to keep tests deterministic.
				n := t.BytesPer
				if n <= 0 {
					n = 16
				}
				if l := len(strings.TrimSpace(s)); l > 0 {
					n = n + l*4
				}
				out <- AudioFrame{PCM: make([]byte, n), SampleRate: t.SampleRate}
			}
		}
	}()
	return out, nil
}

// EnergyVAD is a tiny VAD that flags frames whose mean absolute value
// exceeds a threshold. It's not Silero but is enough to integrate the
// turn-taking state machine.
type EnergyVAD struct {
	Threshold int
}

func NewEnergyVAD() *EnergyVAD { return &EnergyVAD{Threshold: 600} }

func (v *EnergyVAD) Detect(frame []byte, _ int) bool {
	if len(frame) < 2 {
		return false
	}
	var sum int64
	n := len(frame) / 2
	for i := 0; i < n; i++ {
		s := int16(frame[2*i]) | int16(frame[2*i+1])<<8
		if s < 0 {
			s = -s
		}
		sum += int64(s)
	}
	return int(sum/int64(n)) > v.Threshold
}

func (v *EnergyVAD) Reset() {}
