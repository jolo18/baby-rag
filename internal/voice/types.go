// Package voice defines the speech I/O abstractions: STT, TTS, VAD, and the
// clause-boundary streaming sink that paces the LLM output to the TTS engine.
package voice

import (
	"context"
)

// AudioFrame is a chunk of PCM s16le audio at the configured sample rate.
type AudioFrame struct {
	PCM        []byte
	SampleRate int
	Final      bool // marks end-of-stream
}

// Transcript is a recognizer result.
type Transcript struct {
	Text       string
	IsFinal    bool
	Confidence float64
}

// STT is a streaming speech-to-text recognizer.
type STT interface {
	// Recognize consumes audio frames and emits transcripts on the returned
	// channel. It returns when in is closed or ctx is cancelled.
	Recognize(ctx context.Context, in <-chan AudioFrame) (<-chan Transcript, error)
	Name() string
}

// TTS is a streaming text-to-speech synthesizer.
type TTS interface {
	// Speak consumes text fragments (clause-sized) and emits PCM audio.
	Speak(ctx context.Context, text <-chan string) (<-chan AudioFrame, error)
	Name() string
}

// VAD is a voice-activity detector that classifies frames as speech/silence.
type VAD interface {
	// Detect returns true when the frame contains speech.
	Detect(frame []byte, sampleRate int) bool
	Reset()
}
