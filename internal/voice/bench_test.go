package voice

import (
	"strings"
	"testing"
)

// BenchmarkClauseStreamer_TypicalAnswer measures the cost of clause boundary
// detection for an answer-shaped string. This sits on the LLM token -> TTS
// hot path; budget is microseconds.
func BenchmarkClauseStreamer_TypicalAnswer(b *testing.B) {
	prefix := "Per the Webhooks Best Practices doc, "
	body := "you should use the raw request body, not the parsed JSON. "
	tail := "In Express, mount express.raw on the webhook route."
	full := prefix + strings.Repeat(body, 4) + tail

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		c := NewClauseStreamer()
		// Simulate streamed chunks of 4 chars at a time.
		for j := 0; j < len(full); j += 4 {
			end := j + 4
			if end > len(full) {
				end = len(full)
			}
			c.Push(full[j:end])
		}
		c.Flush()
	}
}

func BenchmarkMulawDecode(b *testing.B) {
	in := make([]byte, 320)
	for i := range in {
		in[i] = byte(i)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = MulawDecode(in)
	}
}

func BenchmarkResample8To16(b *testing.B) {
	in := make([]int16, 80)
	for i := range in {
		in[i] = int16(i * 100)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = Resample(in, 8000, 16000)
	}
}
