package voice

import (
	"strings"
	"unicode"
)

// MinClauseLen is the minimum buffered character count before we will flush
// a partial clause. Prevents fragmenting on numerals like "4.99".
const MinClauseLen = 8

// IsClauseBoundary reports whether s ends at a clause boundary that's safe to
// flush to TTS. The rule is: a sentence-ending or clause-internal punctuation
// at end-of-input (optionally followed by whitespace).
func IsClauseBoundary(s string) bool {
	end := len(s)
	for end > 0 && unicode.IsSpace(rune(s[end-1])) {
		end--
	}
	if end == 0 {
		return false
	}
	last := rune(s[end-1])
	switch last {
	case '.', '!', '?', ',', ';', ':':
		// Numeric "4.99" — period between digits — is not a boundary.
		if last == '.' && end >= 2 && unicode.IsDigit(rune(s[end-2])) && end == len(s) {
			return false
		}
		return true
	}
	return false
}

// ClauseStreamer buffers an incoming character stream and emits clause-sized
// fragments suitable for streaming TTS. Pacing matches spec section 6.
type ClauseStreamer struct {
	buf strings.Builder
}

// NewClauseStreamer returns a fresh streamer.
func NewClauseStreamer() *ClauseStreamer { return &ClauseStreamer{} }

// Push appends s and returns any newly available clauses (in order).
func (c *ClauseStreamer) Push(s string) []string {
	c.buf.WriteString(s)
	rest := c.buf.String()
	var out []string
	for {
		i := nextBoundary(rest)
		if i < 0 {
			break
		}
		clause := strings.TrimSpace(rest[:i])
		if clause != "" {
			out = append(out, clause)
		}
		rest = rest[i:]
	}
	c.buf.Reset()
	c.buf.WriteString(rest)
	return out
}

// Flush returns any remaining buffered text and resets the buffer.
func (c *ClauseStreamer) Flush() string {
	out := strings.TrimSpace(c.buf.String())
	c.buf.Reset()
	return out
}

// nextBoundary returns the first index > 0 in s such that s[:i] ends at a
// clause boundary. Returns -1 if none found.
func nextBoundary(s string) int {
	for i := MinClauseLen; i < len(s); i++ {
		ch := rune(s[i])
		if ch != '.' && ch != '!' && ch != '?' && ch != ',' && ch != ';' && ch != ':' {
			continue
		}
		// Need whitespace or EOS following (i+1).
		end := i + 1
		if end < len(s) && !unicode.IsSpace(rune(s[end])) {
			continue
		}
		// Skip numeric "4.99" — period between two digits.
		if ch == '.' && i > 0 && i+1 < len(s) && unicode.IsDigit(rune(s[i-1])) && unicode.IsDigit(rune(s[i+1])) {
			continue
		}
		return end
	}
	return -1
}
