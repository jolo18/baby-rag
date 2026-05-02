package memory

import (
	"crypto/sha1"
	"encoding/hex"
	"strings"
	"unicode"
)

// Normalize lowers, strips punctuation (except hyphens inside tokens),
// and collapses whitespace. It is the canonical form used for both
// hash-based exact matching and tokenization.
func Normalize(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	prevSpace := true
	for _, r := range s {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			b.WriteRune(unicode.ToLower(r))
			prevSpace = false
		case r == '-' || r == '_':
			// Keep word-internal connectors only.
			if !prevSpace {
				b.WriteRune(r)
			}
		case r == '\'' || r == '’':
			// Apostrophes are dropped without inserting a space ("what's" -> "whats").
		default:
			if !prevSpace {
				b.WriteByte(' ')
				prevSpace = true
			}
		}
	}
	return strings.TrimSpace(b.String())
}

// Tokens splits the normalized form on whitespace.
func Tokens(s string) []string {
	n := Normalize(s)
	if n == "" {
		return nil
	}
	return strings.Fields(n)
}

// HashQuery returns the sha1 hex of the normalized query, used as a
// Tier 1 exact-match key.
func HashQuery(s string) string {
	sum := sha1.Sum([]byte(Normalize(s)))
	return hex.EncodeToString(sum[:])
}
