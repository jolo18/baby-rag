package chunker

import (
	"strings"
	"testing"
)

func TestParseMarkdown_BasicBlocks(t *testing.T) {
	md := "# Heading\n\nSome prose.\n\n```go\nfunc main(){}\n```\n\nMore prose."
	blocks := ParseMarkdown(md)
	if len(blocks) != 4 {
		t.Fatalf("want 4 blocks, got %d", len(blocks))
	}
	if blocks[0].Type != "heading" || blocks[0].Content != "Heading" {
		t.Errorf("heading: %+v", blocks[0])
	}
	if blocks[2].Type != "code" || blocks[2].Lang != "go" {
		t.Errorf("code: %+v", blocks[2])
	}
	if !strings.Contains(blocks[2].Content, "func main") {
		t.Errorf("code body: %q", blocks[2].Content)
	}
}

func TestChunk_CodeNeverSplit(t *testing.T) {
	// Construct a long doc where the code block alone would exceed target.
	long := strings.Repeat("a b c d ", 500) // ~4000 chars ~1000 tokens
	md := "# X\n\nintro\n\n```py\n" + long + "```\n"
	chunks := Chunk(md, "u", "id", Options{TargetTokens: 100, MaxTokens: 200, Overlap: 0})
	for _, c := range chunks {
		// The code block should appear in exactly one chunk, intact.
		count := strings.Count(c.Content, "```py")
		if count > 1 {
			t.Errorf("code split across chunk: %q", c.Content)
		}
	}
	// Find the chunk containing the code.
	var found bool
	for _, c := range chunks {
		if strings.Contains(c.Content, long) {
			found = true
		}
	}
	if !found {
		t.Fatal("code block missing or fragmented")
	}
}

func TestChunk_SectionPathInherits(t *testing.T) {
	md := "# Top\n\nintro\n\n## Sub A\n\ndetail A\n\n## Sub B\n\ndetail B\n"
	chunks := Chunk(md, "u", "id", DefaultOptions())
	if len(chunks) < 2 {
		t.Fatalf("want at least 2, got %d", len(chunks))
	}
	for _, c := range chunks {
		if len(c.SectionPath) == 0 {
			t.Errorf("missing section path for chunk %s", c.ID)
		}
	}
}

func TestEstimateTokens(t *testing.T) {
	if got := EstimateTokens("abcd"); got != 1 {
		t.Errorf("want 1, got %d", got)
	}
	if got := EstimateTokens(""); got != 0 {
		t.Errorf("empty -> 0, got %d", got)
	}
}

func TestHeadingLevel(t *testing.T) {
	cases := map[string]int{
		"# H":     1,
		"## H":    2,
		"###### H": 6,
		"#######":  0,
		"no head":  0,
	}
	for in, want := range cases {
		if got := headingLevel(in); got != want {
			t.Errorf("headingLevel(%q)=%d want %d", in, got, want)
		}
	}
}
