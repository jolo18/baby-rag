// Package chunker implements a code-block-aware Markdown chunker. Generic
// recursive splitters fragment fenced code blocks and destroy retrieval
// quality on developer docs (spec section 5).
package chunker

import (
	"strings"

	"github.com/jolo18/baby-rag/internal/memory"
)

// Options configures chunk sizing.
type Options struct {
	TargetTokens int // soft target per chunk
	MaxTokens    int // hard cap
	Overlap      int // tokens to repeat between adjacent chunks
}

// DefaultOptions matches spec section 5: 400-token target, 800 hard max, 50 overlap.
func DefaultOptions() Options { return Options{TargetTokens: 400, MaxTokens: 800, Overlap: 50} }

// Block is a parsed markdown block.
type Block struct {
	Type    string // "heading","prose","code"
	Level   int    // for headings
	Content string // raw text
	Lang    string // for code
}

// ParseMarkdown splits markdown into ordered blocks. Fenced code blocks
// (``` lang ... ```) are kept atomic.
func ParseMarkdown(md string) []Block {
	var blocks []Block
	lines := strings.Split(md, "\n")
	i := 0
	for i < len(lines) {
		line := lines[i]
		trim := strings.TrimSpace(line)
		// Code fence.
		if strings.HasPrefix(trim, "```") {
			lang := strings.TrimPrefix(trim, "```")
			i++
			var body strings.Builder
			for i < len(lines) {
				if strings.HasPrefix(strings.TrimSpace(lines[i]), "```") {
					i++
					break
				}
				body.WriteString(lines[i])
				body.WriteByte('\n')
				i++
			}
			blocks = append(blocks, Block{Type: "code", Lang: lang, Content: body.String()})
			continue
		}
		// Heading.
		if h := headingLevel(line); h > 0 {
			blocks = append(blocks, Block{Type: "heading", Level: h, Content: strings.TrimLeft(strings.TrimPrefix(line, strings.Repeat("#", h)), " ")})
			i++
			continue
		}
		// Blank-line separates paragraphs; collect prose until next blank or special.
		if trim == "" {
			i++
			continue
		}
		var para strings.Builder
		for i < len(lines) {
			t := strings.TrimSpace(lines[i])
			if t == "" || strings.HasPrefix(t, "```") || headingLevel(lines[i]) > 0 {
				break
			}
			para.WriteString(lines[i])
			para.WriteByte('\n')
			i++
		}
		blocks = append(blocks, Block{Type: "prose", Content: strings.TrimRight(para.String(), "\n")})
	}
	return blocks
}

func headingLevel(line string) int {
	n := 0
	for _, r := range line {
		if r == '#' {
			n++
			if n > 6 {
				return 0
			}
			continue
		}
		if r == ' ' && n > 0 {
			return n
		}
		return 0
	}
	return 0
}

// EstimateTokens approximates token count (chars/4).
func EstimateTokens(s string) int { return (len(s) + 3) / 4 }

// Chunk splits the markdown into Chunks honoring code-block atomicity and
// section path inheritance.
func Chunk(md, sourceURL, sourceID string, opts Options) []*memory.Chunk {
	blocks := ParseMarkdown(md)
	// Walk blocks, maintaining a heading-stack for section path.
	type bld struct {
		title       string
		path        []string
		buf         []Block
		toks        int
		hasCode     bool
		idx         int
	}
	var current bld
	var sections []*bld
	flushCurrent := func() {
		if current.toks == 0 && len(current.buf) == 0 {
			return
		}
		cp := current
		sections = append(sections, &cp)
	}

	headingStack := []string{}
	currentTitle := ""
	for _, b := range blocks {
		switch b.Type {
		case "heading":
			// Promote stack to depth = level.
			if b.Level <= len(headingStack) {
				headingStack = headingStack[:b.Level-1]
			}
			headingStack = append(headingStack, b.Content)
			currentTitle = b.Content
			flushCurrent()
			current = bld{title: currentTitle, path: append([]string(nil), headingStack...)}
		default:
			tk := EstimateTokens(b.Content)
			// Code blocks atomic: if adding would exceed MaxTokens and we
			// have content, flush first.
			if (b.Type == "code") && current.toks > 0 && current.toks+tk > opts.MaxTokens {
				flushCurrent()
				current = bld{title: currentTitle, path: append([]string(nil), headingStack...)}
			}
			// Soft target: flush when beyond target on a non-code boundary.
			if b.Type == "prose" && current.toks > opts.TargetTokens {
				flushCurrent()
				current = bld{title: currentTitle, path: append([]string(nil), headingStack...)}
			}
			current.buf = append(current.buf, b)
			current.toks += tk
			if b.Type == "code" {
				current.hasCode = true
			}
		}
	}
	flushCurrent()

	chunks := make([]*memory.Chunk, 0, len(sections))
	for i, sec := range sections {
		var content strings.Builder
		var codes []memory.CodeBlock
		for _, b := range sec.buf {
			if b.Type == "code" {
				content.WriteString("```")
				content.WriteString(b.Lang)
				content.WriteByte('\n')
				content.WriteString(b.Content)
				content.WriteString("```\n\n")
				codes = append(codes, memory.CodeBlock{Language: b.Lang, Code: b.Content})
			} else {
				content.WriteString(b.Content)
				content.WriteString("\n\n")
			}
		}
		text := strings.TrimSpace(content.String())
		if text == "" {
			continue
		}
		c := &memory.Chunk{
			ID:          sourceID + "_" + itoa(i),
			SourceURL:   sourceURL,
			SourceType:  "docs",
			Title:       sec.title,
			SectionPath: sec.path,
			Content:     text,
			CodeBlocks:  codes,
			TokenCount:  EstimateTokens(text),
			Version:     1,
		}
		chunks = append(chunks, c)
	}
	return chunks
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var buf [12]byte
	pos := len(buf)
	for i > 0 {
		pos--
		buf[pos] = byte('0' + i%10)
		i /= 10
	}
	return string(buf[pos:])
}
