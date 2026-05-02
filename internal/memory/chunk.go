package memory

// Chunk is a passage of corpus content, ~400 tokens, with embedding and FTS.
type Chunk struct {
	ID          string    `json:"id"`
	SourceURL   string    `json:"source_url"`
	SourceType  string    `json:"source_type"` // 'docs','api_ref','changelog','so'
	Title       string    `json:"title"`
	SectionPath []string  `json:"section_path"`
	Content     string    `json:"content"`
	CodeBlocks  []CodeBlock `json:"code_blocks,omitempty"`
	TokenCount  int       `json:"token_count"`
	Embedding   []float32 `json:"-"`
	Version     int       `json:"version"`
}

// CodeBlock is a fenced code block lifted from a chunk.
type CodeBlock struct {
	Language string `json:"language"`
	Code     string `json:"code"`
}

// SearchResult is a scored chunk returned by retrieval.
type SearchResult struct {
	Chunk *Chunk
	Score float64
	// Components for explainability / eval debugging.
	BM25Rank  int
	DenseRank int
}
