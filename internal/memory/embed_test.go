package memory

import (
	"context"
	"testing"
)

func TestHashEmbedder_Deterministic(t *testing.T) {
	e := NewHashEmbedder(64)
	ctx := context.Background()
	a, _ := e.Embed(ctx, []string{"hello world"})
	b, _ := e.Embed(ctx, []string{"hello world"})
	if len(a) != 1 || len(b) != 1 {
		t.Fatalf("len mismatch")
	}
	for i := range a[0] {
		if a[0][i] != b[0][i] {
			t.Fatalf("not deterministic at %d: %v vs %v", i, a[0][i], b[0][i])
		}
	}
}

func TestHashEmbedder_L2Normalized(t *testing.T) {
	e := NewHashEmbedder(64)
	out, _ := e.Embed(context.Background(), []string{"foo bar baz"})
	var sum float64
	for _, v := range out[0] {
		sum += float64(v) * float64(v)
	}
	if sum < 0.99 || sum > 1.01 {
		t.Fatalf("expected unit norm, got %v", sum)
	}
}

func TestCosineSimilarity_SameVector(t *testing.T) {
	e := NewHashEmbedder(64)
	out, _ := e.Embed(context.Background(), []string{"webhook signature"})
	if got := CosineSimilarity(out[0], out[0]); got < 0.99 || got > 1.01 {
		t.Fatalf("self-similarity should be 1, got %v", got)
	}
}

func TestCosineSimilarity_OverlapHigherThanDisjoint(t *testing.T) {
	e := NewHashEmbedder(256)
	out, _ := e.Embed(context.Background(), []string{
		"webhook signature verification",
		"webhook signature header",
		"refund a charge",
	})
	close := CosineSimilarity(out[0], out[1])
	far := CosineSimilarity(out[0], out[2])
	if close <= far {
		t.Fatalf("overlap docs should score higher: close=%v far=%v", close, far)
	}
}
