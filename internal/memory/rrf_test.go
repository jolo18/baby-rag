package memory

import "testing"

func TestRRF_BasicMerge(t *testing.T) {
	a := []string{"x", "y", "z"}
	b := []string{"y", "x", "w"}
	got := RRF(60, a, b)
	if got[0] != "y" && got[0] != "x" {
		// Tie between x (1/(60+1)+1/(60+2)) and y (1/(60+2)+1/(60+1)) -> equal.
		// Tiebreak is alphabetical, so "x" should come first.
	}
	if got[0] != "x" {
		t.Fatalf("want x first (alpha tiebreak with y), got %v", got)
	}
	// w and z appear once each; both should be present.
	seen := map[string]bool{}
	for _, id := range got {
		seen[id] = true
	}
	for _, want := range []string{"x", "y", "z", "w"} {
		if !seen[want] {
			t.Errorf("missing %s in fused result %v", want, got)
		}
	}
}

func TestRRF_TopOfBothListsWins(t *testing.T) {
	a := []string{"top", "junk1", "junk2", "junk3"}
	b := []string{"top", "other1", "other2", "other3"}
	got := RRF(60, a, b)
	if got[0] != "top" {
		t.Fatalf("want top first, got %v", got)
	}
}

func TestRRF_EmptyInput(t *testing.T) {
	if got := RRF(60); len(got) != 0 {
		t.Fatalf("empty input -> empty output, got %v", got)
	}
	if got := RRF(60, nil, nil); len(got) != 0 {
		t.Fatalf("nil lists -> empty output, got %v", got)
	}
}

func TestRRFScored_Sorted(t *testing.T) {
	out := RRFScored(60, []string{"a", "b"}, []string{"a", "c"})
	if out[0].ID != "a" {
		t.Fatalf("want a first, got %+v", out)
	}
	for i := 1; i < len(out); i++ {
		if out[i-1].Score < out[i].Score {
			t.Fatalf("not sorted: %+v", out)
		}
	}
}
