package voice

import "testing"

func TestClauseStreamer_FlushesAtPeriod(t *testing.T) {
	c := NewClauseStreamer()
	if got := c.Push("Hello world"); len(got) != 0 {
		t.Fatalf("no boundary yet, got %v", got)
	}
	out := c.Push(". Next sentence")
	if len(out) != 1 || out[0] != "Hello world." {
		t.Fatalf("got %v", out)
	}
	if rem := c.Flush(); rem != "Next sentence" {
		t.Fatalf("flush remainder=%q", rem)
	}
}

func TestClauseStreamer_FlushesAtComma(t *testing.T) {
	c := NewClauseStreamer()
	out := c.Push("First clause, second clause continues")
	if len(out) != 1 || out[0] != "First clause," {
		t.Fatalf("got %v", out)
	}
}

func TestClauseStreamer_DoesNotSplitOnNumber(t *testing.T) {
	c := NewClauseStreamer()
	if got := c.Push("Total is $4.99 due"); len(got) != 0 {
		t.Fatalf("$4.99 should not be a boundary, got %v", got)
	}
	out := c.Push(" today.")
	if len(out) != 1 || out[0] != "Total is $4.99 due today." {
		t.Fatalf("got %v", out)
	}
}

func TestClauseStreamer_RespectsMinLen(t *testing.T) {
	c := NewClauseStreamer()
	// "Hi." is 3 chars < MinClauseLen so should not flush.
	if got := c.Push("Hi."); len(got) != 0 {
		t.Fatalf("short text should buffer, got %v", got)
	}
}

func TestClauseStreamer_MultipleInOneCall(t *testing.T) {
	c := NewClauseStreamer()
	out := c.Push("First sentence. Second sentence! Third part?")
	if len(out) != 3 {
		t.Fatalf("want 3 clauses, got %v", out)
	}
}

func TestIsClauseBoundary(t *testing.T) {
	cases := []struct {
		in   string
		want bool
	}{
		{"Hello world.", true},
		{"trailing space and period.", true},
		{"4.99", false},
		{"end? ", true},
		{"middle, ", true},
		{"no terminator here", false},
	}
	for _, c := range cases {
		if got := IsClauseBoundary(c.in); got != c.want {
			t.Errorf("IsClauseBoundary(%q)=%v want %v", c.in, got, c.want)
		}
	}
}
