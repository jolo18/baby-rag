package memory

import "testing"

func TestNormalize(t *testing.T) {
	cases := []struct {
		in, want string
	}{
		{"Hello, World!", "hello world"},
		{"  Multiple   Spaces  ", "multiple spaces"},
		{"foo-bar baz", "foo-bar baz"},
		{"!!!", ""},
		{"What's the test card number?", "whats the test card number"},
		{"3D-Secure", "3d-secure"},
	}
	for _, c := range cases {
		if got := Normalize(c.in); got != c.want {
			t.Errorf("Normalize(%q)=%q, want %q", c.in, got, c.want)
		}
	}
}

func TestTokens(t *testing.T) {
	got := Tokens("Test card NUMBER!")
	want := []string{"test", "card", "number"}
	if len(got) != len(want) {
		t.Fatalf("len mismatch: got %v want %v", got, want)
	}
	for i := range got {
		if got[i] != want[i] {
			t.Errorf("tok[%d]=%q want %q", i, got[i], want[i])
		}
	}
	if Tokens("") != nil {
		t.Fatal("empty input should yield nil tokens")
	}
}

func TestHashQuery_Stable(t *testing.T) {
	a := HashQuery("Test card number?")
	b := HashQuery("test  card   number")
	if a != b {
		t.Fatalf("hash should normalize: %s != %s", a, b)
	}
}
