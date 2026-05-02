package memory

import (
	"context"
	"testing"
)

func sampleEntries() []*FAQEntry {
	return []*FAQEntry{
		{
			ID:             "test_card_basics",
			Keywords:       []string{"test card", "testing card", "fake card", "sandbox card", "dev card"},
			CanonicalQuery: "What's the test card number for Stripe?",
			Answer:         "Use 4242 4242 4242 4242 with any future expiration date and any 3-digit CVC.",
			VoiceAnswer:    "Use four two four two repeated four times, with any future expiration date and any three digit C V C.",
		},
		{
			ID:             "webhook_signature_verification",
			Keywords:       []string{"webhook signature", "verify signature", "stripe-signature header", "raw body"},
			ExactPhrases:   []string{"signature verification failing"},
			CanonicalQuery: "How do I verify a Stripe webhook signature?",
			Answer:         "Use stripe.webhooks.constructEvent with the raw request body, signature header, and your endpoint secret.",
		},
		{
			ID:             "sca_3ds",
			Keywords:       []string{"3d secure", "sca", "strong customer authentication", "3ds"},
			CanonicalQuery: "What is 3D Secure / SCA?",
			Answer:         "3D Secure adds an authentication step required for SCA in the EU.",
		},
	}
}

func loadEntries(t *testing.T, store EngramStore, entries []*FAQEntry) {
	t.Helper()
	for _, e := range entries {
		if err := store.PutEntry(context.Background(), e); err != nil {
			t.Fatalf("PutEntry: %v", err)
		}
	}
}

func TestEngram_ExactHash(t *testing.T) {
	store := NewMemoryEngramStore()
	loadEntries(t, store, sampleEntries())
	eng := NewEngram(store)

	hit, err := eng.Lookup(context.Background(), "What's the test card number for Stripe?")
	if err != nil {
		t.Fatal(err)
	}
	if hit == nil || hit.Entry.ID != "test_card_basics" {
		t.Fatalf("want exact hit on test_card_basics, got %+v", hit)
	}
	if hit.Score != 1.0 {
		t.Fatalf("exact hit should score 1.0, got %v", hit.Score)
	}
}

func TestEngram_KeywordHit(t *testing.T) {
	store := NewMemoryEngramStore()
	loadEntries(t, store, sampleEntries())
	eng := NewEngram(store)

	hit, err := eng.Lookup(context.Background(), "What is the test card I should use?")
	if err != nil {
		t.Fatal(err)
	}
	if hit == nil || hit.Entry.ID != "test_card_basics" {
		t.Fatalf("want keyword hit on test_card_basics, got %+v", hit)
	}
}

func TestEngram_MissBelowThreshold(t *testing.T) {
	store := NewMemoryEngramStore()
	loadEntries(t, store, sampleEntries())
	eng := NewEngram(store)

	hit, err := eng.Lookup(context.Background(), "How do refunds work?")
	if err != nil {
		t.Fatal(err)
	}
	if hit != nil {
		t.Fatalf("want miss, got %+v", hit)
	}
}

func TestEngram_PhraseBonus(t *testing.T) {
	store := NewMemoryEngramStore()
	loadEntries(t, store, sampleEntries())
	eng := NewEngram(store)

	hit, err := eng.Lookup(context.Background(), "Why is signature verification failing on my webhook?")
	if err != nil {
		t.Fatal(err)
	}
	if hit == nil || hit.Entry.ID != "webhook_signature_verification" {
		t.Fatalf("want webhook entry via phrase bonus, got %+v", hit)
	}
}

func TestEngram_SCAAcronym(t *testing.T) {
	store := NewMemoryEngramStore()
	loadEntries(t, store, sampleEntries())
	eng := NewEngram(store)

	hit, err := eng.Lookup(context.Background(), "Tell me about SCA")
	if err != nil {
		t.Fatal(err)
	}
	if hit == nil || hit.Entry.ID != "sca_3ds" {
		t.Fatalf("want sca hit, got %+v", hit)
	}
}

func TestEngram_EmptyQuery(t *testing.T) {
	store := NewMemoryEngramStore()
	loadEntries(t, store, sampleEntries())
	eng := NewEngram(store)

	hit, err := eng.Lookup(context.Background(), "   ")
	if err != nil {
		t.Fatal(err)
	}
	if hit != nil {
		t.Fatal("want nil on empty input")
	}
}

func TestEngram_DefensiveCopy(t *testing.T) {
	store := NewMemoryEngramStore()
	loadEntries(t, store, sampleEntries())
	eng := NewEngram(store)

	hit, _ := eng.Lookup(context.Background(), "What's the test card number for Stripe?")
	hit.Entry.Answer = "MUTATED"

	again, _ := eng.Lookup(context.Background(), "What's the test card number for Stripe?")
	if again.Entry.Answer == "MUTATED" {
		t.Fatal("store leaked an aliased pointer")
	}
}

func TestScoreEntry_BestKeywordWins(t *testing.T) {
	// Keywords are alternative phrasings; matching one fully should give 1.0.
	e := &FAQEntry{Keywords: []string{"alpha", "bravo", "charlie", "delta"}}
	tokens := map[string]struct{}{"alpha": {}}
	score := scoreEntry("alpha", tokens, e)
	if score != 1.0 {
		t.Fatalf("want 1.0 (one keyword fully matched), got %v", score)
	}
}

func TestScoreEntry_MultiWordKeywordPartial(t *testing.T) {
	e := &FAQEntry{Keywords: []string{"raw request body"}}
	tokens := map[string]struct{}{"raw": {}, "body": {}}
	score := scoreEntry("raw body", tokens, e)
	// 2 of 3 tokens; ratio = 2/3 ≈ 0.667
	if score < 0.66 || score > 0.67 {
		t.Fatalf("want ~0.667, got %v", score)
	}
}

func TestScoreEntry_PhraseBonus(t *testing.T) {
	e := &FAQEntry{Keywords: []string{"signature"}, ExactPhrases: []string{"verification failing"}}
	tokens := map[string]struct{}{"signature": {}, "verification": {}, "failing": {}}
	score := scoreEntry("signature verification failing", tokens, e)
	// best kw = 1.0, phrase bonus = +0.5, capped at 1.0
	if score != 1.0 {
		t.Fatalf("want 1.0, got %v", score)
	}
}
