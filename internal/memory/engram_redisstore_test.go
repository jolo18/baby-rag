package memory

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/redis/go-redis/v9"
)

func newRedisOrSkip(t *testing.T) (*redis.Client, string) {
	t.Helper()
	addr := os.Getenv("REDIS_ADDR")
	if addr == "" {
		addr = "127.0.0.1:6379"
	}
	r := redis.NewClient(&redis.Options{Addr: addr})
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	if err := r.Ping(ctx).Err(); err != nil {
		t.Skipf("redis not reachable at %s: %v", addr, err)
	}
	prefix := "test:" + uuid.NewString()[:8] + ":"
	t.Cleanup(func() {
		// Wipe everything we wrote.
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		iter := r.Scan(ctx, 0, prefix+"*", 100).Iterator()
		var keys []string
		for iter.Next(ctx) {
			keys = append(keys, iter.Val())
		}
		if len(keys) > 0 {
			r.Del(ctx, keys...)
		}
		_ = r.Close()
	})
	return r, prefix
}

func TestRedisEngramStore_PutAndLookup(t *testing.T) {
	r, prefix := newRedisOrSkip(t)
	store := NewRedisEngramStore(r, prefix)
	ctx := context.Background()
	for _, e := range sampleEntries() {
		if err := store.PutEntry(ctx, e); err != nil {
			t.Fatalf("PutEntry: %v", err)
		}
	}

	eng := NewEngram(store)
	hit, err := eng.Lookup(ctx, "What's the test card number for Stripe?")
	if err != nil {
		t.Fatal(err)
	}
	if hit == nil || hit.Entry.ID != "test_card_basics" {
		t.Fatalf("want test_card_basics, got %+v", hit)
	}

	hit, err = eng.Lookup(ctx, "Why is signature verification failing on my webhook?")
	if err != nil {
		t.Fatal(err)
	}
	if hit == nil || hit.Entry.ID != "webhook_signature_verification" {
		t.Fatalf("want webhook entry, got %+v", hit)
	}
}

func TestRedisEngramStore_Profile(t *testing.T) {
	r, prefix := newRedisOrSkip(t)
	store := NewRedisEngramStore(r, prefix)
	ctx := context.Background()
	p := &CallerProfile{CallerID: "abc", SDK: "stripe-node", SDKVersion: "18.2.0"}
	if err := store.SaveProfile(ctx, p); err != nil {
		t.Fatal(err)
	}
	got, err := store.LoadProfile(ctx, "abc")
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || got.SDK != "stripe-node" || got.SDKVersion != "18.2.0" {
		t.Fatalf("profile roundtrip failed: %+v", got)
	}
}

func TestRedisEngramStore_History(t *testing.T) {
	r, prefix := newRedisOrSkip(t)
	store := NewRedisEngramStore(r, prefix)
	ctx := context.Background()
	convo := "conv1"
	for i := 0; i < 5; i++ {
		if err := store.AppendTurn(ctx, convo, Turn{Role: "user", Content: "msg", At: time.Now()}, 3); err != nil {
			t.Fatal(err)
		}
	}
	got, err := store.LoadHistory(ctx, convo, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 {
		t.Fatalf("want history capped at 3, got %d", len(got))
	}
}
