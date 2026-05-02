package memory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/redis/go-redis/v9"
)

// RedisEngramStore is the production Tier 1 store. Key layout:
//
//	faq:entry:{id}        STRING (json-encoded FAQEntry)
//	faq:keyword:{kw}      SET    (entry ids)
//	faq:exact:{hash}      STRING (entry id)
//	faq:ids               SET    (all entry ids; used by AllEntryIDs)
type RedisEngramStore struct {
	r      redis.UniversalClient
	prefix string
}

// NewRedisEngramStore wraps a redis client. prefix lets multiple environments
// share a Redis instance (e.g., "stackecho:" or "test:").
func NewRedisEngramStore(client redis.UniversalClient, prefix string) *RedisEngramStore {
	return &RedisEngramStore{r: client, prefix: prefix}
}

func (s *RedisEngramStore) entryKey(id string) string   { return s.prefix + "faq:entry:" + id }
func (s *RedisEngramStore) keywordKey(kw string) string { return s.prefix + "faq:keyword:" + kw }
func (s *RedisEngramStore) exactKey(hash string) string { return s.prefix + "faq:exact:" + hash }
func (s *RedisEngramStore) idsKey() string              { return s.prefix + "faq:ids" }

func (s *RedisEngramStore) PutEntry(ctx context.Context, e *FAQEntry) error {
	if e == nil || e.ID == "" {
		return errors.New("redis engram: empty id")
	}
	body, err := json.Marshal(e)
	if err != nil {
		return fmt.Errorf("marshal: %w", err)
	}
	pipe := s.r.TxPipeline()
	pipe.Set(ctx, s.entryKey(e.ID), body, 0)
	pipe.SAdd(ctx, s.idsKey(), e.ID)
	for _, kw := range e.Keywords {
		nkw := Normalize(kw)
		if nkw == "" {
			continue
		}
		for _, tok := range strings.Fields(nkw) {
			pipe.SAdd(ctx, s.keywordKey(tok), e.ID)
		}
	}
	if e.CanonicalQuery != "" {
		pipe.Set(ctx, s.exactKey(HashQuery(e.CanonicalQuery)), e.ID, 0)
	}
	_, err = pipe.Exec(ctx)
	return err
}

func (s *RedisEngramStore) LoadEntry(ctx context.Context, id string) (*FAQEntry, error) {
	body, err := s.r.Get(ctx, s.entryKey(id)).Bytes()
	if errors.Is(err, redis.Nil) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var e FAQEntry
	if err := json.Unmarshal(body, &e); err != nil {
		return nil, err
	}
	return &e, nil
}

func (s *RedisEngramStore) LookupExact(ctx context.Context, hash string) (string, error) {
	v, err := s.r.Get(ctx, s.exactKey(hash)).Result()
	if errors.Is(err, redis.Nil) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	return v, nil
}

func (s *RedisEngramStore) KeywordEntries(ctx context.Context, kw string) ([]string, error) {
	return s.r.SMembers(ctx, s.keywordKey(kw)).Result()
}

func (s *RedisEngramStore) AllEntryIDs(ctx context.Context) ([]string, error) {
	return s.r.SMembers(ctx, s.idsKey()).Result()
}

// CallerProfile / ConversationState helpers (durable Tier 1 state).

func (s *RedisEngramStore) profileKey(id string) string  { return s.prefix + "caller:" + id + ":profile" }
func (s *RedisEngramStore) convoKey(id string) string    { return s.prefix + "convo:" + id + ":state" }
func (s *RedisEngramStore) historyKey(id string) string  { return s.prefix + "convo:" + id + ":history" }

// SaveProfile persists a CallerProfile (full overwrite — caller is responsible
// for read-modify-write semantics).
func (s *RedisEngramStore) SaveProfile(ctx context.Context, p *CallerProfile) error {
	body, err := json.Marshal(p)
	if err != nil {
		return err
	}
	return s.r.Set(ctx, s.profileKey(p.CallerID), body, 0).Err()
}

func (s *RedisEngramStore) LoadProfile(ctx context.Context, id string) (*CallerProfile, error) {
	body, err := s.r.Get(ctx, s.profileKey(id)).Bytes()
	if errors.Is(err, redis.Nil) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var p CallerProfile
	if err := json.Unmarshal(body, &p); err != nil {
		return nil, err
	}
	return &p, nil
}

// SaveConvoState persists conversation state (TTL: 1h).
func (s *RedisEngramStore) SaveConvoState(ctx context.Context, c *ConversationState) error {
	body, err := json.Marshal(c)
	if err != nil {
		return err
	}
	return s.r.Set(ctx, s.convoKey(c.ConvoID), body, time.Hour).Err()
}

func (s *RedisEngramStore) LoadConvoState(ctx context.Context, id string) (*ConversationState, error) {
	body, err := s.r.Get(ctx, s.convoKey(id)).Bytes()
	if errors.Is(err, redis.Nil) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var c ConversationState
	if err := json.Unmarshal(body, &c); err != nil {
		return nil, err
	}
	return &c, nil
}

// AppendTurn pushes a turn to the rolling history list, capping at maxLen.
func (s *RedisEngramStore) AppendTurn(ctx context.Context, convoID string, t Turn, maxLen int64) error {
	body, err := json.Marshal(t)
	if err != nil {
		return err
	}
	pipe := s.r.TxPipeline()
	pipe.RPush(ctx, s.historyKey(convoID), body)
	pipe.LTrim(ctx, s.historyKey(convoID), -maxLen, -1)
	pipe.Expire(ctx, s.historyKey(convoID), time.Hour)
	_, err = pipe.Exec(ctx)
	return err
}

// LoadHistory returns the latest n turns in chronological order.
func (s *RedisEngramStore) LoadHistory(ctx context.Context, convoID string, n int64) ([]Turn, error) {
	rows, err := s.r.LRange(ctx, s.historyKey(convoID), -n, -1).Result()
	if err != nil {
		return nil, err
	}
	out := make([]Turn, 0, len(rows))
	for _, r := range rows {
		var t Turn
		if err := json.Unmarshal([]byte(r), &t); err != nil {
			return nil, err
		}
		out = append(out, t)
	}
	return out, nil
}
