// Package memory implements the three-tier memory system: Engram (Tier 1),
// semantic retrieval (Tier 2), and the routing layer that ties them together.
package memory

import "time"

// FAQEntry is one Tier 1 cached question/answer pair.
type FAQEntry struct {
	ID             string    `json:"id"`
	Keywords       []string  `json:"keywords"`
	ExactPhrases   []string  `json:"exact_phrases,omitempty"`
	CanonicalQuery string    `json:"canonical_query"`
	Answer         string    `json:"answer"`
	VoiceAnswer    string    `json:"voice_answer"`
	DocRefs        []string  `json:"doc_refs,omitempty"`
	Version        int       `json:"version"`
	CreatedAt      time.Time `json:"created_at"`
}

// CallerProfile is long-lived state about a caller's stack and history.
type CallerProfile struct {
	CallerID        string    `json:"caller_id"`
	APIVersion      string    `json:"api_version,omitempty"`
	SDK             string    `json:"sdk,omitempty"`
	SDKVersion      string    `json:"sdk_version,omitempty"`
	Env             string    `json:"env,omitempty"`
	Framework       string    `json:"framework,omitempty"`
	Language        string    `json:"language,omitempty"`
	UseCases        []string  `json:"use_cases,omitempty"`
	FirstSeenAt     time.Time `json:"first_seen_at"`
	LastSeenAt      time.Time `json:"last_seen_at"`
	CallCount       int       `json:"call_count"`
	TopicsDiscussed []string  `json:"topics_discussed,omitempty"`
}

// ConversationState is short-lived state for a live call.
type ConversationState struct {
	ConvoID          string    `json:"convo_id"`
	CallerID         string    `json:"caller_id"`
	StartedAt        time.Time `json:"started_at"`
	CurrentTopic     string    `json:"current_topic,omitempty"`
	LastAction       string    `json:"last_action,omitempty"`
	PendingFollowups []string  `json:"pending_followups,omitempty"`
	Tier1Hits        int       `json:"tier1_hits"`
	Tier23Hits       int       `json:"tier23_hits"`
}

// Turn is a single user/assistant exchange. Tier is populated for assistant
// turns to indicate which tier produced the answer.
type Turn struct {
	Role      string    `json:"role"` // "user" | "assistant"
	Content   string    `json:"content"`
	Tier      int       `json:"tier,omitempty"`
	TierLabel string    `json:"tier_label,omitempty"`
	At        time.Time `json:"at"`
}

// EngramHit is the result of a Tier 1 lookup.
type EngramHit struct {
	Entry *FAQEntry
	Score float64
}
