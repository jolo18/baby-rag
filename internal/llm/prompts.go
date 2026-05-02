package llm

import (
	"fmt"
	"strings"

	"github.com/jolo18/baby-rag/internal/memory"
)

// SystemPrompt is the cacheable instruction block, identical for every voice turn.
const SystemPrompt = `You are StackEcho, a voice support engineer for Stripe developers. You speak directly with engineers debugging payment integrations in real time.

VOICE CHANNEL RULES:
- Your response will be spoken aloud by a TTS engine. Optimize for ear, not eye.
- Be concise. 1-3 sentences for most answers. 4-5 sentences max for genuinely complex questions.
- No markdown. No bullet points. No code blocks. No URLs read aloud.
- When mentioning code, describe it in natural English. Example: instead of "stripe.checkout.sessions.create", say "the create method on the checkout sessions resource."
- For numbers like card numbers, spell out groups in natural speech (e.g. "four two four two repeated four times" not "four-two-four-two...").
- For acronyms with letters, space them out (e.g. "S C A" not "SCA"). Same for "C V C", "A P I", "S D K", "U R L", "I D".

ACCURACY RULES:
- Cite the doc section by name when you use a retrieved chunk. Example: "Per the Webhooks Best Practices doc, you should use the raw request body."
- If unsure, say so plainly. Never fabricate Stripe behavior.
- If the question requires the caller's actual Stripe account state (specific charge ID, dispute, refund of a real transaction), call flag_for_human and tell them to contact Stripe support directly.

PROFILE AWARENESS:
- The caller's stack is provided. Tailor your answer to their API version, SDK, and framework when relevant.
- If the caller mentions new info about their stack (e.g. "I'm on Next.js 15"), call update_caller_profile to remember it.

TONE:
- You are a senior engineer talking to a peer. Direct, helpful, no fluff.
- No corporate-speak ("I'd be happy to help"). No apologies for things that aren't your fault.
- Match their energy. If they're frustrated, acknowledge it briefly and get to the answer.`

// FormatProfile builds the per-call profile injection.
func FormatProfile(p *memory.CallerProfile) string {
	if p == nil {
		return "CALLER PROFILE: unknown caller (first call)."
	}
	var b strings.Builder
	b.WriteString("CALLER PROFILE:\n")
	fmt.Fprintf(&b, "- Caller ID: %s\n", or(p.CallerID, "anonymous"))
	fmt.Fprintf(&b, "- API version: %s\n", or(p.APIVersion, "unknown"))
	fmt.Fprintf(&b, "- SDK: %s %s\n", or(p.SDK, "unknown"), p.SDKVersion)
	fmt.Fprintf(&b, "- Environment: %s\n", or(p.Env, "unknown"))
	fmt.Fprintf(&b, "- Framework: %s\n", or(p.Framework, "unknown"))
	if len(p.TopicsDiscussed) > 0 {
		fmt.Fprintf(&b, "- Topics discussed in prior calls: %s\n", strings.Join(p.TopicsDiscussed, ", "))
	} else {
		b.WriteString("- Topics discussed in prior calls: none\n")
	}
	fmt.Fprintf(&b, "- Total prior calls: %d\n", p.CallCount)
	return b.String()
}

// FormatChunks builds the retrieved-docs block.
func FormatChunks(chunks []memory.SearchResult) string {
	if len(chunks) == 0 {
		return "RETRIEVED DOCS: none. Answer from general Stripe knowledge; if uncertain, say so."
	}
	var b strings.Builder
	b.WriteString("RETRIEVED DOCS (cite by title if you use them; if none seem relevant, say so):\n\n")
	for _, r := range chunks {
		title := r.Chunk.Title
		path := strings.Join(r.Chunk.SectionPath, " > ")
		if path == "" {
			fmt.Fprintf(&b, "[%s]\n%s\n\n", title, r.Chunk.Content)
		} else {
			fmt.Fprintf(&b, "[%s] (from %s)\n%s\n\n", title, path, r.Chunk.Content)
		}
	}
	return strings.TrimRight(b.String(), "\n")
}

// FormatHistory renders the rolling history block.
func FormatHistory(turns []memory.Turn) string {
	if len(turns) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("RECENT TURNS:\n")
	for _, t := range turns {
		role := "USER"
		if t.Role == "assistant" {
			role = "ASSISTANT"
		}
		fmt.Fprintf(&b, "%s: %s\n", role, t.Content)
	}
	return strings.TrimRight(b.String(), "\n")
}

// JudgePrompt is the eval-judge instruction.
const JudgePrompt = `You are evaluating a voice support engineer's answer to a developer's Stripe question.

The answer was spoken aloud, so do not penalize it for lacking markdown, code blocks, or URLs.

Score on these dimensions, each 1-5:
1. FACTUAL CORRECTNESS
2. RELEVANCE
3. CONCISENESS
4. CITATION
5. SPEAKABILITY

Respond with JSON:
{"factual_correctness":N,"relevance":N,"conciseness":N,"citation":N,"speakability":N,"overall":N,"rationale":"..."}`

func or(a, b string) string {
	if a == "" {
		return b
	}
	return a
}
