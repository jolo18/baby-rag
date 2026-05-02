package llm

// DefaultTools returns the four tool definitions described in spec section 6:
// update_caller_profile, search_docs, flag_for_human, note_followup.
func DefaultTools() []ToolDefinition {
	return []ToolDefinition{
		{
			Name:        "update_caller_profile",
			Description: "Update the caller's stored stack profile when they mention something about their setup. Only call when the caller volunteers new information; do not infer.",
			Schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"field": map[string]any{
						"type": "string",
						"enum": []string{"api_version", "sdk", "sdk_version", "env", "framework", "language", "use_cases"},
					},
					"value": map[string]any{
						"type": []string{"string", "array"},
					},
					"confidence": map[string]any{
						"type":        "number",
						"description": "0-1, how sure are you the caller actually said this",
					},
				},
				"required": []string{"field", "value", "confidence"},
			},
		},
		{
			Name:        "search_docs",
			Description: "Search the Stripe documentation corpus for additional context. Use only when the pre-fetched chunks are insufficient.",
			Schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":  map[string]any{"type": "string"},
					"top_k":  map[string]any{"type": "integer", "default": 3, "maximum": 5},
				},
				"required": []string{"query"},
			},
		},
		{
			Name:        "flag_for_human",
			Description: "Flag the conversation for escalation when the question requires account-specific access (refund a specific charge, dispute resolution) or is genuinely beyond Stripe's documented behavior.",
			Schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"reason": map[string]any{
						"type": "string",
						"enum": []string{"account_specific", "billing_dispute", "outside_scope", "potential_security_issue"},
					},
					"summary": map[string]any{"type": "string"},
				},
				"required": []string{"reason", "summary"},
			},
		},
		{
			Name:        "note_followup",
			Description: "Note a follow-up question or pending check to revisit later in the call.",
			Schema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"topic":   map[string]any{"type": "string"},
					"trigger": map[string]any{"type": "string", "description": "When to bring this up; e.g. 'after the user confirms their fix worked'"},
				},
				"required": []string{"topic"},
			},
		},
	}
}
