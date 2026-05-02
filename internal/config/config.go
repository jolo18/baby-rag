// Package config centralizes environment-variable lookups so swapping local
// vs. cloud deployments only touches one file.
package config

import (
	"os"
	"strings"
)

// Config carries process-wide knobs.
type Config struct {
	RedisAddr      string
	RedisPrefix    string
	AnthropicKey   string
	DeepgramKey    string
	CartesiaKey    string
	CartesiaVoice  string
	HTTPListen     string
	CorpusPath     string
	GoldQuestions  string
	FAQSeed        string
	UseStubLLM     bool
	UseStubVoice   bool
}

// Load reads configuration from the environment with sensible defaults.
func Load() Config {
	return Config{
		RedisAddr:     getEnv("REDIS_ADDR", "127.0.0.1:6379"),
		RedisPrefix:   getEnv("REDIS_PREFIX", "stackecho:"),
		AnthropicKey:  os.Getenv("ANTHROPIC_API_KEY"),
		DeepgramKey:   os.Getenv("DEEPGRAM_API_KEY"),
		CartesiaKey:   os.Getenv("CARTESIA_API_KEY"),
		CartesiaVoice: os.Getenv("CARTESIA_VOICE_ID"),
		HTTPListen:    getEnv("HTTP_LISTEN", "127.0.0.1:8080"),
		CorpusPath:    getEnv("CORPUS_PATH", "eval/datasets/corpus.jsonl"),
		GoldQuestions: getEnv("GOLD_QUESTIONS", "eval/datasets/gold_questions.jsonl"),
		FAQSeed:       getEnv("FAQ_SEED", "eval/datasets/faq_seed.jsonl"),
		UseStubLLM:    boolEnv("STACKECHO_STUB_LLM", true),
		UseStubVoice:  boolEnv("STACKECHO_STUB_VOICE", true),
	}
}

func getEnv(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func boolEnv(k string, def bool) bool {
	v := strings.ToLower(os.Getenv(k))
	switch v {
	case "":
		return def
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}
