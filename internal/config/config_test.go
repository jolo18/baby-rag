package config

import (
	"os"
	"testing"
)

func TestLoad_Defaults(t *testing.T) {
	t.Setenv("REDIS_ADDR", "")
	t.Setenv("ANTHROPIC_API_KEY", "")
	t.Setenv("STACKECHO_STUB_LLM", "")
	cfg := Load()
	if cfg.RedisAddr == "" {
		t.Fatal("redis addr default should populate")
	}
	if !cfg.UseStubLLM {
		t.Fatal("stub LLM default true")
	}
}

func TestLoad_Overrides(t *testing.T) {
	t.Setenv("REDIS_ADDR", "10.0.0.1:6379")
	t.Setenv("STACKECHO_STUB_LLM", "0")
	t.Setenv("ANTHROPIC_API_KEY", "secret")
	cfg := Load()
	if cfg.RedisAddr != "10.0.0.1:6379" {
		t.Fatalf("want override, got %s", cfg.RedisAddr)
	}
	if cfg.UseStubLLM {
		t.Fatal("stub LLM should be false")
	}
	if cfg.AnthropicKey != "secret" {
		t.Fatal("anthropic key not loaded")
	}
}

func TestBoolEnv(t *testing.T) {
	cases := map[string]bool{"1": true, "true": true, "yes": true, "on": true, "0": false, "no": false}
	for k, want := range cases {
		_ = os.Setenv("TEST_BOOL", k)
		if got := boolEnv("TEST_BOOL", false); got != want {
			t.Errorf("boolEnv(%q)=%v want %v", k, got, want)
		}
	}
	_ = os.Unsetenv("TEST_BOOL")
	if !boolEnv("TEST_BOOL", true) {
		t.Fatal("default should win when unset")
	}
}
