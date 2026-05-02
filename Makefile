.PHONY: build test bench eval ask ingest server lint cover redis tidy clean
GO ?= go

build:
	$(GO) build ./...

test:
	$(GO) test ./...

bench:
	$(GO) test -bench=. -benchmem -run=^$$ ./internal/...

cover:
	$(GO) test -coverprofile=coverage.out ./...
	$(GO) tool cover -func=coverage.out | tail -20

eval:
	$(GO) run ./cmd/eval -suite all

ingest:
	$(GO) run ./cmd/ingest

ask:
	$(GO) run ./cmd/ask

server:
	$(GO) run ./cmd/server

redis:
	redis-server --daemonize yes --port 6379 --save '' || true

tidy:
	$(GO) mod tidy

clean:
	rm -rf eval/reports/*.json coverage.out
