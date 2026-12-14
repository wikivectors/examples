package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	wikivectors "github.com/wikivectors/wikivectors-go"
	"github.com/wikivectors/wikivectors-go/tools"
)

func fakeTools(t *testing.T, only ...string) *tools.Tools {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/search":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"results": []map[string]any{
					{
						"title":       "2026 FIFA World Cup",
						"section":     "Final",
						"text":        "Spain beat Argentina 1-0 after extra time.",
						"url":         "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup",
						"permalink":   "https://en.wikipedia.org/w/index.php?oldid=1390648811",
						"revision_id": 1390648811,
					},
				},
			})
		case "/v1/pages/Ada%20Lovelace/facts", "/v1/pages/Ada Lovelace/facts":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"found":       true,
				"title":       "Ada Lovelace",
				"status":      "ok",
				"url":         "https://en.wikipedia.org/wiki/Ada_Lovelace",
				"permalink":   "https://en.wikipedia.org/w/index.php?oldid=123",
				"revision_id": 123,
				"infobox": map[string]any{
					"type": "person",
					"facts": []map[string]any{
						{"label": "Born", "value": "10 December 1815", "date": "1815-12-10"},
					},
				},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{"code": "page_not_found", "message": "not found"},
			})
		}
	}))
	t.Cleanup(srv.Close)

	wv, err := wikivectors.New("wv_test_key", wikivectors.WithBaseURL(srv.URL), wikivectors.WithMaxRetries(0))
	if err != nil {
		t.Fatalf("wikivectors.New: %v", err)
	}
	opts := []tools.Option{tools.WithLimit(3)}
	if len(only) > 0 {
		opts = append(opts, tools.WithOnly(only...))
	}
	tl, err := tools.New(wv, opts...)
	if err != nil {
		t.Fatalf("tools.New: %v", err)
	}
	return tl
}

func TestDetectProvider(t *testing.T) {
	if got := detectProvider(func(k string) string {
		if k == "ANTHROPIC_API_KEY" {
			return "sk-ant"
		}
		return ""
	}); got != "anthropic" {
		t.Fatalf("got %q, want anthropic", got)
	}
	if got := detectProvider(func(k string) string {
		if k == "GEMINI_API_KEY" {
			return "gem-key"
		}
		return ""
	}); got != "gemini" {
		t.Fatalf("got %q, want gemini", got)
	}
	if got := detectProvider(func(k string) string {
		if k == "LLM_BASE_URL" {
			return "http://localhost:11434/v1"
		}
		return ""
	}); got != "openai" {
		t.Fatalf("got %q, want openai", got)
	}
}

func TestOpenAILoop(t *testing.T) {
	tl := fakeTools(t)
	turn := 0
	llm := func(ctx context.Context, messages []map[string]any, toolDefs any) (map[string]any, error) {
		turn++
		if turn == 1 {
			return map[string]any{
				"choices": []any{
					map[string]any{
						"message": map[string]any{
							"role": "assistant",
							"tool_calls": []any{
								map[string]any{
									"id":   "call_1",
									"type": "function",
									"function": map[string]any{
										"name":      "search_wikipedia",
										"arguments": `{"query":"2026 FIFA World Cup winner"}`,
									},
								},
							},
						},
					},
				},
			}, nil
		}
		// Confirm tool result reached message history with permalink
		last := messages[len(messages)-1]
		if last["role"] != "tool" || !strings.Contains(last["content"].(string), "1390648811") {
			t.Fatalf("unexpected tool message: %v", last)
		}
		return map[string]any{
			"choices": []any{
				map[string]any{
					"message": map[string]any{
						"role":    "assistant",
						"content": "Spain won the 2026 FIFA World Cup (Wikipedia, CC BY-SA 4.0).",
					},
				},
			},
		}, nil
	}

	var out, errBuf bytes.Buffer
	code, err := run(context.Background(), []string{"--provider", "openai", "Who won the 2026 FIFA World Cup?"}, runDeps{
		tools: tl,
		llm:   llm,
		out:   &out,
		err:   &errBuf,
	})
	if err != nil || code != 0 {
		t.Fatalf("run: code=%d err=%v stderr=%s", code, err, errBuf.String())
	}
	if !strings.Contains(out.String(), "Spain won") {
		t.Fatalf("stdout = %q", out.String())
	}
	if !strings.Contains(errBuf.String(), "[tool] search_wikipedia(") {
		t.Fatalf("stderr missing tool trace: %q", errBuf.String())
	}
}

func TestAnthropicLoop(t *testing.T) {
	tl := fakeTools(t)
	turn := 0
	llm := func(ctx context.Context, messages []map[string]any, toolDefs any) (map[string]any, error) {
		turn++
		if turn == 1 {
			return map[string]any{
				"content": []any{
					map[string]any{
						"type":  "tool_use",
						"id":    "toolu_1",
						"name":  "get_wikipedia_page_facts",
						"input": map[string]any{"title": "Ada Lovelace"},
					},
				},
			}, nil
		}
		last := messages[len(messages)-1]
		content := last["content"].([]map[string]any)
		if !strings.Contains(content[0]["content"].(string), "10 December 1815") {
			t.Fatalf("unexpected anthropic tool_result: %v", content[0])
		}
		return map[string]any{
			"content": []any{
				map[string]any{"type": "text", "text": "Ada Lovelace was born on 10 December 1815."},
			},
		}, nil
	}

	var out, errBuf bytes.Buffer
	code, err := run(context.Background(), []string{"--provider", "anthropic", "--quiet", "When was Ada Lovelace born?"}, runDeps{
		tools: tl,
		llm:   llm,
		out:   &out,
		err:   &errBuf,
	})
	if err != nil || code != 0 {
		t.Fatalf("run: code=%d err=%v", code, err)
	}
	if !strings.Contains(out.String(), "10 December 1815") {
		t.Fatalf("stdout = %q", out.String())
	}
	if errBuf.Len() != 0 {
		t.Fatalf("expected empty stderr with --quiet, got %q", errBuf.String())
	}
}

func TestGeminiLoopAndThoughtFiltering(t *testing.T) {
	tl := fakeTools(t)
	turn := 0
	llm := func(ctx context.Context, contents []map[string]any, toolDefs any) (map[string]any, error) {
		turn++
		if turn == 1 {
			return map[string]any{
				"candidates": []any{
					map[string]any{
						"content": map[string]any{
							"role": "model",
							"parts": []any{
								map[string]any{
									"functionCall": map[string]any{
										"id":   "fc_1",
										"name": "search_wikipedia",
										"args": map[string]any{"query": "2026 FIFA World Cup"},
									},
								},
							},
						},
					},
				},
			}, nil
		}
		last := contents[len(contents)-1]
		parts := last["parts"].([]map[string]any)
		fnResp := parts[0]["functionResponse"].(map[string]any)
		if fnResp["id"] != "fc_1" || fnResp["name"] != "search_wikipedia" {
			t.Fatalf("unexpected gemini functionResponse: %v", fnResp)
		}
		return map[string]any{
			"candidates": []any{
				map[string]any{
					"content": map[string]any{
						"role": "model",
						"parts": []any{
							map[string]any{"text": "internal thought", "thought": true},
							map[string]any{"text": "Spain won 1-0 against Argentina."},
						},
					},
				},
			},
		}, nil
	}

	var out, errBuf bytes.Buffer
	code, err := run(context.Background(), []string{"--provider", "gemini", "Who won the 2026 FIFA World Cup?"}, runDeps{
		tools: tl,
		llm:   llm,
		out:   &out,
		err:   &errBuf,
	})
	if err != nil || code != 0 {
		t.Fatalf("run: code=%d err=%v", code, err)
	}
	if strings.Contains(out.String(), "internal thought") || !strings.Contains(out.String(), "Spain won 1-0") {
		t.Fatalf("stdout = %q", out.String())
	}
}

func TestUsageAndMaxSteps(t *testing.T) {
	var out, errBuf bytes.Buffer
	code, err := run(context.Background(), []string{}, runDeps{out: &out, err: &errBuf})
	if err != nil || code != 2 {
		t.Fatalf("empty args: code=%d err=%v", code, err)
	}

	tl := fakeTools(t)
	alwaysTool := func(ctx context.Context, messages []map[string]any, toolDefs any) (map[string]any, error) {
		return map[string]any{
			"choices": []any{
				map[string]any{
					"message": map[string]any{
						"role": "assistant",
						"tool_calls": []any{
							map[string]any{
								"id":   "c1",
								"type": "function",
								"function": map[string]any{
									"name":      "search_wikipedia",
									"arguments": `{"query":"loop"}`,
								},
							},
						},
					},
				},
			},
		}, nil
	}
	out.Reset()
	errBuf.Reset()
	code, err = run(context.Background(), []string{"--provider", "openai", "--max-steps", "1", "loop?"}, runDeps{
		tools: tl,
		llm:   alwaysTool,
		out:   &out,
		err:   &errBuf,
	})
	if err != nil || code != 1 || !strings.Contains(errBuf.String(), "max steps (1)") {
		t.Fatalf("max-steps: code=%d err=%v stderr=%q", code, err, errBuf.String())
	}
}
