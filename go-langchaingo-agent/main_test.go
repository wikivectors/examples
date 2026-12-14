package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/langchaingo/llms"
	wikivectors "github.com/wikivectors/wikivectors-go"
)

// fakeModel implements llms.Model to drive real langchaingo agents offline.
type fakeModel struct {
	mu        sync.Mutex
	calls     int
	responses []*llms.ContentResponse
	seenMsgs  [][]llms.MessageContent
}

func (f *fakeModel) GenerateContent(_ context.Context, messages []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	copied := make([]llms.MessageContent, len(messages))
	copy(copied, messages)
	f.seenMsgs = append(f.seenMsgs, copied)
	idx := f.calls
	f.calls++
	if idx >= len(f.responses) {
		return &llms.ContentResponse{
			Choices: []*llms.ContentChoice{{Content: "done"}},
		}, nil
	}
	return f.responses[idx], nil
}

func (f *fakeModel) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, f, prompt, options...)
}

func fakeWikiVectorsClient(t *testing.T) *wikivectors.Client {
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
						"text":        "Spain defeated Argentina 1-0 after extra time in the final.",
						"url":         "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup",
						"permalink":   "https://en.wikipedia.org/w/index.php?oldid=1390648811",
						"revision_id": 1390648811,
					},
				},
			})
		case "/v1/pages/Ada Lovelace/facts", "/v1/pages/Ada%20Lovelace/facts":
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

	client, err := wikivectors.New("wv_test_key",
		wikivectors.WithBaseURL(srv.URL),
		wikivectors.WithMaxRetries(0),
	)
	if err != nil {
		t.Fatalf("wikivectors.New: %v", err)
	}
	return client
}

func TestOpenAIFunctionsAgentLoop(t *testing.T) {
	model := &fakeModel{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{
					{
						ToolCalls: []llms.ToolCall{
							{
								ID:   "call_1",
								Type: "function",
								FunctionCall: &llms.FunctionCall{
									Name:      "search_wikipedia",
									Arguments: `{"__arg1":"2026 FIFA World Cup final"}`,
								},
							},
						},
					},
				},
			},
			{
				Choices: []*llms.ContentChoice{
					{
						Content: "Spain defeated Argentina 1-0 after extra time (Wikipedia, CC BY-SA 4.0: https://en.wikipedia.org/w/index.php?oldid=1390648811).",
					},
				},
			},
		},
	}

	var out, errBuf bytes.Buffer
	err := run(context.Background(), []string{"Who won the 2026 FIFA World Cup?"}, runDeps{
		llm:    model,
		client: fakeWikiVectorsClient(t),
		out:    &out,
		err:    &errBuf,
	})
	if err != nil {
		t.Fatalf("run failed: %v", err)
	}

	if !strings.Contains(out.String(), "Spain defeated Argentina") || !strings.Contains(out.String(), "oldid=1390648811") {
		t.Fatalf("unexpected stdout: %q", out.String())
	}
	if !strings.Contains(errBuf.String(), "-> search_wikipedia(2026 FIFA World Cup final)") {
		t.Fatalf("expected tool call log on stderr, got %q", errBuf.String())
	}

	// Verify the second LLM turn actually received the tool output from WikiVectors.
	if len(model.seenMsgs) != 2 {
		t.Fatalf("expected 2 LLM calls, got %d", len(model.seenMsgs))
	}
	foundToolObs := false
	for _, m := range model.seenMsgs[1] {
		for _, p := range m.Parts {
			if tr, ok := p.(llms.ToolCallResponse); ok && strings.Contains(tr.Content, "1390648811") {
				foundToolObs = true
			}
		}
	}
	if !foundToolObs {
		t.Fatalf("second LLM turn did not contain WikiVectors tool response: %#v", model.seenMsgs[1])
	}
}

func TestOneShotReActAgentLoop(t *testing.T) {
	model := &fakeModel{
		responses: []*llms.ContentResponse{
			{
				Choices: []*llms.ContentChoice{
					{
						Content: "Thought: I should look up Ada Lovelace's infobox facts.\nAction: get_wikipedia_page_facts\nAction Input: \"Ada Lovelace\"\n",
					},
				},
			},
			{
				Choices: []*llms.ContentChoice{
					{
						Content: "Thought: I now know the final answer.\nFinal Answer: Ada Lovelace was born on 10 December 1815 (https://en.wikipedia.org/w/index.php?oldid=123, Wikipedia CC BY-SA 4.0).",
					},
				},
			},
		},
	}

	var out, errBuf bytes.Buffer
	err := run(context.Background(), []string{"--agent", "react", "--only", "get_wikipedia_page_facts", "--quiet", "When was Ada Lovelace born?"}, runDeps{
		llm:    model,
		client: fakeWikiVectorsClient(t),
		out:    &out,
		err:    &errBuf,
	})
	if err != nil {
		t.Fatalf("react run failed: %v", err)
	}
	if !strings.Contains(out.String(), "10 December 1815") {
		t.Fatalf("unexpected react stdout: %q", out.String())
	}
	if errBuf.Len() != 0 {
		t.Fatalf("expected empty stderr with --quiet, got %q", errBuf.String())
	}
}

func TestParseArgsValidation(t *testing.T) {
	if _, err := parseArgs(nil); err == nil {
		t.Fatal("expected error when question is missing")
	}
	if _, err := parseArgs([]string{"--agent", "bogus", "hi"}); err == nil {
		t.Fatal("expected error for invalid --agent")
	}
	opts, err := parseArgs([]string{"--agent", "react", "--only", "search_wikipedia,answer_wikipedia_question", "--limit", "4", "--max-steps", "5", "--quiet", "Hello", "world"})
	if err != nil {
		t.Fatalf("parseArgs: %v", err)
	}
	if opts.agentKind != "react" || len(opts.only) != 2 || opts.limit != 4 || opts.maxSteps != 5 || !opts.quiet || opts.question != "Hello world" {
		t.Fatalf("unexpected parsed options: %+v", opts)
	}
}
