package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
	wikivectors "github.com/wikivectors/wikivectors-go"
	wvgenkit "github.com/wikivectors/wikivectors-go/genkit"
)

func newFakeWikiClient(t *testing.T) *wikivectors.Client {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/search":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"query": "Ada Lovelace",
				"results": []map[string]any{
					{
						"passage_id":  1,
						"page_id":     42,
						"title":       "Ada Lovelace",
						"section":     "Lead",
						"text":        "Ada Lovelace was an English mathematician and writer.",
						"score":       0.95,
						"url":         "https://en.wikipedia.org/wiki/Ada_Lovelace",
						"permalink":   "https://en.wikipedia.org/w/index.php?oldid=12345",
						"revision_id": 12345,
					},
				},
			})
		default:
			http.Error(w, "not found", http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)

	wv, err := wikivectors.New("wv_test_key", wikivectors.WithBaseURL(srv.URL), wikivectors.WithMaxRetries(0))
	if err != nil {
		t.Fatalf("wikivectors.New: %v", err)
	}
	return wv
}

func TestParseArgs(t *testing.T) {
	opts, err := parseArgs([]string{"--retrieve", "--limit", "5", "--only", "search_wikipedia,get_wikipedia_page_facts", "--quiet", "Who", "won?"})
	if err != nil {
		t.Fatalf("parseArgs: %v", err)
	}
	if !opts.retrieve || opts.limit != 5 || !opts.quiet || opts.question != "Who won?" {
		t.Fatalf("unexpected opts: %+v", opts)
	}
	if len(opts.only) != 2 || opts.only[0] != "search_wikipedia" || opts.only[1] != "get_wikipedia_page_facts" {
		t.Fatalf("unexpected only: %v", opts.only)
	}

	if _, err := parseArgs([]string{"--limit", "99", "hi"}); err == nil {
		t.Fatal("expected error for --limit 99")
	}
	if _, err := parseArgs([]string{}); err == nil {
		t.Fatal("expected usage error for missing question")
	}
}

func TestRetrieveMode(t *testing.T) {
	wv := newFakeWikiClient(t)
	var out, errBuf bytes.Buffer

	err := run(context.Background(), []string{"--retrieve", "--limit", "2", "Who was Ada Lovelace?"}, runDeps{
		client: wv,
		out:    &out,
		err:    &errBuf,
	})
	if err != nil {
		t.Fatalf("run --retrieve: %v", err)
	}
	got := out.String()
	for _, want := range []string{"Ada Lovelace > Lead", "oldid=12345", "mathematician", "CC BY-SA 4.0"} {
		if !strings.Contains(got, want) {
			t.Errorf("output missing %q:\n%s", want, got)
		}
	}
}

func TestAgentModeWithMockModel(t *testing.T) {
	wv := newFakeWikiClient(t)
	var out, errBuf bytes.Buffer

	calls := 0
	err := run(context.Background(), []string{"Who was Ada Lovelace?"}, runDeps{
		client: wv,
		out:    &out,
		err:    &errBuf,
		registerTest: func(g *genkit.Genkit) ai.Model {
			return genkit.DefineModel(g, "test/mock", &ai.ModelOptions{
				Label: "Mock",
				Supports: &ai.ModelSupports{
					Multiturn:  true,
					SystemRole: true,
					Tools:      true,
				},
			}, func(ctx context.Context, req *ai.ModelRequest, _ ai.ModelStreamCallback) (*ai.ModelResponse, error) {
				calls++
				if calls == 1 {
					return &ai.ModelResponse{
						Request: req,
						Message: ai.NewModelMessage(ai.NewToolRequestPart(&ai.ToolRequest{
							Name:  wvgenkit.ToolSearchWikipedia,
							Ref:   "call_1",
							Input: map[string]any{"query": "Ada Lovelace"},
						})),
						FinishReason: ai.FinishReasonStop,
					}, nil
				}
				return &ai.ModelResponse{
					Request:      req,
					Message:      ai.NewModelTextMessage("Ada Lovelace was an English mathematician (https://en.wikipedia.org/w/index.php?oldid=12345, Wikipedia CC BY-SA 4.0)."),
					FinishReason: ai.FinishReasonStop,
				}, nil
			})
		},
	})
	if err != nil {
		t.Fatalf("run agent: %v", err)
	}
	if calls != 2 {
		t.Fatalf("model calls = %d, want 2", calls)
	}
	if !strings.Contains(out.String(), "oldid=12345") {
		t.Fatalf("unexpected stdout: %q", out.String())
	}
	if !strings.Contains(errBuf.String(), "-> search_wikipedia(") {
		t.Fatalf("expected tool trace on stderr, got: %q", errBuf.String())
	}
}

func TestResolveAPIKey(t *testing.T) {
	cases := []struct {
		name string
		env  map[string]string
		want string
	}{
		{"primary", map[string]string{"WIKIVECTORS_KEY": `  "Bearer wv_primary"  `, "WIKIVECTORS_API_KEY": "wv_alias"}, "wv_primary"},
		{"fallback", map[string]string{"WIKIVECTORS_KEY": "   ", "WIKIVECTORS_API_KEY": `Bearer "wv_alias"`}, "wv_alias"},
		{"single_quotes", map[string]string{"WIKIVECTORS_API_KEY": `'bearer wv_single'`}, "wv_single"},
		{"missing", map[string]string{}, ""},
	}
	for _, tc := range cases {
		got := resolveAPIKey(func(k string) string { return tc.env[k] })
		if got != tc.want {
			t.Errorf("%s: got %q, want %q", tc.name, got, tc.want)
		}
	}
}
