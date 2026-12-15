package main

import (
	"bytes"
	"context"
	"encoding/json"
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	wikivectors "github.com/wikivectors/wikivectors-go"
	wvadk "github.com/wikivectors/wikivectors-go/adk"
	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

type fakeLLM struct {
	mu       sync.Mutex
	turns    []*genai.Content
	callIdx  int
	requests []*model.LLMRequest
}

func (f *fakeLLM) Name() string { return "fake-llm" }

func (f *fakeLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (f *fakeLLM) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		f.mu.Lock()
		f.requests = append(f.requests, req)
		idx := f.callIdx
		f.callIdx++
		var content *genai.Content
		if idx < len(f.turns) {
			content = f.turns[idx]
		} else {
			content = genai.NewContentFromText("done", genai.RoleModel)
		}
		f.mu.Unlock()

		yield(&model.LLMResponse{
			Content:      content,
			TurnComplete: true,
		}, nil)
	}
}

func TestParseArgs(t *testing.T) {
	opts, err := parseArgs([]string{"--limit", "4", "--only", "search_wikipedia,get_wikipedia_page_facts", "--tools", "--quiet", "Who", "won?"})
	if err != nil {
		t.Fatalf("parseArgs: %v", err)
	}
	if opts.limit != 4 || !opts.useTools || !opts.quiet || opts.question != "Who won?" {
		t.Fatalf("unexpected opts: %+v", opts)
	}
	if len(opts.only) != 2 || opts.only[0] != "search_wikipedia" || opts.only[1] != "get_wikipedia_page_facts" {
		t.Fatalf("unexpected only: %v", opts.only)
	}

	if _, err := parseArgs(nil); err == nil {
		t.Fatalf("expected error on missing question")
	}
	if _, err := parseArgs([]string{"--limit", "99", "hi"}); err == nil {
		t.Fatalf("expected error on invalid limit")
	}
	if _, err := parseArgs([]string{"--bogus", "hi"}); err == nil {
		t.Fatalf("expected error on unknown flag")
	}
}

func TestBuildModelMissingEnv(t *testing.T) {
	_, err := buildModel(context.Background(), func(string) string { return "" })
	if err == nil || !strings.Contains(err.Error(), "GEMINI_API_KEY") {
		t.Fatalf("expected helpful env error, got %v", err)
	}
}

func TestRunToolsetAndToolsModes(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/v1/search" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"results": []map[string]any{{
					"title":       "2026 FIFA World Cup",
					"section":     "Final",
					"text":        "Spain won the 2026 FIFA World Cup final.",
					"url":         "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup",
					"permalink":   "https://en.wikipedia.org/w/index.php?oldid=999",
					"revision_id": 999,
				}},
			})
			return
		}
		http.Error(w, "not found", http.StatusNotFound)
	}))
	defer srv.Close()

	wv, err := wikivectors.New("wv_test_key", wikivectors.WithBaseURL(srv.URL))
	if err != nil {
		t.Fatalf("wikivectors.New: %v", err)
	}

	for _, modeArgs := range [][]string{
		{"--limit", "3", "Who won the 2026 FIFA World Cup?"},
		{"--tools", "--only", wvadk.ToolSearchWikipedia, "--quiet", "Who won the 2026 FIFA World Cup?"},
	} {
		llm := &fakeLLM{
			turns: []*genai.Content{
				{
					Role: genai.RoleModel,
					Parts: []*genai.Part{
						genai.NewPartFromFunctionCall(wvadk.ToolSearchWikipedia, map[string]any{"query": "2026 FIFA World Cup winner"}),
					},
				},
				genai.NewContentFromText("Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=999, Wikipedia CC BY-SA 4.0).", genai.RoleModel),
			},
		}
		var outBuf, errBuf bytes.Buffer
		if err := run(context.Background(), modeArgs, runDeps{
			llm:    llm,
			client: wv,
			getenv: func(string) string { return "" },
			out:    &outBuf,
			err:    &errBuf,
		}); err != nil {
			t.Fatalf("run(%v): %v", modeArgs, err)
		}
		if !strings.Contains(outBuf.String(), "Spain won") {
			t.Fatalf("stdout = %q, want Spain won", outBuf.String())
		}
		isQuiet := strings.Contains(strings.Join(modeArgs, " "), "--quiet")
		if isQuiet && errBuf.Len() != 0 {
			t.Fatalf("quiet mode wrote to stderr: %q", errBuf.String())
		}
		if !isQuiet && !strings.Contains(errBuf.String(), "-> search_wikipedia(") {
			t.Fatalf("stderr = %q, want tool call trace", errBuf.String())
		}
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
