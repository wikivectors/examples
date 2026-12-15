package main

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/schema"
	wikivectors "github.com/wikivectors/wikivectors-go"
	wveino "github.com/wikivectors/wikivectors-go/eino"
)

func TestParseArgs(t *testing.T) {
	opts, err := parseArgs([]string{"--limit", "4", "--only", "search_wikipedia, get_wikipedia_page_facts", "--quiet", "Who", "won?"})
	if err != nil {
		t.Fatalf("parseArgs: %v", err)
	}
	if opts.limit != 4 || !opts.quiet || opts.retrieve || opts.question != "Who won?" {
		t.Fatalf("unexpected opts: %+v", opts)
	}
	if !slices.Equal(opts.only, []string{"search_wikipedia", "get_wikipedia_page_facts"}) {
		t.Fatalf("only = %v", opts.only)
	}

	retOpts, err := parseArgs([]string{"--retrieve", "Ada Lovelace"})
	if err != nil || !retOpts.retrieve || retOpts.question != "Ada Lovelace" {
		t.Fatalf("retrieve opts = (%+v, %v)", retOpts, err)
	}

	for _, bad := range [][]string{
		{},
		{"--limit", "0", "hi"},
		{"--limit", "11", "hi"},
		{"--unknown", "hi"},
		{"--only"},
	} {
		if _, err := parseArgs(bad); err == nil {
			t.Fatalf("expected error for args %v", bad)
		}
	}
}

func TestRunRetrieveMode(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"results":[{"passage_id":1,"title":"2026 FIFA World Cup","section":"Final","text":"Spain defeated Argentina in the final.","url":"https://en.wikipedia.org/wiki/2026_FIFA_World_Cup","permalink":"https://en.wikipedia.org/w/index.php?oldid=999","revision_id":999,"score":0.95}]}`))
	}))
	defer srv.Close()

	wv, err := wikivectors.New("wv_test", wikivectors.WithBaseURL(srv.URL), wikivectors.WithHTTPClient(srv.Client()))
	if err != nil {
		t.Fatalf("wikivectors.New: %v", err)
	}

	var out, errBuf bytes.Buffer
	err = run(context.Background(), []string{"--retrieve", "--limit", "2", "Who won the 2026 FIFA World Cup?"}, runDeps{
		client: wv,
		getenv: func(string) string { return "" },
		out:    &out,
		err:    &errBuf,
	})
	if err != nil {
		t.Fatalf("run --retrieve: %v", err)
	}
	got := out.String()
	if !strings.Contains(got, "2026 FIFA World Cup > Final") || !strings.Contains(got, "oldid=999") || !strings.Contains(got, "CC BY-SA 4.0") {
		t.Fatalf("unexpected retrieve output:\n%s", got)
	}
}

type fakeChatModel struct {
	mu    sync.Mutex
	calls int
	tools []*schema.ToolInfo
}

func (f *fakeChatModel) Generate(_ context.Context, input []*schema.Message, _ ...model.Option) (*schema.Message, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	if f.calls == 1 {
		return &schema.Message{
			Role: schema.Assistant,
			ToolCalls: []schema.ToolCall{
				{
					ID:   "call_1",
					Type: "function",
					Function: schema.FunctionCall{
						Name:      wveino.ToolSearchWikipedia,
						Arguments: `{"query":"2026 FIFA World Cup winner"}`,
					},
				},
			},
		}, nil
	}
	var toolResult string
	for _, m := range input {
		if m.Role == schema.Tool {
			toolResult = m.Content
		}
	}
	return &schema.Message{
		Role:    schema.Assistant,
		Content: "Spain won the 2026 FIFA World Cup. Proof: " + toolResult,
	}, nil
}

func (f *fakeChatModel) Stream(ctx context.Context, input []*schema.Message, opts ...model.Option) (*schema.StreamReader[*schema.Message], error) {
	msg, err := f.Generate(ctx, input, opts...)
	if err != nil {
		return nil, err
	}
	sr, sw := schema.Pipe[*schema.Message](1)
	sw.Send(msg, nil)
	sw.Close()
	return sr, nil
}

func (f *fakeChatModel) WithTools(tools []*schema.ToolInfo) (model.ToolCallingChatModel, error) {
	return &fakeChatModel{tools: slices.Clone(tools)}, nil
}

func TestRunAgentMode(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"results":[{"title":"2026 FIFA World Cup","section":"Final","text":"Spain won the 2026 FIFA World Cup.","url":"https://en.wikipedia.org/wiki/2026_FIFA_World_Cup","permalink":"https://en.wikipedia.org/w/index.php?oldid=888","revision_id":888}]}`))
	}))
	defer srv.Close()

	wv, err := wikivectors.New("wv_test", wikivectors.WithBaseURL(srv.URL), wikivectors.WithHTTPClient(srv.Client()))
	if err != nil {
		t.Fatalf("wikivectors.New: %v", err)
	}

	var out, errBuf bytes.Buffer
	err = run(context.Background(), []string{"--only", "search_wikipedia", "Who won the 2026 FIFA World Cup?"}, runDeps{
		chatModel: &fakeChatModel{},
		client:    wv,
		getenv:    func(string) string { return "" },
		out:       &out,
		err:       &errBuf,
	})
	if err != nil {
		t.Fatalf("run agent: %v", err)
	}
	if !strings.Contains(out.String(), "Spain won") || !strings.Contains(out.String(), "oldid=888") {
		t.Fatalf("unexpected stdout: %s", out.String())
	}
	if !strings.Contains(errBuf.String(), "-> search_wikipedia(") {
		t.Fatalf("expected tool trace on stderr, got: %q", errBuf.String())
	}

	// Quiet mode suppresses tool trace on stderr
	out.Reset()
	errBuf.Reset()
	err = run(context.Background(), []string{"--quiet", "Who won?"}, runDeps{
		chatModel: &fakeChatModel{},
		client:    wv,
		getenv:    func(string) string { return "" },
		out:       &out,
		err:       &errBuf,
	})
	if err != nil {
		t.Fatalf("run quiet: %v", err)
	}
	if errBuf.Len() != 0 {
		t.Fatalf("expected empty stderr in --quiet mode, got %q", errBuf.String())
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
