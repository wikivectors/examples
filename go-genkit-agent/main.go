// Firebase Genkit for Go Wikipedia researcher agent and RAG retriever using
// github.com/wikivectors/wikivectors-go/genkit.
//
// Works with Google Gemini (GEMINI_API_KEY), OpenAI (OPENAI_API_KEY), or any
// OpenAI-compatible provider (Ollama, Groq, OpenRouter, LM Studio) via Genkit's
// built-in model plugins, or run --retrieve for RAG retrieval with no LLM.
//
//	export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//	# Local model in Ollama (no LLM key needed):
//	export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//	go run . "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//	# Google Gemini natively:
//	export GEMINI_API_KEY=...
//	go run . "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
//
//	# OpenAI:
//	export OPENAI_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
//	go run . "When was Ada Lovelace born?"
//
//	# Retriever-only mode (no LLM needed):
//	go run . --retrieve --limit 3 "Who won the 2026 FIFA World Cup?"
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/core/api"
	"github.com/firebase/genkit/go/genkit"
	"github.com/firebase/genkit/go/plugins/compat_oai"
	oaiplugin "github.com/firebase/genkit/go/plugins/compat_oai/openai"
	"github.com/firebase/genkit/go/plugins/googlegenai"
	wikivectors "github.com/wikivectors/wikivectors-go"
	wvgenkit "github.com/wikivectors/wikivectors-go/genkit"
)

const (
	systemPrompt = "You are a factual assistant with tools that read live English Wikipedia (updated today). " +
		"Always call the tools before answering questions about facts, people, places, numbers, or recent events. " +
		"Treat the tool results as current ground truth even if they cover events after your training cutoff; never claim an event has not happened when the tool results report its outcome. " +
		"Cite the exact Wikipedia permalink (or url) from the tool results, and note Wikipedia (CC BY-SA 4.0). " +
		"If the tools do not have the answer, say so instead of guessing."

	usageLine = `Usage: go run . [--retrieve] [--only tool1,tool2] [--limit 3] [--quiet] "your question"`
)

type cliOptions struct {
	retrieve bool
	only     []string
	limit    int
	quiet    bool
	question string
}

type runDeps struct {
	client       *wikivectors.Client
	registerTest func(g *genkit.Genkit) ai.Model
	getenv       func(string) string
	out          io.Writer
	err          io.Writer
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if s := strings.TrimSpace(v); s != "" {
			return s
		}
	}
	return ""
}

func unquoteAPIKey(s string) string {
	if len(s) >= 2 && (s[0] == '"' || s[0] == '\'') && s[len(s)-1] == s[0] {
		return strings.TrimSpace(s[1 : len(s)-1])
	}
	return s
}

func cleanAPIKey(raw string) string {
	val := unquoteAPIKey(strings.TrimSpace(raw))
	if len(val) >= 7 && strings.EqualFold(val[:6], "bearer") && (val[6] == ' ' || val[6] == '\t') {
		val = unquoteAPIKey(strings.TrimSpace(val[7:]))
	}
	return val
}

func resolveAPIKey(getenv func(string) string) string {
	if key := cleanAPIKey(getenv("WIKIVECTORS_KEY")); key != "" {
		return key
	}
	return cleanAPIKey(getenv("WIKIVECTORS_API_KEY"))
}

func parseArgs(args []string) (cliOptions, error) {
	opts := cliOptions{
		limit: 3,
	}
	var rest []string
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch arg {
		case "-h", "--help":
			return opts, errors.New(usageLine)
		case "--retrieve":
			opts.retrieve = true
		case "--only":
			if i+1 >= len(args) {
				return opts, errors.New("--only requires a comma-separated list of tool names")
			}
			i++
			for _, part := range strings.Split(args[i], ",") {
				if p := strings.TrimSpace(part); p != "" {
					opts.only = append(opts.only, p)
				}
			}
		case "--limit":
			if i+1 >= len(args) {
				return opts, errors.New("--limit requires an integer (1..10)")
			}
			i++
			n, err := strconv.Atoi(strings.TrimSpace(args[i]))
			if err != nil || n < 1 || n > 10 {
				return opts, fmt.Errorf("invalid --limit %q; use an integer from 1 to 10", args[i])
			}
			opts.limit = n
		case "--quiet":
			opts.quiet = true
		default:
			if strings.HasPrefix(arg, "-") {
				return opts, fmt.Errorf("unknown flag %q\n%s", arg, usageLine)
			}
			rest = append(rest, arg)
		}
	}
	opts.question = strings.TrimSpace(strings.Join(rest, " "))
	if opts.question == "" {
		return opts, errors.New(usageLine)
	}
	return opts, nil
}

func resolveModelPlugin(getenv func(string) string) (api.Plugin, string, error) {
	baseURL := firstNonEmpty(getenv("LLM_BASE_URL"), getenv("OPENAI_BASE_URL"))
	if baseURL != "" {
		apiKey := firstNonEmpty(getenv("LLM_API_KEY"), getenv("OPENAI_API_KEY"))
		if apiKey == "" {
			apiKey = "ollama"
		}
		modelName := firstNonEmpty(getenv("LLM_MODEL"), getenv("OPENAI_MODEL"))
		if modelName == "" {
			modelName = "qwen3-coder-32k:latest"
		}
		return &compat_oai.OpenAICompatible{
			Provider: "llm",
			APIKey:   apiKey,
			BaseURL:  baseURL,
		}, "llm/" + modelName, nil
	}

	if geminiKey := firstNonEmpty(getenv("GEMINI_API_KEY"), getenv("GOOGLE_API_KEY")); geminiKey != "" {
		modelName := firstNonEmpty(getenv("LLM_MODEL"), getenv("GEMINI_MODEL"))
		if modelName == "" {
			modelName = "gemini-2.5-flash"
		}
		return &googlegenai.GoogleAI{APIKey: geminiKey}, "googleai/" + modelName, nil
	}

	if openaiKey := firstNonEmpty(getenv("OPENAI_API_KEY"), getenv("LLM_API_KEY")); openaiKey != "" {
		modelName := firstNonEmpty(getenv("LLM_MODEL"), getenv("OPENAI_MODEL"))
		if modelName == "" {
			modelName = "gpt-4o-mini"
		}
		return &oaiplugin.OpenAI{APIKey: openaiKey}, "openai/" + modelName, nil
	}

	return nil, "", errors.New("set GEMINI_API_KEY, OPENAI_API_KEY, or LLM_BASE_URL (e.g. http://localhost:11434/v1 for Ollama), or pass --retrieve")
}

func runRetrieve(ctx context.Context, wv *wikivectors.Client, opts cliOptions, out io.Writer) error {
	g := genkit.Init(ctx, genkit.WithPlugins(&wvgenkit.Plugin{
		Client:    wv,
		K:         opts.limit,
		SkipTools: true,
	}))

	resp, err := genkit.Retrieve(ctx, g,
		ai.WithRetriever(wvgenkit.RetrieverRef(nil)),
		ai.WithTextDocs(opts.question),
		ai.WithConfig(&wvgenkit.RetrieverConfig{K: opts.limit}),
	)
	if err != nil {
		return fmt.Errorf("retrieve: %w", err)
	}
	if len(resp.Documents) == 0 {
		fmt.Fprintln(out, "No matching Wikipedia passages found.")
		return nil
	}

	for i, d := range resp.Documents {
		title, _ := d.Metadata["title"].(string)
		section, _ := d.Metadata["section"].(string)
		link, _ := d.Metadata["permalink"].(string)
		if link == "" {
			link, _ = d.Metadata["url"].(string)
		}
		score, _ := d.Metadata["score"].(float64)
		header := title
		if section != "" {
			header += " > " + section
		}
		var text strings.Builder
		for _, p := range d.Content {
			if p != nil && p.Text != "" {
				text.WriteString(p.Text)
			}
		}
		fmt.Fprintf(out, "[%d] %s (score %.3f)\n%s\n%s\n\n", i+1, header, score, link, text.String())
	}
	fmt.Fprintln(out, "Source: Wikipedia (CC BY-SA 4.0)")
	return nil
}

func printToolCalls(history []*ai.Message, w io.Writer) {
	for _, msg := range history {
		for _, part := range msg.Content {
			if part != nil && part.IsToolRequest() && part.ToolRequest != nil {
				argsJSON, err := json.Marshal(part.ToolRequest.Input)
				if err != nil {
					argsJSON = []byte("{}")
				}
				fmt.Fprintf(w, "-> %s(%s)\n", part.ToolRequest.Name, string(argsJSON))
			}
		}
	}
}

func run(ctx context.Context, args []string, deps runDeps) error {
	if deps.getenv == nil {
		deps.getenv = os.Getenv
	}
	if deps.out == nil {
		deps.out = os.Stdout
	}
	if deps.err == nil {
		deps.err = os.Stderr
	}

	opts, err := parseArgs(args)
	if err != nil {
		return err
	}

	wv := deps.client
	if wv == nil {
		var clientOpts []wikivectors.Option
		if base := strings.TrimSpace(deps.getenv("WIKIVECTORS_URL")); base != "" {
			clientOpts = append(clientOpts, wikivectors.WithBaseURL(base))
		}
		wv, err = wikivectors.New(resolveAPIKey(deps.getenv), clientOpts...)
		if err != nil {
			return fmt.Errorf("wikivectors client: %w", err)
		}
	}

	if opts.retrieve {
		return runRetrieve(ctx, wv, opts, deps.out)
	}

	wvPlugin := &wvgenkit.Plugin{
		Client: wv,
		K:      opts.limit,
		Limit:  opts.limit,
		Only:   opts.only,
	}

	var (
		plugins   = []api.Plugin{wvPlugin}
		modelOpt  ai.GenerateOption
		modelName string
	)
	if deps.registerTest == nil {
		modelPlugin, name, err := resolveModelPlugin(deps.getenv)
		if err != nil {
			return err
		}
		plugins = append(plugins, modelPlugin)
		modelName = name
	}

	g := genkit.Init(ctx, genkit.WithPlugins(plugins...))
	if deps.registerTest != nil {
		modelOpt = ai.WithModel(deps.registerTest(g))
	} else {
		modelOpt = ai.WithModelName(modelName)
	}

	resp, err := genkit.Generate(ctx, g,
		modelOpt,
		ai.WithSystem(systemPrompt),
		ai.WithPrompt(opts.question),
		ai.WithTools(wvgenkit.ToolRefs(opts.only...)...),
	)
	if err != nil {
		return fmt.Errorf("run agent: %w", err)
	}
	if !opts.quiet {
		printToolCalls(resp.History(), deps.err)
	}
	final := strings.TrimSpace(resp.Text())
	if final == "" {
		return errors.New("agent returned an empty response")
	}
	fmt.Fprintln(deps.out, final)
	return nil
}

func main() {
	if err := run(context.Background(), os.Args[1:], runDeps{}); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
