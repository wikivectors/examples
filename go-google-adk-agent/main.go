// Google ADK for Go Wikipedia researcher agent using wikivectors-go/adk.
//
// Works natively with Gemini (GEMINI_API_KEY) or with OpenAI and any
// OpenAI-compatible provider (Ollama, Groq, OpenRouter, LM Studio) via
// ADK's built-in openaimodel package.
//
//	export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//	# Local model in Ollama (no LLM key needed):
//	export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//	go run . "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//	# Google Gemini:
//	export GEMINI_API_KEY=...
//	go run . "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//	# OpenAI:
//	export OPENAI_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
//	go run . "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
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

	wikivectors "github.com/wikivectors/wikivectors-go"
	wvadk "github.com/wikivectors/wikivectors-go/adk"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/model/openaimodel"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/genai"
)

const (
	systemPrompt = "You are a factual assistant with tools that read current English Wikipedia. " +
		"Use the tools before answering questions about facts, people, places, numbers, or recent events. " +
		"Cite the Wikipedia permalink (or url) from the tool results, and note Wikipedia (CC BY-SA 4.0). " +
		"If the tools do not have the answer, say so instead of guessing."

	usageLine = `Usage: go run . [--only tool1,tool2] [--limit 3] [--tools] [--quiet] "your question"`
)

type cliOptions struct {
	only     []string
	limit    int
	useTools bool
	quiet    bool
	question string
}

type runDeps struct {
	llm    model.LLM
	client *wikivectors.Client
	getenv func(string) string
	out    io.Writer
	err    io.Writer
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
		case "--tools":
			opts.useTools = true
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

func buildModel(ctx context.Context, getenv func(string) string) (model.LLM, error) {
	baseURL := firstNonEmpty(getenv("LLM_BASE_URL"), getenv("OPENAI_BASE_URL"))
	openaiKey := firstNonEmpty(getenv("LLM_API_KEY"), getenv("OPENAI_API_KEY"))
	geminiKey := firstNonEmpty(getenv("GEMINI_API_KEY"), getenv("GOOGLE_API_KEY"))

	if baseURL != "" || openaiKey != "" {
		modelName := firstNonEmpty(getenv("LLM_MODEL"), getenv("OPENAI_MODEL"))
		if modelName == "" {
			if baseURL != "" {
				modelName = "qwen3-coder-32k:latest"
			} else {
				modelName = "gpt-4o-mini"
			}
		}
		if openaiKey == "" {
			openaiKey = "ollama"
		}
		apiKind := openaimodel.APIResponses
		if baseURL != "" {
			apiKind = openaimodel.APIChatCompletions
		}
		return openaimodel.NewModel(ctx, modelName, &openaimodel.ClientConfig{
			APIKey:  openaiKey,
			BaseURL: baseURL,
			API:     apiKind,
		})
	}

	if geminiKey != "" {
		modelName := firstNonEmpty(getenv("LLM_MODEL"), getenv("GEMINI_MODEL"), "gemini-2.5-flash")
		return gemini.NewModel(ctx, modelName, &genai.ClientConfig{
			APIKey: geminiKey,
		})
	}

	return nil, errors.New("set GEMINI_API_KEY, OPENAI_API_KEY, or LLM_BASE_URL (e.g. http://localhost:11434/v1 for Ollama)")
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

	llm := deps.llm
	if llm == nil {
		llm, err = buildModel(ctx, deps.getenv)
		if err != nil {
			return err
		}
	}

	adkOpts := []wvadk.Option{wvadk.WithLimit(opts.limit)}
	if len(opts.only) > 0 {
		adkOpts = append(adkOpts, wvadk.WithOnly(opts.only...))
	}

	agentCfg := llmagent.Config{
		Name:        "wiki_researcher",
		Description: "Answers factual questions using current English Wikipedia via WikiVectors.",
		Model:       llm,
		Instruction: systemPrompt,
	}
	if opts.useTools {
		toolList, err := wvadk.NewTools(wv, adkOpts...)
		if err != nil {
			return err
		}
		agentCfg.Tools = toolList
	} else {
		ts, err := wvadk.NewToolset(wv, adkOpts...)
		if err != nil {
			return err
		}
		agentCfg.Toolsets = []tool.Toolset{ts}
	}

	ag, err := llmagent.New(agentCfg)
	if err != nil {
		return fmt.Errorf("create ADK agent: %w", err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "wikivectors-adk-example",
		Agent:             ag,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		return fmt.Errorf("create ADK runner: %w", err)
	}

	var answerParts []string
	for ev, err := range r.Run(
		ctx,
		"cli-user",
		"cli-session",
		genai.NewContentFromText(opts.question, genai.RoleUser),
		agent.RunConfig{},
	) {
		if err != nil {
			return fmt.Errorf("run agent: %w", err)
		}
		if ev == nil || ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && !opts.quiet {
				rawArgs, _ := json.Marshal(p.FunctionCall.Args)
				fmt.Fprintf(deps.err, "-> %s(%s)\n", p.FunctionCall.Name, string(rawArgs))
			}
			if p.Text != "" && ev.Author == "wiki_researcher" {
				answerParts = append(answerParts, p.Text)
			}
		}
	}

	final := strings.TrimSpace(strings.Join(answerParts, ""))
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
