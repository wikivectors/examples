// CloudWeGo Eino Wikipedia researcher agent and RAG retriever using wikivectors-go/eino.
//
// Works with OpenAI (OPENAI_API_KEY) or any OpenAI-compatible provider
// (Ollama, Groq, OpenRouter, LM Studio) via eino-ext's OpenAI ChatModel,
// or run --retrieve for a pure Eino Graph + WikiVectors Retriever with no LLM.
//
//	export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//	# Local model in Ollama (no LLM key needed):
//	export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//	go run . "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//	# OpenAI:
//	export OPENAI_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
//	go run . "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
//
//	# Retriever-only Eino Graph (no LLM needed):
//	go run . --retrieve --limit 3 "Who won the 2026 FIFA World Cup?"
package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	einoopenai "github.com/cloudwego/eino-ext/components/model/openai"
	"github.com/cloudwego/eino/callbacks"
	"github.com/cloudwego/eino/components/model"
	"github.com/cloudwego/eino/components/tool"
	"github.com/cloudwego/eino/compose"
	"github.com/cloudwego/eino/flow/agent"
	"github.com/cloudwego/eino/flow/agent/react"
	"github.com/cloudwego/eino/schema"
	wikivectors "github.com/wikivectors/wikivectors-go"
	wveino "github.com/wikivectors/wikivectors-go/eino"
)

const (
	systemPrompt = "You are a factual assistant with tools that read current English Wikipedia. " +
		"Use the tools before answering questions about facts, people, places, numbers, or recent events. " +
		"Cite the Wikipedia permalink (or url) from the tool results, and note Wikipedia (CC BY-SA 4.0). " +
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
	chatModel model.ToolCallingChatModel
	client    *wikivectors.Client
	getenv    func(string) string
	out       io.Writer
	err       io.Writer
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

func buildChatModel(ctx context.Context, getenv func(string) string) (model.ToolCallingChatModel, error) {
	baseURL := firstNonEmpty(getenv("LLM_BASE_URL"), getenv("OPENAI_BASE_URL"))
	apiKey := firstNonEmpty(getenv("LLM_API_KEY"), getenv("OPENAI_API_KEY"))
	if baseURL == "" && apiKey == "" {
		return nil, errors.New("set OPENAI_API_KEY or LLM_BASE_URL (e.g. http://localhost:11434/v1 for Ollama), or pass --retrieve")
	}
	modelName := firstNonEmpty(getenv("LLM_MODEL"), getenv("OPENAI_MODEL"))
	if modelName == "" {
		if baseURL != "" {
			modelName = "qwen3-coder-32k:latest"
		} else {
			modelName = "gpt-4o-mini"
		}
	}
	if apiKey == "" {
		apiKey = "ollama"
	}
	return einoopenai.NewChatModel(ctx, &einoopenai.ChatModelConfig{
		APIKey:  apiKey,
		BaseURL: baseURL,
		Model:   modelName,
	})
}

func runRetrieve(ctx context.Context, wv *wikivectors.Client, opts cliOptions, out io.Writer) error {
	ret, err := wveino.NewRetriever(wv, wveino.WithTopK(opts.limit))
	if err != nil {
		return err
	}

	g := compose.NewGraph[string, []*schema.Document]()
	if err := g.AddRetrieverNode("wiki_retriever", ret); err != nil {
		return fmt.Errorf("add retriever node: %w", err)
	}
	if err := g.AddEdge(compose.START, "wiki_retriever"); err != nil {
		return fmt.Errorf("wire graph start: %w", err)
	}
	if err := g.AddEdge("wiki_retriever", compose.END); err != nil {
		return fmt.Errorf("wire graph end: %w", err)
	}
	runnable, err := g.Compile(ctx)
	if err != nil {
		return fmt.Errorf("compile graph: %w", err)
	}

	docs, err := runnable.Invoke(ctx, opts.question)
	if err != nil {
		return fmt.Errorf("retrieve: %w", err)
	}
	if len(docs) == 0 {
		fmt.Fprintln(out, "No matching Wikipedia passages found.")
		return nil
	}
	for i, d := range docs {
		title, _ := d.MetaData["title"].(string)
		section, _ := d.MetaData["section"].(string)
		link, _ := d.MetaData["permalink"].(string)
		if link == "" {
			link, _ = d.MetaData["url"].(string)
		}
		header := title
		if section != "" {
			header += " > " + section
		}
		fmt.Fprintf(out, "[%d] %s (score %.3f)\n%s\n%s\n\n", i+1, header, d.Score(), link, d.Content)
	}
	fmt.Fprintln(out, "Source: Wikipedia (CC BY-SA 4.0)")
	return nil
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

	chatModel := deps.chatModel
	if chatModel == nil {
		chatModel, err = buildChatModel(ctx, deps.getenv)
		if err != nil {
			return err
		}
	}

	toolOpts := []wveino.Option{wveino.WithLimit(opts.limit)}
	if len(opts.only) > 0 {
		toolOpts = append(toolOpts, wveino.WithOnly(opts.only...))
	}
	agentTools, err := wveino.NewTools(wv, toolOpts...)
	if err != nil {
		return err
	}

	ag, err := react.NewAgent(ctx, &react.AgentConfig{
		ToolCallingModel: chatModel,
		ToolsConfig: compose.ToolsNodeConfig{
			Tools: agentTools,
		},
	})
	if err != nil {
		return fmt.Errorf("create Eino agent: %w", err)
	}

	var agentOpts []agent.AgentOption
	if !opts.quiet {
		cb := callbacks.NewHandlerBuilder().
			OnStartFn(func(ctx context.Context, info *callbacks.RunInfo, input callbacks.CallbackInput) context.Context {
				if in := tool.ConvCallbackInput(input); in != nil && info != nil {
					fmt.Fprintf(deps.err, "-> %s(%s)\n", info.Name, in.ArgumentsInJSON)
				}
				return ctx
			}).
			Build()
		agentOpts = append(agentOpts, agent.WithComposeOptions(compose.WithCallbacks(cb)))
	}

	resp, err := ag.Generate(ctx, []*schema.Message{
		schema.SystemMessage(systemPrompt),
		schema.UserMessage(opts.question),
	}, agentOpts...)
	if err != nil {
		return fmt.Errorf("run agent: %w", err)
	}
	final := ""
	if resp != nil {
		final = strings.TrimSpace(resp.Content)
	}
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
