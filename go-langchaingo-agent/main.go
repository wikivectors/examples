// LangChainGo Wikipedia researcher agent using wikivectors-go/langchaingo.
//
// Works with OpenAI or any OpenAI-compatible provider (Ollama, Groq,
// OpenRouter, LM Studio) using either OpenAIFunctionsAgent (default) or
// OneShotAgent (ReAct, --agent react).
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
//	# ReAct agent mode:
//	go run . --agent react "When was Ada Lovelace born?"
package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/tmc/langchaingo/agents"
	"github.com/tmc/langchaingo/callbacks"
	"github.com/tmc/langchaingo/chains"
	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/llms/openai"
	"github.com/tmc/langchaingo/prompts"
	"github.com/tmc/langchaingo/schema"
	lctools "github.com/tmc/langchaingo/tools"
	wikivectors "github.com/wikivectors/wikivectors-go"
	wvlc "github.com/wikivectors/wikivectors-go/langchaingo"
)

const (
	systemPrompt = "You are a factual assistant with tools that read current English Wikipedia. " +
		"Use the tools before answering questions about facts, people, places, numbers, or recent events. " +
		"Cite the Wikipedia permalink (or url) from the tool results, and note Wikipedia (CC BY-SA 4.0). " +
		"If the tools do not have the answer, say so instead of guessing."

	usageLine = `Usage: go run . [--agent functions|react] [--only tool1,tool2] [--limit 3] [--max-steps 6] [--quiet] "your question"`
)

type cliOptions struct {
	agentKind string
	only      []string
	limit     int
	maxSteps  int
	quiet     bool
	question  string
}

type runDeps struct {
	llm    llms.Model
	client *wikivectors.Client
	getenv func(string) string
	out    io.Writer
	err    io.Writer
}

type toolLogger struct {
	callbacks.SimpleHandler
	w io.Writer
}

func (l *toolLogger) HandleAgentAction(_ context.Context, a schema.AgentAction) {
	if l.w == nil {
		return
	}
	fmt.Fprintf(l.w, "-> %s(%s)\n", a.Tool, strings.TrimSpace(a.ToolInput))
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

func parseArgs(args []string) (cliOptions, error) {
	opts := cliOptions{
		agentKind: "functions",
		limit:     3,
		maxSteps:  6,
	}
	var rest []string
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch arg {
		case "-h", "--help":
			return opts, errors.New(usageLine)
		case "--agent":
			if i+1 >= len(args) {
				return opts, errors.New("--agent requires functions or react")
			}
			i++
			opts.agentKind = strings.ToLower(strings.TrimSpace(args[i]))
			if opts.agentKind != "functions" && opts.agentKind != "react" {
				return opts, fmt.Errorf("unknown --agent %q; use functions or react", opts.agentKind)
			}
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
				return opts, errors.New("--limit requires an integer")
			}
			i++
			n, err := strconv.Atoi(args[i])
			if err != nil || n < 1 {
				return opts, fmt.Errorf("invalid --limit %q", args[i])
			}
			opts.limit = n
		case "--max-steps":
			if i+1 >= len(args) {
				return opts, errors.New("--max-steps requires an integer")
			}
			i++
			n, err := strconv.Atoi(args[i])
			if err != nil || n < 1 {
				return opts, fmt.Errorf("invalid --max-steps %q", args[i])
			}
			opts.maxSteps = n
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

func buildLLM(getenv func(string) string) (llms.Model, error) {
	baseURL := firstNonEmpty(getenv("LLM_BASE_URL"), getenv("OPENAI_BASE_URL"))
	apiKey := firstNonEmpty(getenv("LLM_API_KEY"), getenv("OPENAI_API_KEY"))
	model := firstNonEmpty(getenv("LLM_MODEL"), getenv("OPENAI_MODEL"))

	if baseURL == "" && apiKey == "" {
		return nil, errors.New("set OPENAI_API_KEY (or LLM_BASE_URL=http://localhost:11434/v1 for Ollama)")
	}
	if apiKey == "" {
		apiKey = "ollama"
	}
	if model == "" {
		if baseURL != "" {
			return nil, errors.New("set LLM_MODEL (e.g. qwen3-coder-32k:latest in Ollama)")
		}
		model = "gpt-4o-mini"
	}

	var opts []openai.Option
	opts = append(opts, openai.WithToken(apiKey), openai.WithModel(model))
	if baseURL != "" {
		opts = append(opts, openai.WithBaseURL(strings.TrimRight(baseURL, "/")))
	}
	return openai.New(opts...)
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

	client := deps.client
	if client == nil {
		client, err = wikivectors.New("")
		if err != nil {
			return err
		}
	}

	wvOpts := []wvlc.Option{wvlc.WithLimit(opts.limit)}
	if len(opts.only) > 0 {
		wvOpts = append(wvOpts, wvlc.WithOnly(opts.only...))
	}
	agentTools, err := wvlc.NewToolsFor[lctools.Tool](client, wvOpts...)
	if err != nil {
		return err
	}

	llm := deps.llm
	if llm == nil {
		llm, err = buildLLM(deps.getenv)
		if err != nil {
			return err
		}
	}

	var agent agents.Agent
	switch opts.agentKind {
	case "react":
		agent = agents.NewOneShotAgent(llm, agentTools, agents.WithMaxIterations(opts.maxSteps))
	default:
		oa := agents.NewOpenAIFunctionsAgent(llm, agentTools)
		oa.Prompt = prompts.NewChatPromptTemplate([]prompts.MessageFormatter{
			prompts.NewSystemMessagePromptTemplate(systemPrompt, nil),
			prompts.NewHumanMessagePromptTemplate("{{.input}}", []string{"input"}),
			prompts.MessagesPlaceholder{VariableName: "agent_scratchpad"},
		})
		agent = oa
	}

	execOpts := []agents.Option{agents.WithMaxIterations(opts.maxSteps)}
	if !opts.quiet {
		execOpts = append(execOpts, agents.WithCallbacksHandler(&toolLogger{w: deps.err}))
	}
	executor := agents.NewExecutor(agent, execOpts...)

	answer, err := chains.Run(ctx, executor, opts.question)
	if err != nil {
		return err
	}
	fmt.Fprintln(deps.out, strings.TrimSpace(answer))
	return nil
}

func main() {
	if err := run(context.Background(), os.Args[1:], runDeps{}); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
