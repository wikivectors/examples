// Tool-calling agent with current English Wikipedia via wikivectors-go/tools.
//
// Works with OpenAI (and OpenRouter, Groq, Ollama, LM Studio), Anthropic, or
// Google Gemini, with no extra dependencies beyond github.com/wikivectors/wikivectors-go.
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
//	# Anthropic:
//	export ANTHROPIC_API_KEY=sk-ant-... LLM_MODEL=claude-sonnet-4-5
//	go run . "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."
//
//	# Google Gemini:
//	export GEMINI_API_KEY=... LLM_MODEL=gemini-2.5-flash
//	go run . "Who won the 2026 FIFA World Cup, and what was the score in the final?"
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"

	wikivectors "github.com/wikivectors/wikivectors-go"
	"github.com/wikivectors/wikivectors-go/tools"
)

const (
	systemPrompt = "You are a factual assistant with tools that read current English Wikipedia. " +
		"Use the tools before answering questions about facts, people, places, numbers, or recent events. " +
		"Cite the Wikipedia permalink (or url) from the tool results, and note Wikipedia (CC BY-SA 4.0). " +
		"If the tools do not have the answer, say so instead of guessing."

	usageLine = `Usage: go run . [--provider openai|anthropic|gemini] [--only tool1,tool2] [--max-steps 6] [--quiet] "your question"`
)

type llmFunc func(ctx context.Context, history []map[string]any, toolDefs any) (map[string]any, error)

type runDeps struct {
	tools  *tools.Tools
	llm    llmFunc
	getenv func(string) string
	out    io.Writer
	err    io.Writer
}

func detectProvider(getenv func(string) string) string {
	if getenv("LLM_BASE_URL") != "" || getenv("OPENAI_BASE_URL") != "" || getenv("OPENAI_API_KEY") != "" {
		return "openai"
	}
	if getenv("ANTHROPIC_API_KEY") != "" {
		return "anthropic"
	}
	if getenv("GEMINI_API_KEY") != "" || getenv("GOOGLE_API_KEY") != "" {
		return "gemini"
	}
	return "openai"
}

func postJSON(ctx context.Context, endpoint string, payload any, headers map[string]string) (map[string]any, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	hc := &http.Client{Timeout: 120 * time.Second}
	resp, err := hc.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := strings.TrimSpace(string(raw))
		if len(msg) > 400 {
			msg = msg[:400]
		}
		return nil, fmt.Errorf("LLM HTTP %d: %s", resp.StatusCode, msg)
	}
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		return nil, fmt.Errorf("decode LLM response: %w", err)
	}
	return decoded, nil
}

func callOpenAI(getenv func(string) string) llmFunc {
	return func(ctx context.Context, messages []map[string]any, toolDefs any) (map[string]any, error) {
		baseURL := firstNonEmpty(getenv("LLM_BASE_URL"), getenv("OPENAI_BASE_URL"), "https://api.openai.com/v1")
		baseURL = strings.TrimRight(baseURL, "/")
		apiKey := firstNonEmpty(getenv("LLM_API_KEY"), getenv("OPENAI_API_KEY"), "none")
		model := firstNonEmpty(getenv("LLM_MODEL"), getenv("OPENAI_MODEL"))
		if model == "" {
			return nil, errors.New("set LLM_MODEL (or OPENAI_MODEL), e.g. qwen3-coder-32k:latest in Ollama or gpt-4o-mini")
		}
		return postJSON(ctx, baseURL+"/chat/completions", map[string]any{
			"model":       model,
			"messages":    messages,
			"tools":       toolDefs,
			"temperature": 0,
		}, map[string]string{
			"Content-Type":  "application/json",
			"Authorization": "Bearer " + apiKey,
		})
	}
}

func callAnthropic(getenv func(string) string) llmFunc {
	return func(ctx context.Context, messages []map[string]any, toolDefs any) (map[string]any, error) {
		baseURL := strings.TrimRight(firstNonEmpty(getenv("ANTHROPIC_BASE_URL"), "https://api.anthropic.com"), "/")
		apiKey := getenv("ANTHROPIC_API_KEY")
		if apiKey == "" {
			return nil, errors.New("set ANTHROPIC_API_KEY for --provider anthropic")
		}
		model := firstNonEmpty(getenv("LLM_MODEL"), getenv("ANTHROPIC_MODEL"))
		if model == "" {
			return nil, errors.New("set LLM_MODEL (or ANTHROPIC_MODEL), e.g. claude-sonnet-4-5")
		}
		return postJSON(ctx, baseURL+"/v1/messages", map[string]any{
			"model":      model,
			"max_tokens": 1024,
			"system":     systemPrompt,
			"messages":   messages,
			"tools":      toolDefs,
		}, map[string]string{
			"Content-Type":      "application/json",
			"x-api-key":         apiKey,
			"anthropic-version": "2023-06-01",
		})
	}
}

func callGemini(getenv func(string) string) llmFunc {
	return func(ctx context.Context, contents []map[string]any, toolDefs any) (map[string]any, error) {
		baseURL := strings.TrimRight(firstNonEmpty(getenv("GEMINI_BASE_URL"), "https://generativelanguage.googleapis.com"), "/")
		apiKey := firstNonEmpty(getenv("GEMINI_API_KEY"), getenv("GOOGLE_API_KEY"))
		if apiKey == "" {
			return nil, errors.New("set GEMINI_API_KEY (or GOOGLE_API_KEY) for --provider gemini")
		}
		model := firstNonEmpty(getenv("LLM_MODEL"), getenv("GEMINI_MODEL"))
		if model == "" {
			return nil, errors.New("set LLM_MODEL (or GEMINI_MODEL), e.g. gemini-2.5-flash")
		}
		return postJSON(ctx, fmt.Sprintf("%s/v1beta/models/%s:generateContent", baseURL, model), map[string]any{
			"systemInstruction": map[string]any{"parts": []map[string]any{{"text": systemPrompt}}},
			"contents":          contents,
			"tools":             toolDefs,
			"generationConfig":  map[string]any{"temperature": 0},
		}, map[string]string{
			"Content-Type":   "application/json",
			"x-goog-api-key": apiKey,
		})
	}
}

func formatArgs(args any) string {
	if s, ok := args.(string); ok {
		return strings.TrimSpace(s)
	}
	if args == nil {
		return "{}"
	}
	b, err := json.Marshal(args)
	if err != nil {
		return "{}"
	}
	return string(b)
}

func runToolObj(ctx context.Context, tl *tools.Tools, name string, args any) (map[string]any, bool, error) {
	res, err := tl.Call(ctx, name, args)
	if err == nil {
		return res, false, nil
	}
	var wvErr *wikivectors.Error
	if errors.As(err, &wvErr) {
		return nil, true, err
	}
	return map[string]any{"error": err.Error()}, true, nil
}

func runToolJSON(ctx context.Context, tl *tools.Tools, name string, args any) (string, bool, error) {
	content, err := tl.CallJSON(ctx, name, args)
	if err == nil {
		return content, false, nil
	}
	var wvErr *wikivectors.Error
	if errors.As(err, &wvErr) {
		return "", true, err
	}
	b, _ := json.Marshal(map[string]any{"error": err.Error()})
	return string(b), true, nil
}

func runOpenAI(ctx context.Context, question string, tl *tools.Tools, llm llmFunc, maxSteps int, errOut io.Writer, quiet bool) (string, int, error) {
	messages := []map[string]any{
		{"role": "system", "content": systemPrompt},
		{"role": "user", "content": question},
	}
	toolDefs := tl.OpenAIChat()

	for step := 0; step <= maxSteps; step++ {
		resp, err := llm(ctx, messages, toolDefs)
		if err != nil {
			return "", 1, err
		}
		msg := firstOpenAIMessage(resp)
		toolCalls, _ := msg["tool_calls"].([]any)
		if len(toolCalls) == 0 {
			text, _ := msg["content"].(string)
			return strings.TrimSpace(text), 0, nil
		}
		if step >= maxSteps {
			fmt.Fprintf(errOut, "Stopped after max steps (%d) without a final answer.\n", maxSteps)
			return "", 1, nil
		}
		messages = append(messages, msg)
		for idx, rawTC := range toolCalls {
			tc, _ := rawTC.(map[string]any)
			fn, _ := tc["function"].(map[string]any)
			name, _ := fn["name"].(string)
			rawArgs := fn["arguments"]
			if !quiet {
				fmt.Fprintf(errOut, "[tool] %s(%s)\n", name, formatArgs(rawArgs))
			}
			content, _, err := runToolJSON(ctx, tl, name, rawArgs)
			if err != nil {
				return "", 1, err
			}
			callID, _ := tc["id"].(string)
			if callID == "" {
				callID = fmt.Sprintf("call_%d_%d", step, idx)
			}
			messages = append(messages, map[string]any{
				"role":         "tool",
				"tool_call_id": callID,
				"content":      content,
			})
		}
	}
	return "", 1, nil
}

func runAnthropic(ctx context.Context, question string, tl *tools.Tools, llm llmFunc, maxSteps int, errOut io.Writer, quiet bool) (string, int, error) {
	messages := []map[string]any{
		{"role": "user", "content": question},
	}
	toolDefs := tl.Anthropic()

	for step := 0; step <= maxSteps; step++ {
		resp, err := llm(ctx, messages, toolDefs)
		if err != nil {
			return "", 1, err
		}
		blocks, _ := resp["content"].([]any)
		var toolUses []map[string]any
		var texts []string
		for _, rawBlock := range blocks {
			b, ok := rawBlock.(map[string]any)
			if !ok {
				continue
			}
			switch b["type"] {
			case "tool_use":
				toolUses = append(toolUses, b)
			case "text":
				if s, ok := b["text"].(string); ok {
					texts = append(texts, s)
				}
			}
		}
		if len(toolUses) == 0 {
			return strings.TrimSpace(strings.Join(texts, "\n")), 0, nil
		}
		if step >= maxSteps {
			fmt.Fprintf(errOut, "Stopped after max steps (%d) without a final answer.\n", maxSteps)
			return "", 1, nil
		}
		messages = append(messages, map[string]any{"role": "assistant", "content": blocks})
		results := make([]map[string]any, 0, len(toolUses))
		for _, b := range toolUses {
			name, _ := b["name"].(string)
			input := b["input"]
			if !quiet {
				fmt.Fprintf(errOut, "[tool] %s(%s)\n", name, formatArgs(input))
			}
			content, isErr, err := runToolJSON(ctx, tl, name, input)
			if err != nil {
				return "", 1, err
			}
			item := map[string]any{
				"type":        "tool_result",
				"tool_use_id": b["id"],
				"content":     content,
			}
			if isErr {
				item["is_error"] = true
			}
			results = append(results, item)
		}
		messages = append(messages, map[string]any{"role": "user", "content": results})
	}
	return "", 1, nil
}

func runGemini(ctx context.Context, question string, tl *tools.Tools, llm llmFunc, maxSteps int, errOut io.Writer, quiet bool) (string, int, error) {
	contents := []map[string]any{
		{"role": "user", "parts": []map[string]any{{"text": question}}},
	}
	toolDefs := tl.Gemini()

	for step := 0; step <= maxSteps; step++ {
		resp, err := llm(ctx, contents, toolDefs)
		if err != nil {
			return "", 1, err
		}
		content := firstGeminiContent(resp)
		parts, _ := content["parts"].([]any)
		var fnCalls []map[string]any
		var texts []string
		for _, rawPart := range parts {
			p, ok := rawPart.(map[string]any)
			if !ok {
				continue
			}
			if fc, ok := p["functionCall"].(map[string]any); ok {
				fnCalls = append(fnCalls, fc)
			}
			if thought, _ := p["thought"].(bool); !thought {
				if s, ok := p["text"].(string); ok && s != "" {
					texts = append(texts, s)
				}
			}
		}
		if len(fnCalls) == 0 {
			return strings.TrimSpace(strings.Join(texts, "\n")), 0, nil
		}
		if step >= maxSteps {
			fmt.Fprintf(errOut, "Stopped after max steps (%d) without a final answer.\n", maxSteps)
			return "", 1, nil
		}
		role, _ := content["role"].(string)
		if role == "" {
			role = "model"
		}
		contents = append(contents, map[string]any{"role": role, "parts": parts})
		responseParts := make([]map[string]any, 0, len(fnCalls))
		for _, fc := range fnCalls {
			name, _ := fc["name"].(string)
			rawArgs := fc["args"]
			if rawArgs == nil {
				rawArgs = map[string]any{}
			}
			if !quiet {
				fmt.Fprintf(errOut, "[tool] %s(%s)\n", name, formatArgs(rawArgs))
			}
			res, _, err := runToolObj(ctx, tl, name, rawArgs)
			if err != nil {
				return "", 1, err
			}
			fnResp := map[string]any{"name": name, "response": res}
			if id, ok := fc["id"].(string); ok && id != "" {
				fnResp["id"] = id
			}
			responseParts = append(responseParts, map[string]any{"functionResponse": fnResp})
		}
		contents = append(contents, map[string]any{"role": "user", "parts": responseParts})
	}
	return "", 1, nil
}

func firstOpenAIMessage(resp map[string]any) map[string]any {
	choices, _ := resp["choices"].([]any)
	if len(choices) == 0 {
		return map[string]any{}
	}
	c0, _ := choices[0].(map[string]any)
	msg, _ := c0["message"].(map[string]any)
	if msg == nil {
		return map[string]any{}
	}
	return msg
}

func firstGeminiContent(resp map[string]any) map[string]any {
	cands, _ := resp["candidates"].([]any)
	if len(cands) == 0 {
		return map[string]any{}
	}
	c0, _ := cands[0].(map[string]any)
	content, _ := c0["content"].(map[string]any)
	if content == nil {
		return map[string]any{}
	}
	return content
}

type parsedCLI struct {
	provider string
	only     []string
	maxSteps int
	quiet    bool
	help     bool
	question string
	usageErr bool
}

func parseCLI(argv []string) parsedCLI {
	p := parsedCLI{maxSteps: 6}
	var parts []string
	for i := 0; i < len(argv); i++ {
		a := argv[i]
		switch {
		case a == "-h" || a == "--help":
			p.help = true
		case a == "--provider":
			if i+1 >= len(argv) {
				p.usageErr = true
				return p
			}
			i++
			p.provider = argv[i]
		case strings.HasPrefix(a, "--provider="):
			p.provider = strings.TrimPrefix(a, "--provider=")
		case a == "--only":
			if i+1 >= len(argv) {
				p.usageErr = true
				return p
			}
			i++
			p.only = splitCSV(argv[i])
		case strings.HasPrefix(a, "--only="):
			p.only = splitCSV(strings.TrimPrefix(a, "--only="))
		case a == "--max-steps":
			if i+1 >= len(argv) {
				p.usageErr = true
				return p
			}
			i++
			n, err := strconv.Atoi(argv[i])
			if err != nil || n < 1 {
				p.usageErr = true
				return p
			}
			p.maxSteps = n
		case strings.HasPrefix(a, "--max-steps="):
			n, err := strconv.Atoi(strings.TrimPrefix(a, "--max-steps="))
			if err != nil || n < 1 {
				p.usageErr = true
				return p
			}
			p.maxSteps = n
		case a == "-q" || a == "--quiet":
			p.quiet = true
		case a == "--":
			parts = append(parts, argv[i+1:]...)
			i = len(argv)
		case strings.HasPrefix(a, "-"):
			p.usageErr = true
			return p
		default:
			parts = append(parts, a)
		}
	}
	if p.provider != "" && p.provider != "openai" && p.provider != "anthropic" && p.provider != "gemini" {
		p.usageErr = true
		return p
	}
	p.question = strings.TrimSpace(strings.Join(parts, " "))
	return p
}

func splitCSV(s string) []string {
	var out []string
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part != "" {
			out = append(out, part)
		}
	}
	return out
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

func run(ctx context.Context, argv []string, deps runDeps) (int, error) {
	if deps.out == nil {
		deps.out = os.Stdout
	}
	if deps.err == nil {
		deps.err = os.Stderr
	}
	if deps.getenv == nil {
		deps.getenv = os.Getenv
	}

	cli := parseCLI(argv)
	if cli.usageErr {
		fmt.Fprintln(deps.out, usageLine)
		return 2, nil
	}
	if cli.help {
		fmt.Fprintln(deps.out, usageLine)
		return 0, nil
	}
	if cli.question == "" {
		fmt.Fprintln(deps.out, usageLine)
		return 2, nil
	}

	provider := cli.provider
	if provider == "" {
		provider = detectProvider(deps.getenv)
	}

	tl := deps.tools
	if tl == nil {
		opts := []tools.Option{tools.WithLimit(3)}
		if len(cli.only) > 0 {
			opts = append(opts, tools.WithOnly(cli.only...))
		}
		var err error
		tl, err = tools.New(nil, opts...) // reads WIKIVECTORS_KEY
		if err != nil {
			return 1, err
		}
	}

	var (
		text string
		code int
		err  error
	)
	switch provider {
	case "anthropic":
		llm := deps.llm
		if llm == nil {
			llm = callAnthropic(deps.getenv)
		}
		text, code, err = runAnthropic(ctx, cli.question, tl, llm, cli.maxSteps, deps.err, cli.quiet)
	case "gemini":
		llm := deps.llm
		if llm == nil {
			llm = callGemini(deps.getenv)
		}
		text, code, err = runGemini(ctx, cli.question, tl, llm, cli.maxSteps, deps.err, cli.quiet)
	default:
		llm := deps.llm
		if llm == nil {
			llm = callOpenAI(deps.getenv)
		}
		text, code, err = runOpenAI(ctx, cli.question, tl, llm, cli.maxSteps, deps.err, cli.quiet)
	}
	if err != nil {
		return 1, err
	}
	if text != "" {
		fmt.Fprintln(deps.out, text)
	}
	return code, nil
}

func main() {
	code, err := run(context.Background(), os.Args[1:], runDeps{})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	os.Exit(code)
}
