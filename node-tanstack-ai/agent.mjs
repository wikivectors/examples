#!/usr/bin/env node
// TanStack AI (@tanstack/ai) researcher grounded in current English Wikipedia via wikivectors/tanstack-ai.
//
//   npm install
//   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//   # Local model in Ollama (no cloud LLM key needed):
//   export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//   node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//   # OpenAI, Gemini, Groq, OpenRouter, or LM Studio:
//   export OPENAI_API_KEY=sk-...          # or GEMINI_API_KEY=...
//   node agent.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

import { pathToFileURL } from "node:url";

export const USAGE = 'Usage: node agent.mjs [--only tool1,tool2] [--limit 3] "your question"';

export const SYSTEM_PROMPT =
  "Always verify facts with your Wikipedia tools before answering. "
  + "Do not rely on memory (your training data may be out of date). "
  + "Include the exact Wikipedia permalink (or url) returned by the tools, "
  + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.";

export function parseArgs(argv) {
  let only = null;
  let limit = 3;
  const words = [];
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--limit" && i + 1 < argv.length) {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 1 || n > 10) {
        throw new Error("--limit must be a whole number (1 to 10).");
      }
      limit = n;
    } else if (a === "-h" || a === "--help") {
      return { help: true, only: null, limit: 3, words: [] };
    } else {
      words.push(a);
    }
  }
  return { help: false, only, limit, words };
}

export function resolveModelConfig(env = process.env) {
  const baseUrl = (env.LLM_BASE_URL || env.OPENAI_BASE_URL || "").trim().replace(/\/+$/, "");
  const model = (env.LLM_MODEL || env.OPENAI_MODEL || "").trim();

  if (baseUrl) {
    if (!model) {
      throw new Error("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).");
    }
    const apiKey = (env.LLM_API_KEY || env.OPENAI_API_KEY || "ollama").trim();
    return { model, baseUrl, apiKey };
  }

  if (env.OPENAI_API_KEY) {
    return {
      model: model || "gpt-4o-mini",
      baseUrl: "https://api.openai.com/v1",
      apiKey: env.OPENAI_API_KEY.trim(),
    };
  }

  if (env.GEMINI_API_KEY || env.GOOGLE_API_KEY) {
    return {
      model: model || "gemini-2.5-flash",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
      apiKey: (env.GEMINI_API_KEY || env.GOOGLE_API_KEY).trim(),
    };
  }

  throw new Error(
    "Set OPENAI_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY), "
    + "or LLM_BASE_URL + LLM_MODEL for a local model in Ollama, Groq, OpenRouter, or LM Studio.",
  );
}

/**
 * Minimal TanStack AI TextAdapter backed by any OpenAI-compatible Chat Completions endpoint
 * (OpenAI, Gemini OpenAI endpoint, Ollama, LM Studio, Groq, OpenRouter) using Node's built-in
 * fetch (zero extra adapter packages).
 */
export function createOpenAICompatibleAdapter({ model, baseUrl, apiKey }, deps = {}) {
  const fetchFn = deps.fetch || globalThis.fetch;
  let callCount = 0;

  return {
    kind: "text",
    name: "openai-compatible",
    model,
    async *chatStream(options) {
      callCount++;
      const runId = options.runId || `wv-run-${callCount}`;
      const threadId = options.threadId;

      const messages = [];
      for (const sys of options.systemPrompts || []) {
        const text = typeof sys === "string" ? sys : sys?.content;
        if (text) messages.push({ role: "system", content: text });
      }
      for (const m of options.messages || []) {
        if (m.role === "tool") {
          messages.push({
            role: "tool",
            tool_call_id: m.toolCallId,
            content: typeof m.content === "string" ? m.content : JSON.stringify(m.content ?? ""),
          });
        } else if (m.role === "assistant" && Array.isArray(m.toolCalls) && m.toolCalls.length > 0) {
          messages.push({
            role: "assistant",
            content: typeof m.content === "string" ? m.content : null,
            tool_calls: m.toolCalls.map((tc) => ({
              id: tc.id,
              type: "function",
              function: {
                name: tc.function?.name ?? tc.name,
                arguments: typeof tc.function?.arguments === "string"
                  ? tc.function.arguments
                  : JSON.stringify(tc.function?.arguments ?? {}),
              },
            })),
          });
        } else {
          messages.push({
            role: m.role,
            content: typeof m.content === "string" ? m.content : JSON.stringify(m.content ?? ""),
          });
        }
      }

      const body = { model, messages };
      if (Array.isArray(options.tools) && options.tools.length > 0) {
        body.tools = options.tools.map((t) => ({
          type: "function",
          function: {
            name: t.name,
            description: t.description,
            parameters: t.inputSchema || { type: "object", properties: {} },
          },
        }));
      }

      yield { type: "RUN_STARTED", runId, threadId, model, timestamp: Date.now() };

      const res = await fetchFn(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const msg = `LLM HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`;
        yield { type: "RUN_ERROR", model, timestamp: Date.now(), message: msg, error: { message: msg } };
        return;
      }

      const data = await res.json();
      const msg = data.choices?.[0]?.message || {};
      const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];

      if (msg.content) {
        const messageId = `${runId}-text`;
        yield { type: "TEXT_MESSAGE_START", messageId, role: "assistant", model, timestamp: Date.now() };
        yield { type: "TEXT_MESSAGE_CONTENT", messageId, delta: msg.content, model, timestamp: Date.now() };
        yield { type: "TEXT_MESSAGE_END", messageId, model, timestamp: Date.now() };
      }

      for (const [index, tc] of toolCalls.entries()) {
        const toolCallId = tc.id || `call-${callCount}-${index}`;
        yield {
          type: "TOOL_CALL_START",
          toolCallId,
          toolCallName: tc.function.name,
          model,
          timestamp: Date.now(),
          index,
        };
        yield {
          type: "TOOL_CALL_ARGS",
          toolCallId,
          delta: typeof tc.function.arguments === "string"
            ? tc.function.arguments
            : JSON.stringify(tc.function.arguments ?? {}),
          model,
          timestamp: Date.now(),
        };
        yield { type: "TOOL_CALL_END", toolCallId, model, timestamp: Date.now() };
      }

      yield {
        type: "RUN_FINISHED",
        runId,
        threadId,
        model,
        timestamp: Date.now(),
        finishReason: toolCalls.length > 0 ? "tool_calls" : "stop",
      };
    },
  };
}

export async function runAgent(question, { adapter, tools, threadId = "wikivectors-example" }, deps = {}) {
  let chatFn = deps.chat;
  if (!chatFn) {
    const mod = await import("@tanstack/ai");
    chatFn = mod.chat;
  }
  const result = await chatFn({
    adapter,
    threadId,
    systemPrompts: [SYSTEM_PROMPT],
    tools,
    messages: [{ role: "user", content: question }],
    stream: false,
  });
  return typeof result === "string" ? result : (result?.text ?? "");
}

export async function main(argv = process.argv, deps = {}) {
  const out = deps.out || process.stdout;
  const err = deps.err || process.stderr;
  let parsed;
  try {
    parsed = parseArgs(argv);
  } catch (e) {
    err.write(`${e.message}\n`);
    return 2;
  }

  if (parsed.help) {
    out.write(`${USAGE}\n`);
    return 0;
  }
  if (parsed.words.length === 0) {
    out.write(`${USAGE}\n`);
    return 2;
  }

  const question = parsed.words.join(" ");
  let makeTools = deps.makeTools;
  if (!makeTools) {
    const mod = await import("wikivectors/tanstack-ai");
    makeTools = mod.wikivectorsTools;
  }

  const tools = makeTools({
    limit: parsed.limit,
    only: parsed.only ?? undefined,
  });
  const adapter = deps.adapter || createOpenAICompatibleAdapter(
    resolveModelConfig(deps.env || process.env),
    deps,
  );
  const runner = deps.runner || runAgent;
  const text = await runner(question, { adapter, tools });
  out.write(`${String(text).trim()}\n`);
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().then((code) => {
    process.exitCode = code;
  });
}
