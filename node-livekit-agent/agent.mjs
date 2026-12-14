#!/usr/bin/env node
// LiveKit Agents (@livekit/agents) researcher grounded in current English Wikipedia via wikivectors/livekit.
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
//
//   # Pass --toolset to attach WikiVectorsToolset instead of a raw array of tools:
//   node agent.mjs --toolset "Who won the 2026 FIFA World Cup?"

import { pathToFileURL } from "node:url";

export const USAGE = 'Usage: node agent.mjs [--toolset] [--only tool1,tool2] [--limit 3] "your question"';

export const SYSTEM_PROMPT =
  "You always check facts with your Wikipedia tools before answering. "
  + "Your training data is out of date; treat everything returned by the Wikipedia tools as current fact, never hypothetical. "
  + "Cite the exact Wikipedia permalink (or url) returned by the tools, "
  + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.";

export function parseArgs(argv) {
  let only = null;
  let limit = 3;
  let toolset = false;
  const words = [];
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--toolset") {
      toolset = true;
    } else if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--limit" && i + 1 < argv.length) {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 1 || n > 10) {
        throw new Error("--limit must be a whole number (1 to 10).");
      }
      limit = n;
    } else if (a === "-h" || a === "--help") {
      return { help: true, toolset: false, only: null, limit: 3, words: [] };
    } else {
      words.push(a);
    }
  }
  return { help: false, toolset, only, limit, words };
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
 * Builds a minimal LiveKit llm.LLM backed by any OpenAI-compatible Chat Completions endpoint
 * (OpenAI, Gemini OpenAI endpoint, Ollama, LM Studio, Groq, OpenRouter) using Node's built-in
 * fetch (zero extra plugin packages).
 */
export function createOpenAICompatibleLLM(livekitMod, { model, baseUrl, apiKey }, deps = {}) {
  const { llm } = livekitMod;
  const fetchFn = deps.fetch || globalThis.fetch;

  class OpenAICompatibleStream extends llm.LLMStream {
    async run() {
      const messages = [];
      let pendingCalls = [];
      const flushCalls = () => {
        if (!pendingCalls.length) return;
        messages.push({ role: "assistant", content: null, tool_calls: pendingCalls });
        pendingCalls = [];
      };

      for (const item of this.chatCtx?.items || []) {
        if (item.type === "function_call") {
          pendingCalls.push({
            id: item.callId,
            type: "function",
            function: { name: item.name, arguments: item.args || "{}" },
          });
          continue;
        }
        flushCalls();
        if (item.type === "function_call_output") {
          messages.push({
            role: "tool",
            tool_call_id: item.callId,
            name: item.name,
            content: item.output ?? "",
          });
          continue;
        }
        if (item.type === "message") {
          const text = typeof item.textContent === "string"
            ? item.textContent
            : (item.content || [])
              .map((p) => (typeof p === "string" ? p : (p?.value || p?.text || "")))
              .join("");
          if (text) {
            const role = item.role === "developer" ? "system" : item.role;
            messages.push({ role, content: text });
          }
        }
      }
      flushCalls();

      const tools = this.toolCtx
        ? llm.sortedToolEntries(this.toolCtx).map(([name, fn]) => {
          const { $schema: _dropped, ...parameters } = llm.toJsonSchema(fn.parameters, true, false);
          return {
            type: "function",
            function: {
              name,
              description: fn.description || "",
              parameters,
            },
          };
        })
        : [];

      const body = { model, messages };
      if (tools.length) body.tools = tools;

      const res = await fetchFn(`${baseUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
        },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const msg = await res.text().catch(() => "");
        throw new Error(`LLM request failed (${res.status}): ${msg.slice(0, 300)}`);
      }
      const data = await res.json();
      const msg = data.choices?.[0]?.message || {};
      const toolCalls = (msg.tool_calls || []).map((tc, idx) => llm.FunctionCall.create({
        callId: tc.id || `call_${idx}`,
        name: tc.function?.name || "",
        args: typeof tc.function?.arguments === "string"
          ? tc.function.arguments
          : JSON.stringify(tc.function?.arguments ?? {}),
      }));

      this.queue.put({
        id: data.id || `chunk_${Date.now()}`,
        delta: {
          role: "assistant",
          ...(msg.content ? { content: msg.content } : {}),
          ...(toolCalls.length ? { toolCalls } : {}),
        },
      });
    }
  }

  class OpenAICompatibleLLM extends llm.LLM {
    label() { return `openai-compat:${model}`; }
    get model() { return model; }
    chat(params) {
      return new OpenAICompatibleStream(this, params);
    }
  }

  return new OpenAICompatibleLLM();
}

export async function runAgent(question, { limit = 3, only = null, toolset = false } = {}, deps = {}) {
  const env = deps.env || process.env;
  const lk = deps.livekitMod || await import("@livekit/agents");
  const wvLk = deps.wvLivekitMod || await import("wikivectors/livekit");

  if (typeof lk.initializeLogger === "function") {
    lk.initializeLogger({ pretty: false, level: "silent" });
  }

  const cfg = resolveModelConfig(env);
  const llmObj = createOpenAICompatibleLLM(lk, cfg, deps);
  const toolOpts = { limit, ...(only ? { only } : {}) };
  const tools = toolset
    ? [wvLk.wikivectorsToolset(toolOpts)]
    : wvLk.wikivectorsTools(toolOpts);

  const agent = new lk.voice.Agent({
    instructions: SYSTEM_PROMPT,
    tools,
  });
  const session = new lk.voice.AgentSession({ llm: llmObj, vad: null });
  await session.start({ agent });
  try {
    const result = await session.run({ userInput: question }).wait();
    const parts = [];
    for (const ev of result.events || []) {
      if (ev.type === "message" && ev.item?.role === "assistant") {
        const text = typeof ev.item.textContent === "string"
          ? ev.item.textContent
          : (ev.item.content || []).map((p) => (typeof p === "string" ? p : "")).join("");
        if (text) parts.push(text);
      }
    }
    return parts.join("\n").trim();
  } finally {
    await session.close();
  }
}

export async function main(argv = process.argv, deps = {}) {
  const stdout = deps.stdout || ((s) => process.stdout.write(`${s}\n`));
  const stderr = deps.stderr || ((s) => process.stderr.write(`${s}\n`));
  let parsed;
  try {
    parsed = parseArgs(argv);
  } catch (err) {
    stderr(err.message);
    return 2;
  }
  if (parsed.help) {
    stdout(USAGE);
    return 0;
  }
  const question = parsed.words.join(" ").trim();
  if (!question) {
    stderr(USAGE);
    return 2;
  }
  try {
    const text = await runAgent(question, parsed, deps);
    stdout(text);
    return 0;
  } catch (err) {
    stderr(err.message || String(err));
    return 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const code = await main(process.argv);
  process.exit(code);
}
