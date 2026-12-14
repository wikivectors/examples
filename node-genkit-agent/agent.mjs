#!/usr/bin/env node
// Firebase Genkit researcher and retriever grounded in current English Wikipedia via wikivectors/genkit.
//
//   npm install
//   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//   # Retriever only (no LLM key needed):
//   node agent.mjs --retrieve --limit 3 "who won the 2026 FIFA World Cup"
//
//   # Local model in Ollama (no cloud LLM key needed):
//   export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//   node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//   # Gemini, OpenAI, Groq, OpenRouter, or LM Studio:
//   export GEMINI_API_KEY=...             # or OPENAI_API_KEY=sk-...
//   node agent.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

import { pathToFileURL } from "node:url";

export const USAGE = 'Usage: node agent.mjs [--retrieve] [--only tool1,tool2] [--limit 3] "your question"';

export const SYSTEM_PROMPT =
  "You always check facts with your Wikipedia tools before answering. "
  + "Your training data is out of date; treat everything returned by the Wikipedia tools as current fact, never hypothetical. "
  + "Cite the exact Wikipedia permalink (or url) returned by the tools, "
  + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.";

export function parseArgs(argv) {
  let only = null;
  let limit = 3;
  let retrieve = false;
  const words = [];
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--retrieve") {
      retrieve = true;
    } else if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--limit" && i + 1 < argv.length) {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 1 || n > 10) {
        throw new Error("--limit must be a whole number (1 to 10).");
      }
      limit = n;
    } else if (a === "-h" || a === "--help") {
      return { help: true, retrieve: false, only: null, limit: 3, words: [] };
    } else {
      words.push(a);
    }
  }
  return { help: false, retrieve, only, limit, words };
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

  if (env.GEMINI_API_KEY || env.GOOGLE_API_KEY) {
    return {
      model: model || "gemini-2.5-flash",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
      apiKey: (env.GEMINI_API_KEY || env.GOOGLE_API_KEY).trim(),
    };
  }

  if (env.OPENAI_API_KEY) {
    return {
      model: model || "gpt-4o-mini",
      baseUrl: "https://api.openai.com/v1",
      apiKey: env.OPENAI_API_KEY.trim(),
    };
  }

  throw new Error(
    "Set GEMINI_API_KEY (or GOOGLE_API_KEY), OPENAI_API_KEY, "
    + "or LLM_BASE_URL + LLM_MODEL for a local model in Ollama, Groq, OpenRouter, or LM Studio.",
  );
}

/**
 * Registers a minimal Genkit custom model backed by any OpenAI-compatible Chat Completions
 * endpoint (Ollama, Gemini OpenAI endpoint, OpenAI, Groq, OpenRouter, LM Studio) using
 * Node's built-in fetch (zero extra provider packages).
 */
export function registerOpenAICompatibleModel(ai, { model, baseUrl, apiKey }, deps = {}) {
  const fetchFn = deps.fetch || globalThis.fetch;
  return ai.defineModel(
    {
      name: `openai-compat/${model}`,
      supports: { multiturn: true, tools: true, systemRole: true },
    },
    async (req) => {
      const messages = [];
      for (const m of req.messages || []) {
        const parts = m.content || [];
        const textParts = parts.filter((p) => typeof p.text === "string" && p.text).map((p) => p.text);
        const toolReqs = parts.filter((p) => p.toolRequest);
        const toolResps = parts.filter((p) => p.toolResponse);

        if (toolResps.length) {
          for (const p of toolResps) {
            messages.push({
              role: "tool",
              tool_call_id: p.toolResponse.ref || p.toolResponse.name,
              name: p.toolResponse.name,
              content: typeof p.toolResponse.output === "string"
                ? p.toolResponse.output
                : JSON.stringify(p.toolResponse.output ?? {}),
            });
          }
          continue;
        }

        if (toolReqs.length) {
          messages.push({
            role: "assistant",
            content: textParts.join("\n") || null,
            tool_calls: toolReqs.map((p, idx) => ({
              id: p.toolRequest.ref || `call_${idx}`,
              type: "function",
              function: {
                name: p.toolRequest.name,
                arguments: JSON.stringify(p.toolRequest.input ?? {}),
              },
            })),
          });
          continue;
        }

        if (textParts.length) {
          const role = m.role === "model" ? "assistant" : m.role;
          messages.push({ role, content: textParts.join("\n") });
        }
      }

      const tools = (req.tools || []).map((t) => ({
        type: "function",
        function: {
          name: t.name,
          description: t.description || "",
          parameters: t.inputSchema || { type: "object", properties: {} },
        },
      }));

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
      const content = [];
      if (msg.content) content.push({ text: msg.content });
      for (const tc of msg.tool_calls || []) {
        let input = {};
        try {
          input = tc.function?.arguments ? JSON.parse(tc.function.arguments) : {};
        } catch {
          input = {};
        }
        content.push({
          toolRequest: {
            ref: tc.id || `call_${content.length}`,
            name: tc.function?.name,
            input,
          },
        });
      }

      return {
        message: { role: "model", content },
        finishReason: "stop",
      };
    },
  );
}

export async function runRetrieve(question, limit, deps = {}) {
  const { genkit } = deps.genkitMod || await import("genkit");
  const { wikivectorsPlugin, wikivectorsRetrieverRef } = deps.wvGenkitMod || await import("wikivectors/genkit");
  const ai = genkit({ plugins: [wikivectorsPlugin({ k: limit })] });
  return ai.retrieve({ retriever: wikivectorsRetrieverRef, query: question, options: { k: limit } });
}

export async function runAgent(question, { limit, only }, deps = {}) {
  const { genkit } = deps.genkitMod || await import("genkit");
  const { wikivectorsTools } = deps.wvGenkitMod || await import("wikivectors/genkit");
  const cfg = (deps.resolveModel || resolveModelConfig)(deps.env || process.env);
  const ai = genkit({});
  const model = registerOpenAICompatibleModel(ai, cfg, deps);
  const tools = wikivectorsTools({ limit, ...(only ? { only } : {}) });
  const response = await ai.generate({
    model,
    system: SYSTEM_PROMPT,
    prompt: question,
    tools,
    maxTurns: 6,
  });
  return String(response.text ?? "").trim();
}

export async function main(argv = process.argv, deps = {}) {
  const out = deps.out || ((line) => console.log(line));
  const err = deps.err || ((line) => console.error(line));
  let parsed;
  try {
    parsed = parseArgs(argv);
  } catch (e) {
    err(e.message);
    return 2;
  }
  if (parsed.help) {
    out(USAGE);
    return 0;
  }
  if (!parsed.words.length) {
    out(USAGE);
    return 2;
  }

  const question = parsed.words.join(" ");

  if (parsed.retrieve) {
    const retrieveFn = deps.retrieve || ((q, k) => runRetrieve(q, k, deps));
    const docs = await retrieveFn(question, parsed.limit);
    for (const doc of docs) {
      const m = doc.metadata || {};
      const heading = m.section ? `${m.title} — ${m.section}` : m.title;
      out(`[${m.score != null ? Number(m.score).toFixed(2) : "-"}] ${heading}`);
      out(doc.text);
      out(`Source: ${m.permalink || m.url || ""}`);
      out("");
    }
    return 0;
  }

  const runner = deps.runner || ((q, opts) => runAgent(q, opts, deps));
  const answer = await runner(question, { limit: parsed.limit, only: parsed.only });
  out(String(answer).trim());
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().then((code) => {
    if (code) process.exitCode = code;
  }).catch((e) => {
    console.error(e.message || e);
    process.exitCode = 1;
  });
}
