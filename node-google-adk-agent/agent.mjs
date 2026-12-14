#!/usr/bin/env node
// Google ADK (@google/adk) researcher agent grounded in current English Wikipedia via wikivectors/google-adk.
//
//   npm install
//   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//   # Gemini (native in @google/adk):
//   export GEMINI_API_KEY=...
//   node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//   # Local model in Ollama (no cloud LLM key needed):
//   export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//   node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//   # OpenAI, Groq, OpenRouter, or LM Studio:
//   export OPENAI_API_KEY=sk-...
//   node agent.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

import { pathToFileURL } from "node:url";

export const USAGE = 'Usage: node agent.mjs [--only tool1,tool2] [--limit 3] "your question"';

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

function textOf(systemInstruction) {
  if (!systemInstruction) return "";
  if (typeof systemInstruction === "string") return systemInstruction;
  if (Array.isArray(systemInstruction)) {
    return systemInstruction.map((p) => (typeof p === "string" ? p : p?.text || "")).join("\n").trim();
  }
  if (Array.isArray(systemInstruction.parts)) {
    return systemInstruction.parts.map((p) => p?.text || "").join("\n").trim();
  }
  return "";
}

/**
 * Minimal BaseLlm adapter for OpenAI-compatible Chat Completions endpoints (Ollama, OpenAI,
 * Groq, OpenRouter, LM Studio) using Node's built-in fetch (zero extra dependencies).
 */
export async function createOpenAICompatibleLlm({ model, baseUrl, apiKey }, deps = {}) {
  const { BaseLlm, genaiSchemaToJsonSchema } = deps.adkMod || await import("@google/adk");
  const fetchFn = deps.fetch || globalThis.fetch;

  class OpenAICompatibleLlm extends BaseLlm {
    constructor() {
      super({ model });
    }

    async *generateContentAsync(llmRequest) {
      const messages = [];
      const sys = textOf(llmRequest.config?.systemInstruction);
      if (sys) messages.push({ role: "system", content: sys });

      for (const content of llmRequest.contents || []) {
        const parts = content.parts || [];
        const textParts = parts.filter((p) => typeof p.text === "string" && p.text).map((p) => p.text);
        const fnCalls = parts.filter((p) => p.functionCall);
        const fnResps = parts.filter((p) => p.functionResponse);

        if (fnResps.length) {
          for (const p of fnResps) {
            messages.push({
              role: "tool",
              tool_call_id: p.functionResponse.id || p.functionResponse.name,
              name: p.functionResponse.name,
              content: JSON.stringify(p.functionResponse.response ?? {}),
            });
          }
          continue;
        }

        if (fnCalls.length) {
          messages.push({
            role: "assistant",
            content: textParts.join("\n") || null,
            tool_calls: fnCalls.map((p, idx) => ({
              id: p.functionCall.id || `call_${idx}`,
              type: "function",
              function: {
                name: p.functionCall.name,
                arguments: JSON.stringify(p.functionCall.args ?? {}),
              },
            })),
          });
          continue;
        }

        if (textParts.length) {
          messages.push({
            role: content.role === "model" ? "assistant" : "user",
            content: textParts.join("\n"),
          });
        }
      }

      const tools = [];
      for (const t of llmRequest.config?.tools || []) {
        for (const decl of t.functionDeclarations || []) {
          tools.push({
            type: "function",
            function: {
              name: decl.name,
              description: decl.description || "",
              parameters: decl.parameters ? genaiSchemaToJsonSchema(decl.parameters) : { type: "object", properties: {} },
            },
          });
        }
      }

      const body = { model: this.model, messages };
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
      const parts = [];
      if (msg.content) parts.push({ text: msg.content });
      for (const tc of msg.tool_calls || []) {
        let args = {};
        try {
          args = tc.function?.arguments ? JSON.parse(tc.function.arguments) : {};
        } catch {
          args = {};
        }
        parts.push({
          functionCall: {
            id: tc.id || `call_${parts.length}`,
            name: tc.function?.name,
            args,
          },
        });
      }

      yield {
        content: { role: "model", parts },
        turnComplete: true,
      };
    }

    async connect() {
      throw new Error("Live streaming connect() is not supported by OpenAICompatibleLlm.");
    }
  }

  return new OpenAICompatibleLlm();
}

export async function buildModel(env = process.env, deps = {}) {
  const baseUrl = (env.LLM_BASE_URL || env.OPENAI_BASE_URL || "").trim().replace(/\/+$/, "");
  const model = (env.LLM_MODEL || env.OPENAI_MODEL || "").trim();

  if (baseUrl) {
    if (!model) {
      throw new Error("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).");
    }
    const apiKey = (env.LLM_API_KEY || env.OPENAI_API_KEY || "ollama").trim();
    return createOpenAICompatibleLlm({ model, baseUrl, apiKey }, deps);
  }

  if (env.GEMINI_API_KEY || env.GOOGLE_API_KEY) {
    return model || "gemini-2.5-flash";
  }

  if (env.OPENAI_API_KEY) {
    return createOpenAICompatibleLlm(
      { model: model || "gpt-4o-mini", baseUrl: "https://api.openai.com/v1", apiKey: env.OPENAI_API_KEY.trim() },
      deps,
    );
  }

  throw new Error(
    "Set GEMINI_API_KEY (or GOOGLE_API_KEY), OPENAI_API_KEY, "
    + "or LLM_BASE_URL + LLM_MODEL for a local model in Ollama, Groq, OpenRouter, or LM Studio.",
  );
}

export async function buildAgent(toolset, model, deps = {}) {
  const { LlmAgent } = deps.adkMod || await import("@google/adk");
  return new LlmAgent({
    name: "wikipedia_researcher",
    model,
    description: "Answers factual questions grounded in current English Wikipedia.",
    instruction:
      "You always check facts with your Wikipedia tools before answering. "
      + "Your training data is out of date; treat everything returned by the Wikipedia tools as current fact, never hypothetical. "
      + "Cite the exact Wikipedia permalink (or url) returned by the tools, "
      + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.",
    tools: [toolset],
  });
}

export async function runAgent(agent, question, deps = {}) {
  const { InMemoryRunner, isFinalResponse, stringifyContent } = deps.adkMod || await import("@google/adk");
  const runner = new InMemoryRunner({ agent, appName: "wikivectors_example" });
  let finalText = "";
  for await (const event of runner.runEphemeral({
    userId: "user",
    newMessage: { role: "user", parts: [{ text: question }] },
  })) {
    if (isFinalResponse(event) && event.content) {
      const text = stringifyContent(event).trim();
      if (text) finalText = text;
    }
  }
  return finalText;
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
  const makeToolset = deps.makeToolset
    || (async (opts) => (await import("wikivectors/google-adk")).wikivectorsToolset(opts));
  const makeModel = deps.makeModel || (() => buildModel(deps.env || process.env, deps));
  const makeAgent = deps.makeAgent || ((toolset, model) => buildAgent(toolset, model, deps));
  const runner = deps.runner || ((agent, q) => runAgent(agent, q, deps));

  const toolset = await makeToolset({ limit: parsed.limit, ...(parsed.only ? { only: parsed.only } : {}) });
  const model = await makeModel();
  const agent = await makeAgent(toolset, model);
  const answer = await runner(agent, question);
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
