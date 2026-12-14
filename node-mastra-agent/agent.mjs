#!/usr/bin/env node
// Mastra (@mastra/core) researcher grounded in current English Wikipedia via wikivectors/mastra.
//
//   npm install
//   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//   # OpenAI, Anthropic, or Google Gemini:
//   export OPENAI_API_KEY=sk-...
//   node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//   # Local model in Ollama (no cloud LLM key needed):
//   export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//   node agent.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
//
//   # Groq, OpenRouter, or LM Studio:
//   export LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_API_KEY=gsk_... LLM_MODEL=openai/gpt-oss-120b
//   node agent.mjs "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."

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

function withProvider(provider, model, fallback) {
  const m = (model || "").trim();
  if (!m) return `${provider}/${fallback}`;
  return m.includes("/") ? m : `${provider}/${m}`;
}

export function buildModel(env = process.env) {
  const baseUrl = (env.LLM_BASE_URL || env.OPENAI_BASE_URL || "").trim().replace(/\/+$/, "");
  const model = (env.LLM_MODEL || env.OPENAI_MODEL || "").trim();

  if (baseUrl) {
    if (!model) {
      throw new Error("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).");
    }
    const apiKey = (env.LLM_API_KEY || env.OPENAI_API_KEY || "ollama").trim();
    return {
      id: `openai/${model}`,
      url: baseUrl,
      apiKey,
    };
  }

  if (env.OPENAI_API_KEY) {
    return withProvider("openai", model, "gpt-4o-mini");
  }
  if (env.ANTHROPIC_API_KEY) {
    return withProvider("anthropic", model, "claude-sonnet-4-5");
  }
  if (env.GEMINI_API_KEY || env.GOOGLE_GENERATIVE_AI_API_KEY) {
    return withProvider("google", model, "gemini-2.5-flash");
  }

  throw new Error(
    "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, or LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio.",
  );
}

export async function buildAgent(tools, model, deps = {}) {
  const { Agent } = deps.mastra || await import("@mastra/core/agent");
  return new Agent({
    id: "wikipedia-researcher",
    name: "Wikipedia Researcher",
    instructions:
      "You always check facts with your Wikipedia tools before answering. "
      + "Do not rely on memory (your training data may be out of date; trust what the Wikipedia tools return). "
      + "Cite the exact Wikipedia permalink (or url) returned by the tools, "
      + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.",
    tools,
    model,
  });
}

export async function runAgent(agentObj, question) {
  const result = await agentObj.generate(question);
  return String(result.text ?? "").trim();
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
  const makeTools = deps.makeTools || (async (opts) => (await import("wikivectors/mastra")).wikivectorsTools(opts));
  const makeModel = deps.makeModel || (() => buildModel(deps.env || process.env));
  const makeAgent = deps.makeAgent || ((tools, model) => buildAgent(tools, model, deps));
  const runner = deps.runner || ((agentObj, q) => runAgent(agentObj, q));

  const tools = await makeTools({ limit: parsed.limit, ...(parsed.only ? { only: parsed.only } : {}) });
  const model = await makeModel();
  const agentObj = await makeAgent(tools, model);
  const answer = await runner(agentObj, question);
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
