#!/usr/bin/env node
// OpenAI Agents SDK (@openai/agents) researcher grounded in current English Wikipedia via wikivectors/openai-agents.
//
//   npm install
//   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//   # OpenAI (Responses API):
//   export OPENAI_API_KEY=sk-...
//   node researcher.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//   # Local model in Ollama (no OpenAI key needed):
//   export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//   node researcher.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
//
//   # Groq, OpenRouter, or LM Studio:
//   export LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_API_KEY=gsk_... LLM_MODEL=openai/gpt-oss-120b
//   node researcher.mjs "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."

import { pathToFileURL } from "node:url";

export const USAGE = 'Usage: node researcher.mjs [--only tool1,tool2] [--limit 3] "your question"';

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

export async function buildModel(env = process.env, deps = {}) {
  const baseUrl = (env.LLM_BASE_URL || env.OPENAI_BASE_URL || "").trim().replace(/\/+$/, "");
  const model = (env.LLM_MODEL || env.OPENAI_MODEL || "").trim();

  if (baseUrl) {
    if (!model) {
      throw new Error("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).");
    }
    const { OpenAIProvider, setTracingDisabled } = deps.agents || await import("@openai/agents");
    setTracingDisabled(true);
    const apiKey = (env.LLM_API_KEY || env.OPENAI_API_KEY || "ollama").trim();
    const provider = new OpenAIProvider({ apiKey, baseURL: baseUrl, useResponses: false });
    return provider.getModel(model);
  }

  if (env.OPENAI_API_KEY) {
    return model || "gpt-4o-mini";
  }

  throw new Error(
    "Set OPENAI_API_KEY, or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio.",
  );
}

export async function buildAgent(tools, model, deps = {}) {
  const { Agent } = deps.agents || await import("@openai/agents");
  return new Agent({
    name: "Wikipedia Researcher",
    instructions:
      "You always check facts with your Wikipedia tools before answering. "
      + "Do not rely on memory (your training data may be out of date). "
      + "Cite the exact Wikipedia permalink (or url) returned by the tools, "
      + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.",
    tools,
    model,
  });
}

export async function runAgent(agentObj, question, deps = {}) {
  const { run } = deps.agents || await import("@openai/agents");
  const result = await run(agentObj, question);
  return String(result.finalOutput ?? "").trim();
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
  const makeTools = deps.makeTools || (async (opts) => (await import("wikivectors/openai-agents")).wikivectorsTools(opts));
  const makeModel = deps.makeModel || (() => buildModel(deps.env || process.env, deps));
  const makeAgent = deps.makeAgent || ((tools, model) => buildAgent(tools, model, deps));
  const runner = deps.runner || ((agentObj, q) => runAgent(agentObj, q, deps));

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
