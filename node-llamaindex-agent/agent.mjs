#!/usr/bin/env node
// LlamaIndex.TS researcher and retriever grounded in current English Wikipedia via wikivectors/llamaindex.
//
//   npm install
//   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//   # OpenAI:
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
//
//   # Retriever only (no LLM key needed):
//   node agent.mjs --retrieve --limit 3 "who won the 2026 FIFA World Cup"

import { pathToFileURL } from "node:url";

export const USAGE = 'Usage: node agent.mjs [--retrieve] [--only tool1,tool2] [--limit 3] "your question"';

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

export async function buildLLM(env = process.env, deps = {}) {
  const baseUrl = (env.LLM_BASE_URL || env.OPENAI_BASE_URL || "").trim().replace(/\/+$/, "");
  const model = (env.LLM_MODEL || env.OPENAI_MODEL || "").trim();
  const { openai } = deps.openaiMod || await import("@llamaindex/openai");

  if (baseUrl) {
    if (!model) {
      throw new Error("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).");
    }
    const apiKey = (env.LLM_API_KEY || env.OPENAI_API_KEY || "ollama").trim();
    return openai({ model, apiKey, baseURL: baseUrl });
  }

  if (env.OPENAI_API_KEY) {
    return openai({ model: model || "gpt-4o-mini", apiKey: env.OPENAI_API_KEY.trim() });
  }

  throw new Error(
    "Set OPENAI_API_KEY, or LLM_BASE_URL + LLM_MODEL for a local model in Ollama, Groq, OpenRouter, or LM Studio.",
  );
}

export async function buildAgent(tools, llm, deps = {}) {
  const { agent } = deps.workflowMod || await import("@llamaindex/workflow");
  return agent({
    name: "Wikipedia Researcher",
    description: "Answers factual questions using current English Wikipedia with citations.",
    systemPrompt:
      "You always check facts with your Wikipedia tools before answering. "
      + "Do not rely on memory (your training data may be out of date; trust what the Wikipedia tools return). "
      + "Cite the exact Wikipedia permalink (or url) returned by the tools, "
      + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.",
    tools,
    llm,
  });
}

export async function runAgent(agentWorkflow, question) {
  const event = await agentWorkflow.run(question);
  const result = event?.data?.result;
  if (typeof result === "string") return result.trim();
  if (Array.isArray(result)) {
    return result
      .map((part) => (typeof part === "string" ? part : part?.text ?? ""))
      .join("")
      .trim();
  }
  return String(result ?? "").trim();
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
    const makeRetriever = deps.makeRetriever
      || (async (opts) => new (await import("wikivectors/llamaindex")).WikiVectorsRetriever(opts));
    const retriever = await makeRetriever({ k: parsed.limit });
    const nodes = await retriever.retrieve(question);
    for (const { node, score } of nodes) {
      const m = node.metadata || {};
      const heading = m.section ? `${m.title} — ${m.section}` : m.title;
      out(`[${score != null ? Number(score).toFixed(2) : "-"}] ${heading}`);
      out(node.text);
      out(`Source: ${m.permalink || m.url || ""}`);
      out("");
    }
    return 0;
  }

  const makeTools = deps.makeTools
    || (async (opts) => (await import("wikivectors/llamaindex")).wikivectorsTools(opts));
  const makeLLM = deps.makeLLM || (() => buildLLM(deps.env || process.env, deps));
  const makeAgent = deps.makeAgent || ((tools, llm) => buildAgent(tools, llm, deps));
  const runner = deps.runner || ((wf, q) => runAgent(wf, q));

  const tools = await makeTools({ limit: parsed.limit, ...(parsed.only ? { only: parsed.only } : {}) });
  const llm = await makeLLM();
  const agentWorkflow = await makeAgent(tools, llm);
  const answer = await runner(agentWorkflow, question);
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
