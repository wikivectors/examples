#!/usr/bin/env node
// VoltAgent (@voltagent/core) researcher and RAG retriever grounded in current English Wikipedia
// via wikivectors/voltagent.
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
//   # Always-on RAG mode (passes WikiVectorsRetriever as Agent's retriever):
//   node agent.mjs --rag "Who won the 2026 FIFA World Cup?"
//
//   # OpenAI, Gemini, Anthropic, Groq, OpenRouter, or LM Studio:
//   export OPENAI_API_KEY=sk-...          # or GEMINI_API_KEY=... / ANTHROPIC_API_KEY=...
//   node agent.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

import { pathToFileURL } from "node:url";

export const USAGE = 'Usage: node agent.mjs [--retrieve | --rag] [--only tool1,tool2] [--limit 3] "your question"';

export const SYSTEM_PROMPT =
  "You always check facts with your Wikipedia tools or retrieved Wikipedia context before answering. "
  + "Your training data is out of date; treat everything from Wikipedia as current fact, never hypothetical. "
  + "Cite the exact Wikipedia permalink (or url) returned by the tools, "
  + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.";

export function parseArgs(argv) {
  let only = null;
  let limit = 3;
  let retrieve = false;
  let rag = false;
  const words = [];
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--retrieve") {
      retrieve = true;
    } else if (a === "--rag") {
      rag = true;
    } else if (a === "--only" && i + 1 < argv.length) {
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--limit" && i + 1 < argv.length) {
      const n = Number(argv[++i]);
      if (!Number.isInteger(n) || n < 1 || n > 10) {
        throw new Error("--limit must be a whole number (1 to 10).");
      }
      limit = n;
    } else if (a === "-h" || a === "--help") {
      return { help: true, retrieve: false, rag: false, only: null, limit: 3, words: [] };
    } else {
      words.push(a);
    }
  }
  return { help: false, retrieve, rag, only, limit, words };
}

export function resolveModelConfig(env = process.env) {
  const baseUrl = (env.LLM_BASE_URL || env.OPENAI_BASE_URL || "").trim().replace(/\/+$/, "");
  const model = (env.LLM_MODEL || env.OPENAI_MODEL || "").trim();

  if (baseUrl) {
    if (!model) {
      throw new Error("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).");
    }
    const apiKey = (env.LLM_API_KEY || env.OPENAI_API_KEY || "ollama").trim();
    return { provider: "openai-compatible", model, baseUrl, apiKey };
  }

  if (env.OPENAI_API_KEY) {
    return { provider: "voltagent-string", model: model || "openai/gpt-4o-mini" };
  }

  if (env.GEMINI_API_KEY || env.GOOGLE_API_KEY) {
    return { provider: "voltagent-string", model: model || "google/gemini-2.5-flash" };
  }

  if (env.ANTHROPIC_API_KEY) {
    return { provider: "voltagent-string", model: model || "anthropic/claude-sonnet-4-5" };
  }

  throw new Error(
    "Set OPENAI_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY), ANTHROPIC_API_KEY, "
    + "or LLM_BASE_URL + LLM_MODEL for a local model in Ollama, Groq, OpenRouter, or LM Studio.",
  );
}

export async function createModel(config, deps = {}) {
  if (config.provider === "voltagent-string") {
    return config.model;
  }
  const createCompat = deps.createOpenAICompatible
    ?? (await import("@ai-sdk/openai-compatible")).createOpenAICompatible;
  const provider = createCompat({
    name: "openai-compatible",
    baseURL: config.baseUrl,
    apiKey: config.apiKey,
  });
  return provider.chatModel(config.model);
}

function unquote(val) {
  return val.length >= 2 && (val[0] === '"' || val[0] === "'") && val.at(-1) === val[0]
    ? val.slice(1, -1).trim()
    : val;
}

function cleanApiKey(raw) {
  if (typeof raw !== "string") return "";
  let val = unquote(raw.trim());
  if (/^bearer\s+/i.test(val)) {
    val = unquote(val.replace(/^bearer\s+/i, "").trim());
  }
  return val;
}

function resolveApiKey(env = process.env) {
  return cleanApiKey(env?.WIKIVECTORS_KEY) || cleanApiKey(env?.WIKIVECTORS_API_KEY);
}

export async function runRetrieve(question, { limit = 3, env = process.env } = {}, deps = {}) {
  const apiKey = resolveApiKey(env);
  if (!apiKey && !deps.wikivectorsRetriever) {
    throw new Error("Set WIKIVECTORS_KEY (or WIKIVECTORS_API_KEY). Get a free key at https://wikivectors.com/#get-key");
  }
  const makeRetriever = deps.wikivectorsRetriever
    ?? (await import("wikivectors/voltagent")).wikivectorsRetriever;
  const retriever = makeRetriever({ apiKey, limit });
  const context = new Map();
  const text = await retriever.retrieve(question, { context });
  const references = context.get("wikivectors.references") || [];
  return { text, references };
}

export async function runAgent(question, { limit = 3, only = null, rag = false, env = process.env } = {}, deps = {}) {
  const apiKey = resolveApiKey(env);
  if (!apiKey && !deps.wikivectorsToolkit && !deps.wikivectorsRetriever) {
    throw new Error("Set WIKIVECTORS_KEY (or WIKIVECTORS_API_KEY). Get a free key at https://wikivectors.com/#get-key");
  }
  const modelConfig = resolveModelConfig(env);
  const model = deps.model ?? await createModel(modelConfig, deps);
  const AgentCtor = deps.Agent ?? (await import("@voltagent/core")).Agent;

  const agentOpts = {
    name: "wikivectors-researcher",
    instructions: SYSTEM_PROMPT,
    model,
  };

  if (rag) {
    const makeRetriever = deps.wikivectorsRetriever
      ?? (await import("wikivectors/voltagent")).wikivectorsRetriever;
    agentOpts.retriever = makeRetriever({ apiKey, limit });
  } else {
    const makeToolkit = deps.wikivectorsToolkit
      ?? (await import("wikivectors/voltagent")).wikivectorsToolkit;
    agentOpts.tools = [makeToolkit({ apiKey, limit, ...(only ? { only } : {}) })];
  }

  const agent = new AgentCtor(agentOpts);
  const res = await agent.generateText(question);
  return {
    text: (res?.text ?? "").trim(),
    steps: res?.steps?.length ?? 0,
  };
}

export async function main(argv = process.argv, env = process.env, deps = {}) {
  const out = deps.stdout || process.stdout;
  const err = deps.stderr || process.stderr;
  let parsed;
  try {
    parsed = parseArgs(argv);
  } catch (e) {
    err.write(`${e.message}\n${USAGE}\n`);
    return 2;
  }
  if (parsed.help || parsed.words.length === 0) {
    out.write(`${USAGE}\n`);
    return parsed.help ? 0 : 2;
  }
  const question = parsed.words.join(" ");

  try {
    if (parsed.retrieve) {
      const { text, references } = await runRetrieve(question, { limit: parsed.limit, env }, deps);
      if (!text) {
        out.write("No matching Wikipedia passages found.\n");
        return 0;
      }
      out.write(`${text}\n`);
      if (references.length) {
        out.write(`\n(${references.length} passage${references.length === 1 ? "" : "s"} retrieved)\n`);
      }
      return 0;
    }

    const { text } = await runAgent(
      question,
      { limit: parsed.limit, only: parsed.only, rag: parsed.rag, env },
      deps,
    );
    out.write(`${text}\n`);
    return 0;
  } catch (e) {
    err.write(`Error: ${e.message}\n`);
    return 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const code = await main(process.argv, process.env);
  process.exit(code);
}
