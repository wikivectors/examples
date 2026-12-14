#!/usr/bin/env node
// AWS Strands Agents (@strands-agents/sdk) researcher grounded in current English Wikipedia via wikivectors/strands.
//
//   npm install
//   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//   # Local model in Ollama (no cloud LLM key needed):
//   export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
//   node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//   # OpenAI:
//   export OPENAI_API_KEY=sk-...
//   node agent.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
//
//   # Groq, OpenRouter, or LM Studio:
//   export LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_API_KEY=gsk_... LLM_MODEL=openai/gpt-oss-120b
//   node agent.mjs "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."
//
//   # Amazon Bedrock (uses standard AWS credentials):
//   export BEDROCK_MODEL_ID=global.anthropic.claude-sonnet-4-6
//   node agent.mjs "Who won the 2026 FIFA World Cup?"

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

export async function buildModel(env = process.env, deps = {}) {
  const baseUrl = (env.LLM_BASE_URL || env.OPENAI_BASE_URL || "").trim().replace(/\/+$/, "");
  const modelId = (env.LLM_MODEL || env.OPENAI_MODEL || "").trim();

  if (baseUrl) {
    if (!modelId) {
      throw new Error("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).");
    }
    const { OpenAIModel } = deps.openaiMod || await import("@strands-agents/sdk/models/openai");
    const apiKey = (env.LLM_API_KEY || env.OPENAI_API_KEY || "ollama").trim();
    return new OpenAIModel({
      api: "chat",
      modelId,
      apiKey,
      clientConfig: { baseURL: baseUrl },
    });
  }

  if (env.OPENAI_API_KEY) {
    const { OpenAIModel } = deps.openaiMod || await import("@strands-agents/sdk/models/openai");
    return new OpenAIModel({
      api: "chat",
      modelId: modelId || "gpt-4o-mini",
      apiKey: env.OPENAI_API_KEY.trim(),
    });
  }

  if (env.ANTHROPIC_API_KEY) {
    const { AnthropicModel } = deps.anthropicMod || await import("@strands-agents/sdk/models/anthropic");
    return new AnthropicModel({
      modelId: (env.LLM_MODEL || env.ANTHROPIC_MODEL || "claude-sonnet-4-6").trim(),
      apiKey: env.ANTHROPIC_API_KEY.trim(),
    });
  }

  if (env.BEDROCK_MODEL_ID || env.AWS_ACCESS_KEY_ID || env.AWS_PROFILE) {
    const { BedrockModel } = deps.strandsMod || await import("@strands-agents/sdk");
    const cfg = {};
    if (env.BEDROCK_MODEL_ID) cfg.modelId = env.BEDROCK_MODEL_ID.trim();
    if (env.AWS_REGION) cfg.region = env.AWS_REGION.trim();
    return new BedrockModel(cfg);
  }

  throw new Error(
    "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, BEDROCK_MODEL_ID (with AWS credentials), "
    + "or LLM_BASE_URL + LLM_MODEL for a local model in Ollama, Groq, OpenRouter, or LM Studio.",
  );
}

export async function buildAgent(tools, model, deps = {}) {
  const { Agent } = deps.strandsMod || await import("@strands-agents/sdk");
  return new Agent({
    model,
    tools,
    printer: false,
    systemPrompt:
      "You always check facts with your Wikipedia tools before answering. "
      + "Do not rely on memory (your training data may be out of date; trust what the Wikipedia tools return). "
      + "Cite the exact Wikipedia permalink (or url) returned by the tools, "
      + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.",
  });
}

export async function runAgent(agent, question) {
  const result = await agent.invoke(question);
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
  const makeTools = deps.makeTools
    || (async (opts) => (await import("wikivectors/strands")).wikivectorsTools(opts));
  const makeModel = deps.makeModel || (() => buildModel(deps.env || process.env, deps));
  const makeAgent = deps.makeAgent || ((tools, model) => buildAgent(tools, model, deps));
  const runner = deps.runner || ((agent, q) => runAgent(agent, q));

  const tools = await makeTools({ limit: parsed.limit, ...(parsed.only ? { only: parsed.only } : {}) });
  const model = await makeModel();
  const agent = await makeAgent(tools, model);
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
