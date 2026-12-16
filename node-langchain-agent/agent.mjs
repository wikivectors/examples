#!/usr/bin/env node
// LangChain.js researcher agent and WikiVectorsRetriever grounded in current English Wikipedia
// via wikivectors/langchain.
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
//   # OpenAI or Gemini:
//   export OPENAI_API_KEY=sk-...          # or GEMINI_API_KEY=...
//   node agent.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

import { pathToFileURL } from "node:url";

export const USAGE = 'Usage: node agent.mjs [--retrieve] [--only tool1,tool2] [--limit 3] "your question"';
export const SYSTEM_PROMPT =
  "Always verify facts with your Wikipedia tools before answering. "
  + "Do not rely on memory (your training data may be out of date). "
  + "Include the exact Wikipedia permalink (or url) returned by the tools, "
  + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.";
const MAX_STEPS = 6;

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

export function resolveApiKey(env = process.env) {
  return cleanApiKey(env?.WIKIVECTORS_KEY) || cleanApiKey(env?.WIKIVECTORS_API_KEY);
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
    return { model: model || "gpt-4o-mini", apiKey: env.OPENAI_API_KEY.trim() };
  }

  if (env.GEMINI_API_KEY || env.GOOGLE_API_KEY) {
    return {
      model: model || "gemini-2.5-flash",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai/",
      apiKey: (env.GEMINI_API_KEY || env.GOOGLE_API_KEY || "").trim(),
    };
  }

  throw new Error(
    "Set OPENAI_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY), "
    + "or LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio.",
  );
}

export async function createModel(config, deps = {}) {
  const ChatOpenAI = deps.ChatOpenAI ?? (await import("@langchain/openai")).ChatOpenAI;
  const opts = { model: config.model, apiKey: config.apiKey };
  if (config.baseUrl) {
    opts.configuration = { baseURL: config.baseUrl };
  }
  return new ChatOpenAI(opts);
}

function textContent(content) {
  if (typeof content === "string") return content.trim();
  if (Array.isArray(content)) {
    return content
      .map((part) => (typeof part === "string" ? part : part?.text || ""))
      .filter(Boolean)
      .join("\n")
      .trim();
  }
  return String(content ?? "").trim();
}

export async function runRetrieve(question, { limit = 3, env = process.env } = {}, deps = {}) {
  const apiKey = resolveApiKey(env);
  if (!apiKey && !deps.WikiVectorsRetriever) {
    throw new Error("Set WIKIVECTORS_KEY (or WIKIVECTORS_API_KEY). Get a free key at https://wikivectors.com/#get-key");
  }
  const RetrieverCtor = deps.WikiVectorsRetriever
    ?? (await import("wikivectors/langchain")).WikiVectorsRetriever;
  const retriever = new RetrieverCtor({ apiKey, k: limit });
  return retriever.invoke(question);
}

export async function runAgent(question, { limit = 3, only = null, env = process.env, maxSteps = MAX_STEPS } = {}, deps = {}) {
  const apiKey = resolveApiKey(env);
  if (!apiKey && !deps.wikivectorsTools) {
    throw new Error("Set WIKIVECTORS_KEY (or WIKIVECTORS_API_KEY). Get a free key at https://wikivectors.com/#get-key");
  }
  const model = deps.model ?? await createModel(resolveModelConfig(env), deps);
  const makeTools = deps.wikivectorsTools ?? (await import("wikivectors/langchain")).wikivectorsTools;
  const tools = makeTools({ apiKey, limit, ...(only ? { only } : {}) });
  const byName = new Map(tools.map((t) => [t.name, t]));

  const coreMsgs = (deps.SystemMessage && deps.HumanMessage && deps.ToolMessage)
    ? null
    : await import("@langchain/core/messages");
  const SystemMessage = deps.SystemMessage ?? coreMsgs.SystemMessage;
  const HumanMessage = deps.HumanMessage ?? coreMsgs.HumanMessage;
  const ToolMessage = deps.ToolMessage ?? coreMsgs.ToolMessage;

  const bound = model.bindTools(tools);
  const messages = [new SystemMessage(SYSTEM_PROMPT), new HumanMessage(question)];

  for (let step = 1; step <= maxSteps; step++) {
    const reply = await bound.invoke(messages);
    messages.push(reply);
    const calls = reply?.tool_calls || [];
    if (calls.length === 0) {
      return { text: textContent(reply?.content), steps: step };
    }
    for (const call of calls) {
      const tool = byName.get(call.name);
      const result = tool
        ? await tool.invoke(call.args || {})
        : { error: `unknown tool: ${call.name}` };
      const content = typeof result === "string" ? result : JSON.stringify(result);
      messages.push(new ToolMessage({ content, tool_call_id: call.id || call.name }));
    }
  }

  return {
    text: textContent(messages.at(-1)?.content) || "Reached maximum tool steps without a final answer.",
    steps: maxSteps,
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
      const docs = await runRetrieve(question, { limit: parsed.limit, env }, deps);
      for (let i = 0; i < docs.length; i++) {
        const doc = docs[i];
        const meta = doc?.metadata || {};
        const heading = meta.section ? `${meta.title || ""} — ${meta.section}` : (meta.title || "");
        const link = meta.permalink || meta.url || "";
        out.write(`[${i + 1}] ${heading}\n`);
        if (link) out.write(`    ${link}\n`);
        out.write(`    ${doc?.pageContent || ""}\n\n`);
      }
      if (docs.length > 0) {
        out.write("Source: English Wikipedia, CC BY-SA 4.0.\n");
      }
      return 0;
    }

    const { text } = await runAgent(
      question,
      { limit: parsed.limit, only: parsed.only, env },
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
