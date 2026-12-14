#!/usr/bin/env node
/**
 * Tool-calling agent with current English Wikipedia via wikivectors/tools.
 *
 * Works with OpenAI (and OpenRouter, Groq, Ollama, LM Studio), Anthropic, or Google
 * Gemini, with no extra dependencies beyond `wikivectors` (Node 18+).
 *
 *   npm install
 *   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
 *
 *   # Local model in Ollama (no LLM key needed):
 *   export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3:4b
 *   node agent.mjs "Who won the 2026 FIFA World Cup, and who scored in the final?"
 *
 *   # OpenAI:
 *   export OPENAI_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
 *   node agent.mjs "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
 *
 *   # Anthropic:
 *   export ANTHROPIC_API_KEY=sk-ant-... LLM_MODEL=claude-sonnet-4-5
 *   node agent.mjs "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."
 *
 *   # Google Gemini:
 *   export GEMINI_API_KEY=... LLM_MODEL=gemini-2.5-flash
 *   node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
 */
import path from "node:path";
import { fileURLToPath } from "node:url";

const SYSTEM =
  "You are a factual assistant with tools that read current English Wikipedia. "
  + "Use the tools before answering questions about facts, people, places, numbers, or recent events. "
  + "Cite the Wikipedia permalink (or url) from the tool results, and note Wikipedia (CC BY-SA 4.0). "
  + "If the tools do not have the answer, say so instead of guessing.";

const USAGE =
  'Usage: node agent.mjs [--provider openai|anthropic|gemini] [--only tool1,tool2] '
  + '[--max-steps 6] [--quiet] "your question"';

export function detectProvider(env = process.env) {
  if (env.LLM_BASE_URL || env.OPENAI_BASE_URL || env.OPENAI_API_KEY) {
    return "openai";
  }
  if (env.ANTHROPIC_API_KEY) {
    return "anthropic";
  }
  if (env.GEMINI_API_KEY || env.GOOGLE_API_KEY) {
    return "gemini";
  }
  return "openai";
}

async function postJson(url, payload, headers) {
  const resp = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  });
  const text = await resp.text();
  if (!resp.ok) {
    throw new Error(`LLM HTTP ${resp.status}: ${text.trim().slice(0, 400)}`);
  }
  return JSON.parse(text);
}

async function callOpenAI(messages, toolDefs) {
  const baseUrl = (
    process.env.LLM_BASE_URL
    || process.env.OPENAI_BASE_URL
    || "https://api.openai.com/v1"
  ).replace(/\/+$/, "");
  const apiKey = process.env.LLM_API_KEY || process.env.OPENAI_API_KEY || "none";
  const model = process.env.LLM_MODEL || process.env.OPENAI_MODEL;
  if (!model) {
    throw new Error("Set LLM_MODEL (or OPENAI_MODEL), e.g. qwen3:4b in Ollama or gpt-4o-mini.");
  }
  return postJson(
    `${baseUrl}/chat/completions`,
    { model, messages, tools: toolDefs, temperature: 0 },
    { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
  );
}

async function callAnthropic(messages, toolDefs) {
  const baseUrl = (process.env.ANTHROPIC_BASE_URL || "https://api.anthropic.com").replace(/\/+$/, "");
  const apiKey = process.env.ANTHROPIC_API_KEY;
  if (!apiKey) {
    throw new Error("Set ANTHROPIC_API_KEY for --provider anthropic.");
  }
  const model = process.env.LLM_MODEL || process.env.ANTHROPIC_MODEL;
  if (!model) {
    throw new Error("Set LLM_MODEL (or ANTHROPIC_MODEL), e.g. claude-sonnet-4-5.");
  }
  return postJson(
    `${baseUrl}/v1/messages`,
    { model, max_tokens: 1024, system: SYSTEM, messages, tools: toolDefs },
    {
      "Content-Type": "application/json",
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
    },
  );
}

async function callGemini(contents, toolDefs) {
  const baseUrl = (process.env.GEMINI_BASE_URL || "https://generativelanguage.googleapis.com").replace(/\/+$/, "");
  const apiKey = process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY;
  if (!apiKey) {
    throw new Error("Set GEMINI_API_KEY (or GOOGLE_API_KEY) for --provider gemini.");
  }
  const model = process.env.LLM_MODEL || process.env.GEMINI_MODEL;
  if (!model) {
    throw new Error("Set LLM_MODEL (or GEMINI_MODEL), e.g. gemini-2.5-flash.");
  }
  return postJson(
    `${baseUrl}/v1beta/models/${model}:generateContent`,
    {
      systemInstruction: { parts: [{ text: SYSTEM }] },
      contents,
      tools: toolDefs,
      generationConfig: { temperature: 0 },
    },
    {
      "Content-Type": "application/json",
      "x-goog-api-key": apiKey,
    },
  );
}

function formatArgs(args) {
  return typeof args === "string" ? args.trim() : JSON.stringify(args ?? {});
}

async function runToolObj(tools, name, args) {
  try {
    return { result: await tools.call(name, args), isError: false };
  } catch (err) {
    if (err?.name === "WikiVectorsError") throw err;
    return { result: { error: err?.message || String(err) }, isError: true };
  }
}

async function runTool(tools, name, args) {
  try {
    return { content: await tools.callJson(name, args), isError: false };
  } catch (err) {
    if (err?.name === "WikiVectorsError") throw err;
    return { content: JSON.stringify({ error: err?.message || String(err) }), isError: true };
  }
}

async function runOpenAI(question, tools, { llm = callOpenAI, maxSteps = 6, err = process.stderr, quiet = false } = {}) {
  const messages = [
    { role: "system", content: SYSTEM },
    { role: "user", content: question },
  ];
  const toolDefs = tools.openaiChat();

  for (let step = 0; step <= maxSteps; step++) {
    const resp = await llm(messages, toolDefs);
    const msg = resp?.choices?.[0]?.message || {};
    const toolCalls = msg.tool_calls || [];
    if (toolCalls.length === 0) {
      return { text: (msg.content || "").trim(), code: 0 };
    }
    if (step >= maxSteps) {
      err.write(`Stopped after max steps (${maxSteps}) without a final answer.\n`);
      return { text: "", code: 1 };
    }
    messages.push(msg);
    for (let idx = 0; idx < toolCalls.length; idx++) {
      const tc = toolCalls[idx];
      const name = tc?.function?.name || "";
      const rawArgs = tc?.function?.arguments;
      if (!quiet) {
        err.write(`[tool] ${name}(${formatArgs(rawArgs)})\n`);
      }
      const { content } = await runTool(tools, name, rawArgs);
      messages.push({
        role: "tool",
        tool_call_id: tc.id || `call_${step}_${idx}`,
        content,
      });
    }
  }
  return { text: "", code: 1 };
}

async function runAnthropic(question, tools, { llm = callAnthropic, maxSteps = 6, err = process.stderr, quiet = false } = {}) {
  const messages = [{ role: "user", content: question }];
  const toolDefs = tools.anthropic();

  for (let step = 0; step <= maxSteps; step++) {
    const resp = await llm(messages, toolDefs);
    const blocks = resp?.content || [];
    const toolUses = blocks.filter((b) => b.type === "tool_use");
    if (toolUses.length === 0) {
      const text = blocks.filter((b) => b.type === "text").map((b) => b.text || "").join("\n").trim();
      return { text, code: 0 };
    }
    if (step >= maxSteps) {
      err.write(`Stopped after max steps (${maxSteps}) without a final answer.\n`);
      return { text: "", code: 1 };
    }
    messages.push({ role: "assistant", content: blocks });
    const results = [];
    for (const block of toolUses) {
      const name = block.name || "";
      if (!quiet) {
        err.write(`[tool] ${name}(${formatArgs(block.input)})\n`);
      }
      const { content, isError } = await runTool(tools, name, block.input);
      const item = { type: "tool_result", tool_use_id: block.id, content };
      if (isError) item.is_error = true;
      results.push(item);
    }
    messages.push({ role: "user", content: results });
  }
  return { text: "", code: 1 };
}

async function runGemini(question, tools, { llm = callGemini, maxSteps = 6, err = process.stderr, quiet = false } = {}) {
  const contents = [{ role: "user", parts: [{ text: question }] }];
  const toolDefs = tools.gemini();

  for (let step = 0; step <= maxSteps; step++) {
    const resp = await llm(contents, toolDefs);
    const content = resp?.candidates?.[0]?.content || {};
    const parts = content.parts || [];
    const fnCalls = parts.filter((p) => p && typeof p === "object" && p.functionCall).map((p) => p.functionCall);
    if (fnCalls.length === 0) {
      const text = parts
        .filter((p) => p && typeof p === "object" && p.text && !p.thought)
        .map((p) => p.text)
        .join("\n")
        .trim();
      return { text, code: 0 };
    }
    if (step >= maxSteps) {
      err.write(`Stopped after max steps (${maxSteps}) without a final answer.\n`);
      return { text: "", code: 1 };
    }
    contents.push({ role: content.role || "model", parts });
    const responseParts = [];
    for (const fc of fnCalls) {
      const name = fc.name || "";
      const rawArgs = fc.args || {};
      if (!quiet) {
        err.write(`[tool] ${name}(${formatArgs(rawArgs)})\n`);
      }
      const { result } = await runToolObj(tools, name, rawArgs);
      const fnResp = { name, response: result };
      if (fc.id) fnResp.id = fc.id;
      responseParts.push({ functionResponse: fnResp });
    }
    contents.push({ role: "user", parts: responseParts });
  }
  return { text: "", code: 1 };
}

function parseArgs(argv) {
  let provider = null;
  let only = null;
  let maxSteps = 6;
  let quiet = false;
  let help = false;
  const parts = [];

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") {
      help = true;
    } else if (a === "--provider") {
      if (i + 1 >= argv.length) return { error: USAGE };
      provider = argv[++i];
    } else if (a.startsWith("--provider=")) {
      provider = a.slice("--provider=".length);
    } else if (a === "--only") {
      if (i + 1 >= argv.length) return { error: USAGE };
      only = argv[++i].split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a.startsWith("--only=")) {
      only = a.slice("--only=".length).split(",").map((s) => s.trim()).filter(Boolean);
    } else if (a === "--max-steps") {
      if (i + 1 >= argv.length) return { error: USAGE };
      maxSteps = Number.parseInt(argv[++i], 10);
    } else if (a.startsWith("--max-steps=")) {
      maxSteps = Number.parseInt(a.slice("--max-steps=".length), 10);
    } else if (a === "-q" || a === "--quiet") {
      quiet = true;
    } else if (a === "--") {
      parts.push(...argv.slice(i + 1));
      break;
    } else if (a.startsWith("-")) {
      return { error: USAGE };
    } else {
      parts.push(a);
    }
  }

  if (provider !== null && provider !== "openai" && provider !== "anthropic" && provider !== "gemini") {
    return { error: USAGE };
  }
  if (!Number.isInteger(maxSteps) || maxSteps < 1) {
    return { error: USAGE };
  }
  return { provider, only, maxSteps, quiet, help, question: parts.join(" ").trim() };
}

export async function run(argv, { tools, llm, out = process.stdout, err = process.stderr } = {}) {
  const parsed = parseArgs(argv);
  if (parsed.error) {
    out.write(parsed.error + "\n");
    return 2;
  }
  if (parsed.help) {
    out.write(USAGE + "\n");
    return 0;
  }
  if (!parsed.question) {
    out.write(USAGE + "\n");
    return 2;
  }

  const provider = parsed.provider || detectProvider();
  let wvTools = tools;
  if (!wvTools) {
    const { WikiVectorsTools } = await import("wikivectors/tools");
    const opts = { limit: 3 };
    if (parsed.only?.length) opts.only = parsed.only;
    wvTools = new WikiVectorsTools(opts); // reads WIKIVECTORS_KEY
  }

  const result = provider === "anthropic"
    ? await runAnthropic(parsed.question, wvTools, { llm: llm || callAnthropic, maxSteps: parsed.maxSteps, err, quiet: parsed.quiet })
    : provider === "gemini"
      ? await runGemini(parsed.question, wvTools, { llm: llm || callGemini, maxSteps: parsed.maxSteps, err, quiet: parsed.quiet })
      : await runOpenAI(parsed.question, wvTools, { llm: llm || callOpenAI, maxSteps: parsed.maxSteps, err, quiet: parsed.quiet });

  if (result.text) {
    out.write(result.text + "\n");
  }
  return result.code;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  run(process.argv.slice(2)).then(
    (code) => { process.exitCode = code; },
    (err) => {
      console.error(err?.message || err);
      process.exitCode = 1;
    },
  );
}
