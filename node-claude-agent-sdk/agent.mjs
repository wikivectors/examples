#!/usr/bin/env node
// Claude Agent SDK (@anthropic-ai/claude-agent-sdk) researcher grounded in current English Wikipedia
// via wikivectors/claude-agent-sdk.
//
//   npm install
//   export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key
//
//   # Uses your Claude Code login or ANTHROPIC_API_KEY:
//   node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
//
//   # Pick a specific Claude model or subset of tools:
//   node agent.mjs --model claude-sonnet-4-5 --only search_wikipedia,answer_wikipedia_question \
//     "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
//
//   # Verify the in-process SDK MCP server directly against WikiVectors (no Claude key needed):
//   node agent.mjs --check "Who won the 2026 FIFA World Cup?"

import { pathToFileURL } from "node:url";

export const USAGE =
  'Usage: node agent.mjs [--only tool1,tool2] [--limit 3] '
  + '[--model claude-sonnet-4-5] [--server-name wikivectors] [--check] "your question"';

export const SYSTEM_PROMPT =
  "Always verify facts with your Wikipedia tools before answering. "
  + "Do not rely on memory (your training data may be out of date). "
  + "Include the exact Wikipedia permalink (or url) returned by the tools, "
  + "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found.";

export function parseArgs(argv) {
  let only = null;
  let limit = 3;
  let model = null;
  let serverName = "wikivectors";
  let checkOnly = false;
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
    } else if (a === "--model" && i + 1 < argv.length) {
      model = argv[++i].trim() || null;
    } else if (a === "--server-name" && i + 1 < argv.length) {
      serverName = argv[++i].trim() || "wikivectors";
    } else if (a === "--check") {
      checkOnly = true;
    } else if (a === "-h" || a === "--help") {
      return { help: true, only: null, limit: 3, model: null, serverName: "wikivectors", checkOnly: false, words: [] };
    } else {
      words.push(a);
    }
  }
  return { help: false, only, limit, model, serverName, checkOnly, words };
}

export function buildOptions(
  server,
  allowedTools,
  { serverName = "wikivectors", model = null, env = process.env } = {},
) {
  const chosenModel = model || (env.CLAUDE_MODEL || env.ANTHROPIC_MODEL || "").trim() || null;
  const options = {
    systemPrompt: SYSTEM_PROMPT,
    tools: [],
    mcpServers: { [serverName]: server },
    allowedTools: [...allowedTools],
    strictMcpConfig: true,
  };
  if (chosenModel) {
    options.model = chosenModel;
  }
  return options;
}

export function extractReply(messages) {
  const parts = [];
  let resultText = null;

  for (const msg of messages || []) {
    const content = msg?.message?.content ?? msg?.content;
    if (Array.isArray(content)) {
      for (const block of content) {
        if (typeof block?.text === "string" && block.text.trim()) {
          parts.push(block.text.trim());
        }
      }
    }
    if (typeof msg?.result === "string" && msg.result.trim()) {
      resultText = msg.result.trim();
    }
  }

  if (parts.length > 0) return parts.join("\n\n");
  return resultText || "";
}

export async function runQuestion(options, question, deps = {}) {
  let queryFn = deps.query;
  if (!queryFn) {
    const mod = await import("@anthropic-ai/claude-agent-sdk");
    queryFn = mod.query;
  }
  const messages = [];
  for await (const message of queryFn({ prompt: question, options })) {
    messages.push(message);
  }
  return extractReply(messages);
}

export async function runMcpCheck(server, question, deps = {}) {
  let ClientCls = deps.Client;
  let InMemoryTransportCls = deps.InMemoryTransport;
  if (!ClientCls || !InMemoryTransportCls) {
    const clientMod = await import("@modelcontextprotocol/sdk/client/index.js");
    const memMod = await import("@modelcontextprotocol/sdk/inMemory.js");
    ClientCls = ClientCls || clientMod.Client;
    InMemoryTransportCls = InMemoryTransportCls || memMod.InMemoryTransport;
  }

  const [clientTransport, serverTransport] = InMemoryTransportCls.createLinkedPair();
  await server.instance.connect(serverTransport);
  const client = new ClientCls({ name: "wikivectors-example-check", version: "1.0.0" });
  await client.connect(clientTransport);

  let names = [];
  let res;
  try {
    const listed = await client.listTools();
    names = listed.tools.map((t) => t.name);
    const toolName = names.includes("search_wikipedia") ? "search_wikipedia" : names[0];
    const toolArgs = toolName === "search_wikipedia" ? { query: question } : {};
    res = await client.callTool({ name: toolName, arguments: toolArgs });
  } finally {
    await client.close();
    await server.instance.close();
  }

  const payload = JSON.parse(res.content[0].text);
  const lines = [`MCP tools (${names.length}): ${names.join(", ")}`];
  const results = Array.isArray(payload.results) ? payload.results : [];
  for (const item of results.slice(0, 3)) {
    lines.push(`- ${item.title}: ${item.permalink || item.url}`);
  }
  if (results.length === 0) {
    lines.push(JSON.stringify(payload, null, 2));
  }
  return lines.join("\n");
}

export async function main(argv = process.argv, deps = {}) {
  const out = deps.out || process.stdout;
  const err = deps.err || process.stderr;
  let parsed;
  try {
    parsed = parseArgs(argv);
  } catch (e) {
    err.write(`${e.message}\n`);
    return 2;
  }

  if (parsed.help) {
    out.write(`${USAGE}\n`);
    return 0;
  }
  if (parsed.words.length === 0) {
    out.write(`${USAGE}\n`);
    return 2;
  }

  const question = parsed.words.join(" ");
  let makeServer = deps.makeServer;
  let makeAllowed = deps.makeAllowed;
  if (!makeServer || (!parsed.checkOnly && !makeAllowed)) {
    const mod = await import("wikivectors/claude-agent-sdk");
    makeServer = makeServer || mod.wikivectorsMcpServer;
    makeAllowed = makeAllowed || mod.wikivectorsAllowedTools;
  }

  const server = makeServer({
    limit: parsed.limit,
    only: parsed.only ?? undefined,
    name: parsed.serverName,
  });

  if (parsed.checkOnly) {
    const checkRunner = deps.checkRunner || runMcpCheck;
    const text = await checkRunner(server, question);
    out.write(`${String(text).trim()}\n`);
    return 0;
  }

  const allowed = makeAllowed({
    serverName: parsed.serverName,
    only: parsed.only ?? undefined,
  });
  const optionsBuilder = deps.makeOptions || buildOptions;
  const options = optionsBuilder(server, allowed, {
    serverName: parsed.serverName,
    model: parsed.model,
    env: deps.env || process.env,
  });
  const runner = deps.runner || runQuestion;
  const text = await runner(options, question);
  out.write(`${String(text).trim()}\n`);
  return 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().then((code) => {
    process.exitCode = code;
  });
}
