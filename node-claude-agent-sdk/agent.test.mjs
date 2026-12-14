// Tests for node-claude-agent-sdk/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildOptions,
  extractReply,
  main,
  parseArgs,
  runMcpCheck,
  runQuestion,
  SYSTEM_PROMPT,
  USAGE,
} from "./agent.mjs";

function capture() {
  let text = "";
  return {
    stream: { write(chunk) { text += String(chunk); } },
    text: () => text,
  };
}

test("parseArgs reads --only, --limit, --model, --server-name, --check, --help, and question words", () => {
  assert.deepEqual(
    parseArgs([
      "node", "agent.mjs",
      "--only", "search_wikipedia,answer_wikipedia_question",
      "--limit", "4",
      "--model", "claude-sonnet-4-5",
      "--server-name", "wiki",
      "--check",
      "Who", "won?",
    ]),
    {
      help: false,
      only: ["search_wikipedia", "answer_wikipedia_question"],
      limit: 4,
      model: "claude-sonnet-4-5",
      serverName: "wiki",
      checkOnly: true,
      words: ["Who", "won?"],
    },
  );
  assert.equal(parseArgs(["node", "agent.mjs", "--help"]).help, true);
  assert.throws(() => parseArgs(["node", "agent.mjs", "--limit", "99", "hi"]), /1 to 10/);
});

test("buildOptions wires the in-process MCP server, allowedTools, strictMcpConfig, and optional model", () => {
  const fakeServer = { type: "sdk", name: "wikivectors", instance: {} };
  const allowed = ["mcp__wikivectors__search_wikipedia"];

  const opts1 = buildOptions(fakeServer, allowed, { env: {} });
  assert.equal(opts1.systemPrompt, SYSTEM_PROMPT);
  assert.deepEqual(opts1.tools, []);
  assert.strictEqual(opts1.mcpServers.wikivectors, fakeServer);
  assert.deepEqual(opts1.allowedTools, allowed);
  assert.equal(opts1.strictMcpConfig, true);
  assert.equal("model" in opts1, false);

  const opts2 = buildOptions(fakeServer, allowed, {
    serverName: "wiki",
    env: { CLAUDE_MODEL: "claude-opus-4-6" },
  });
  assert.strictEqual(opts2.mcpServers.wiki, fakeServer);
  assert.equal(opts2.model, "claude-opus-4-6");

  const opts3 = buildOptions(fakeServer, allowed, {
    model: "claude-sonnet-4-5",
    env: { CLAUDE_MODEL: "claude-opus-4-6" },
  });
  assert.equal(opts3.model, "claude-sonnet-4-5");
});

test("extractReply joins assistant text blocks or falls back to result", () => {
  assert.equal(
    extractReply([
      { type: "assistant", message: { content: [{ type: "text", text: "Spain won." }] } },
      { type: "result", result: "Spain won (summary)." },
    ]),
    "Spain won.",
  );
  assert.equal(
    extractReply([{ type: "result", result: "Spain won (summary)." }]),
    "Spain won (summary).",
  );
  assert.equal(extractReply([]), "");
});

test("runQuestion streams messages from query() and returns extracted reply", async () => {
  const seen = [];
  async function* fakeQuery({ prompt, options }) {
    seen.push({ prompt, options });
    yield { type: "assistant", message: { content: [{ type: "text", text: "Spain won [1]." }] } };
    yield { type: "result", subtype: "success", result: "Spain won [1]." };
  }
  const reply = await runQuestion({ allowedTools: [] }, "Who won?", { query: fakeQuery });
  assert.equal(reply, "Spain won [1].");
  assert.equal(seen[0].prompt, "Who won?");
});

test("runMcpCheck connects over InMemoryTransport, lists tools, calls search_wikipedia, and closes cleanly", async () => {
  const events = [];
  const fakeServer = {
    instance: {
      connect: async () => events.push("server.connect"),
      close: async () => events.push("server.close"),
    },
  };
  class FakeClient {
    async connect() { events.push("client.connect"); }
    async listTools() {
      return { tools: [{ name: "search_wikipedia" }, { name: "answer_wikipedia_question" }] };
    }
    async callTool(req) {
      events.push(`call:${req.name}:${req.arguments.query}`);
      return {
        content: [{
          type: "text",
          text: JSON.stringify({
            results: [{ title: "2026 FIFA World Cup", permalink: "https://en.wikipedia.org/w/index.php?oldid=1" }],
          }),
        }],
      };
    }
    async close() { events.push("client.close"); }
  }
  const FakeTransport = { createLinkedPair: () => ["c", "s"] };

  const out = await runMcpCheck(fakeServer, "Who won?", {
    Client: FakeClient,
    InMemoryTransport: FakeTransport,
  });
  assert.match(out, /MCP tools \(2\): search_wikipedia, answer_wikipedia_question/);
  assert.match(out, /2026 FIFA World Cup: https:\/\/en\.wikipedia\.org\/w\/index\.php\?oldid=1/);
  assert.deepEqual(events, [
    "server.connect",
    "client.connect",
    "call:search_wikipedia:Who won?",
    "client.close",
    "server.close",
  ]);
});

test("main handles --help, missing question, --check mode, and full query mode", async () => {
  // --help
  const outHelp = capture();
  assert.equal(await main(["node", "agent.mjs", "--help"], { out: outHelp.stream }), 0);
  assert.equal(outHelp.text().trim(), USAGE);

  // missing question
  const outEmpty = capture();
  assert.equal(await main(["node", "agent.mjs"], { out: outEmpty.stream }), 2);

  // --check mode
  const serverArgs = [];
  const outCheck = capture();
  const codeCheck = await main(
    ["node", "agent.mjs", "--check", "--limit", "2", "--only", "search_wikipedia", "Ada Lovelace"],
    {
      out: outCheck.stream,
      makeServer: (opts) => { serverArgs.push(opts); return { type: "sdk", name: opts.name }; },
      checkRunner: async (srv, q) => `checked:${srv.name}:${q}`,
    },
  );
  assert.equal(codeCheck, 0);
  assert.deepEqual(serverArgs[0], { limit: 2, only: ["search_wikipedia"], name: "wikivectors" });
  assert.equal(outCheck.text().trim(), "checked:wikivectors:Ada Lovelace");

  // full query mode
  const outRun = capture();
  let gotOptions = null;
  const codeRun = await main(
    ["node", "agent.mjs", "--server-name", "wiki", "--model", "claude-sonnet-4-5", "Who won?"],
    {
      out: outRun.stream,
      makeServer: (opts) => ({ type: "sdk", name: opts.name }),
      makeAllowed: (opts) => [`mcp__${opts.serverName}__search_wikipedia`],
      runner: async (opts, q) => { gotOptions = opts; return `reply:${q}`; },
      env: {},
    },
  );
  assert.equal(codeRun, 0);
  assert.equal(gotOptions.model, "claude-sonnet-4-5");
  assert.deepEqual(gotOptions.allowedTools, ["mcp__wiki__search_wikipedia"]);
  assert.equal(outRun.text().trim(), "reply:Who won?");
});
