// Tests for node-tanstack-ai/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  createOpenAICompatibleAdapter,
  main,
  parseArgs,
  resolveModelConfig,
  runAgent,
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

test("parseArgs reads --limit, --only, --help, and question words", () => {
  assert.deepEqual(
    parseArgs(["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]),
    { help: false, only: ["search_wikipedia", "answer_wikipedia_question"], limit: 4, words: ["Who", "won?"] },
  );
  assert.equal(parseArgs(["node", "agent.mjs", "--help"]).help, true);
  assert.throws(() => parseArgs(["node", "agent.mjs", "--limit", "99", "hi"]), /1 to 10/);
});

test("resolveModelConfig picks Ollama, OpenAI, or Gemini and validates missing config", () => {
  assert.deepEqual(
    resolveModelConfig({ LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" }),
    { model: "qwen3-coder-32k:latest", baseUrl: "http://localhost:11434/v1", apiKey: "ollama" },
  );
  assert.deepEqual(
    resolveModelConfig({ OPENAI_API_KEY: "sk-test" }),
    { model: "gpt-4o-mini", baseUrl: "https://api.openai.com/v1", apiKey: "sk-test" },
  );
  assert.deepEqual(
    resolveModelConfig({ GEMINI_API_KEY: "gem-test" }),
    {
      model: "gemini-2.5-flash",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
      apiKey: "gem-test",
    },
  );
  assert.throws(() => resolveModelConfig({ LLM_BASE_URL: "http://localhost:11434/v1" }), /LLM_MODEL/);
  assert.throws(() => resolveModelConfig({}), /OPENAI_API_KEY/);
});

test("createOpenAICompatibleAdapter translates messages/tools and emits AG-UI tool call & text chunks", async () => {
  const requests = [];
  const adapter = createOpenAICompatibleAdapter(
    { model: "qwen3-coder-32k:latest", baseUrl: "http://localhost:11434/v1", apiKey: "ollama" },
    {
      fetch: async (url, init) => {
        requests.push({ url, body: JSON.parse(init.body), auth: init.headers.Authorization });
        return {
          ok: true,
          json: async () => ({
            choices: [{
              message: {
                content: null,
                tool_calls: [{
                  id: "call_1",
                  type: "function",
                  function: { name: "search_wikipedia", arguments: '{"query":"2026 World Cup"}' },
                }],
              },
            }],
          }),
        };
      },
    },
  );

  const chunks = [];
  for await (const c of adapter.chatStream({
    threadId: "t1",
    systemPrompts: [SYSTEM_PROMPT],
    tools: [{ name: "search_wikipedia", description: "Search", inputSchema: { type: "object", properties: {} } }],
    messages: [{ role: "user", content: "Who won?" }],
  })) {
    chunks.push(c);
  }

  assert.equal(requests[0].url, "http://localhost:11434/v1/chat/completions");
  assert.equal(requests[0].auth, "Bearer ollama");
  assert.equal(requests[0].body.tools[0].function.name, "search_wikipedia");
  assert.deepEqual(
    chunks.map((c) => c.type),
    ["RUN_STARTED", "TOOL_CALL_START", "TOOL_CALL_ARGS", "TOOL_CALL_END", "RUN_FINISHED"],
  );
  assert.equal(chunks.at(-1).finishReason, "tool_calls");
});

test("runAgent passes adapter, threadId, systemPrompts, tools, and messages to chat()", async () => {
  let seen = null;
  const reply = await runAgent(
    "Who won?",
    { adapter: { kind: "text" }, tools: [{ name: "search_wikipedia" }] },
    {
      chat: async (opts) => {
        seen = opts;
        return { text: "Spain won." };
      },
    },
  );
  assert.equal(reply, "Spain won.");
  assert.equal(seen.threadId, "wikivectors-example");
  assert.deepEqual(seen.systemPrompts, [SYSTEM_PROMPT]);
  assert.equal(seen.stream, false);
});

test("main handles --help, missing question, and full run", async () => {
  const outHelp = capture();
  assert.equal(await main(["node", "agent.mjs", "--help"], { out: outHelp.stream }), 0);
  assert.equal(outHelp.text().trim(), USAGE);

  const outEmpty = capture();
  assert.equal(await main(["node", "agent.mjs"], { out: outEmpty.stream }), 2);

  const outRun = capture();
  let toolOpts = null;
  const code = await main(
    ["node", "agent.mjs", "--limit", "2", "--only", "search_wikipedia", "Who won?"],
    {
      out: outRun.stream,
      makeTools: (o) => { toolOpts = o; return [{ name: "search_wikipedia" }]; },
      adapter: { kind: "text" },
      runner: async (q) => `answer:${q}`,
    },
  );
  assert.equal(code, 0);
  assert.deepEqual(toolOpts, { limit: 2, only: ["search_wikipedia"] });
  assert.equal(outRun.text().trim(), "answer:Who won?");
});
