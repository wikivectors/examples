// Tests for node-livekit-agent/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  createOpenAICompatibleLLM,
  main,
  parseArgs,
  resolveModelConfig,
  runAgent,
  SYSTEM_PROMPT,
  USAGE,
} from "./agent.mjs";

test("parseArgs reads --toolset, --limit, --only, --help, and question words", () => {
  assert.deepEqual(
    parseArgs(["node", "agent.mjs", "--toolset", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]),
    { help: false, toolset: true, only: ["search_wikipedia", "answer_wikipedia_question"], limit: 4, words: ["Who", "won?"] },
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

test("createOpenAICompatibleLLM translates LiveKit chatCtx and toolCtx to Chat Completions", async () => {
  const queued = [];
  class FakeLLMStream {
    constructor(parent, params) {
      this.parent = parent;
      this.chatCtx = params.chatCtx;
      this.toolCtx = params.toolCtx;
      this.queue = { put: (chunk) => queued.push(chunk) };
    }
  }
  class FakeLLM {
    constructor() {}
  }
  const fakeLk = {
    llm: {
      LLM: FakeLLM,
      LLMStream: FakeLLMStream,
      FunctionCall: { create: (p) => ({ type: "function_call", ...p }) },
      sortedToolEntries: (ctx) => Object.entries(ctx.functionTools),
      toJsonSchema: (schema) => schema,
    },
  };

  const seen = [];
  const model = createOpenAICompatibleLLM(
    fakeLk,
    { model: "qwen3-coder-32k:latest", baseUrl: "http://localhost:11434/v1", apiKey: "ollama" },
    {
      fetch: async (url, init) => {
        seen.push({ url, body: JSON.parse(init.body), auth: init.headers.Authorization });
        return {
          ok: true,
          json: async () => ({
            choices: [
              {
                message: {
                  content: null,
                  tool_calls: [
                    {
                      id: "call_1",
                      type: "function",
                      function: { name: "search_wikipedia", arguments: '{"query":"2026 FIFA World Cup"}' },
                    },
                  ],
                },
              },
            ],
          }),
        };
      },
    },
  );

  const stream = model.chat({
    chatCtx: {
      items: [
        { type: "message", role: "system", content: ["Cite Wikipedia."] },
        { type: "message", role: "user", content: ["Who won?"] },
        { type: "function_call", callId: "call_0", name: "search_wikipedia", args: '{"query":"old"}' },
        { type: "function_call_output", callId: "call_0", name: "search_wikipedia", output: '{"results":[]}' },
      ],
    },
    toolCtx: {
      functionTools: {
        search_wikipedia: {
          name: "search_wikipedia",
          description: "Search Wikipedia",
          parameters: { type: "object", properties: { query: { type: "string" } }, required: ["query"], additionalProperties: false },
        },
      },
    },
  });
  await stream.run();

  assert.equal(seen[0].url, "http://localhost:11434/v1/chat/completions");
  assert.equal(seen[0].auth, "Bearer ollama");
  assert.equal(seen[0].body.tools[0].function.name, "search_wikipedia");
  assert.equal(seen[0].body.messages[2].role, "assistant");
  assert.equal(seen[0].body.messages[3].role, "tool");
  assert.equal(queued.length, 1);
  assert.equal(queued[0].delta.toolCalls[0].name, "search_wikipedia");
  assert.equal(queued[0].delta.toolCalls[0].callId, "call_1");
});

test("runAgent wires wikivectorsTools or wikivectorsToolset into Agent and AgentSession", async () => {
  const calls = { closed: false, loggerInit: false };
  class FakeLLM {}
  class FakeLLMStream {}
  class FakeAgent {
    constructor(opts) { calls.agentOpts = opts; }
  }
  class FakeAgentSession {
    constructor(opts) { calls.sessionOpts = opts; }
    async start({ agent }) { calls.startedAgent = agent; }
    run({ userInput }) {
      calls.userInput = userInput;
      return {
        async wait() {
          return {
            events: [
              { type: "message", item: { role: "assistant", content: ["Spain won (https://en.wikipedia.org/w/index.php?oldid=1)."] } },
            ],
          };
        },
      };
    }
    async close() { calls.closed = true; }
  }
  const fakeLk = {
    initializeLogger: () => { calls.loggerInit = true; },
    llm: { LLM: FakeLLM, LLMStream: FakeLLMStream },
    voice: { Agent: FakeAgent, AgentSession: FakeAgentSession },
  };
  const fakeWvLk = {
    wikivectorsTools: (opts) => { calls.toolsOpts = opts; return [{ name: "search_wikipedia" }]; },
    wikivectorsToolset: (opts) => { calls.toolsetOpts = opts; return { id: "wikivectors", tools: [] }; },
  };

  const reply = await runAgent(
    "Who won the 2026 FIFA World Cup?",
    { limit: 3, only: ["search_wikipedia"], toolset: false },
    {
      env: { OPENAI_API_KEY: "sk-test" },
      livekitMod: fakeLk,
      wvLivekitMod: fakeWvLk,
    },
  );
  assert.match(reply, /Spain won/);
  assert.equal(calls.loggerInit, true);
  assert.equal(calls.closed, true);
  assert.equal(calls.agentOpts.instructions, SYSTEM_PROMPT);
  assert.equal(calls.sessionOpts.vad, null);
  assert.deepEqual(calls.toolsOpts, { limit: 3, only: ["search_wikipedia"] });
  assert.equal(calls.userInput, "Who won the 2026 FIFA World Cup?");

  // --toolset mode
  await runAgent(
    "Who won?",
    { limit: 2, toolset: true },
    {
      env: { OPENAI_API_KEY: "sk-test" },
      livekitMod: fakeLk,
      wvLivekitMod: fakeWvLk,
    },
  );
  assert.deepEqual(calls.toolsetOpts, { limit: 2 });
  assert.equal(calls.agentOpts.tools[0].id, "wikivectors");
});

test("main prints usage on --help and exits non-zero when question is missing", async () => {
  const out = [];
  const err = [];
  const codeHelp = await main(["node", "agent.mjs", "--help"], {
    stdout: (s) => out.push(s),
    stderr: (s) => err.push(s),
  });
  assert.equal(codeHelp, 0);
  assert.equal(out[0], USAGE);

  const codeEmpty = await main(["node", "agent.mjs"], {
    stdout: (s) => out.push(s),
    stderr: (s) => err.push(s),
  });
  assert.equal(codeEmpty, 2);
  assert.equal(err[0], USAGE);
});
