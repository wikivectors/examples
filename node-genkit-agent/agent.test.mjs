// Tests for node-genkit-agent/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  main,
  parseArgs,
  registerOpenAICompatibleModel,
  resolveModelConfig,
  runAgent,
  runRetrieve,
  SYSTEM_PROMPT,
  USAGE,
} from "./agent.mjs";

test("parseArgs reads --retrieve, --limit, --only, --help, and question words", () => {
  assert.deepEqual(
    parseArgs(["node", "agent.mjs", "--retrieve", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]),
    { help: false, retrieve: true, only: ["search_wikipedia", "answer_wikipedia_question"], limit: 4, words: ["Who", "won?"] },
  );
  assert.equal(parseArgs(["node", "agent.mjs", "--help"]).help, true);
  assert.throws(() => parseArgs(["node", "agent.mjs", "--limit", "99", "hi"]), /1 to 10/);
});

test("resolveModelConfig picks Ollama, Gemini, or OpenAI and validates missing config", () => {
  assert.deepEqual(
    resolveModelConfig({ LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" }),
    { model: "qwen3-coder-32k:latest", baseUrl: "http://localhost:11434/v1", apiKey: "ollama" },
  );
  assert.deepEqual(
    resolveModelConfig({ GEMINI_API_KEY: "gem-test" }),
    {
      model: "gemini-2.5-flash",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
      apiKey: "gem-test",
    },
  );
  assert.deepEqual(
    resolveModelConfig({ OPENAI_API_KEY: "sk-test" }),
    { model: "gpt-4o-mini", baseUrl: "https://api.openai.com/v1", apiKey: "sk-test" },
  );
  assert.throws(() => resolveModelConfig({ LLM_BASE_URL: "http://localhost:11434/v1" }), /LLM_MODEL/);
  assert.throws(() => resolveModelConfig({}), /GEMINI_API_KEY/);
});

test("registerOpenAICompatibleModel translates Genkit messages and tool calls to Chat Completions", async () => {
  let registered = null;
  const fakeAi = {
    defineModel(config, fn) {
      registered = { config, fn };
      return "openai-compat/qwen3-coder-32k:latest";
    },
  };
  const seen = [];
  const modelRef = registerOpenAICompatibleModel(
    fakeAi,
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
  assert.equal(modelRef, "openai-compat/qwen3-coder-32k:latest");
  assert.equal(registered.config.supports.tools, true);

  const out = await registered.fn({
    messages: [
      { role: "system", content: [{ text: "Cite Wikipedia." }] },
      { role: "user", content: [{ text: "Who won?" }] },
    ],
    tools: [
      {
        name: "search_wikipedia",
        description: "Search Wikipedia",
        inputSchema: { type: "object", properties: { query: { type: "string" } }, required: ["query"] },
      },
    ],
  });
  assert.equal(seen[0].url, "http://localhost:11434/v1/chat/completions");
  assert.equal(seen[0].auth, "Bearer ollama");
  assert.equal(seen[0].body.tools[0].function.name, "search_wikipedia");
  assert.deepEqual(out.message.content[0].toolRequest, {
    ref: "call_1",
    name: "search_wikipedia",
    input: { query: "2026 FIFA World Cup" },
  });
});

test("runRetrieve and runAgent wire Genkit plugin, retriever, and tools cleanly", async () => {
  const calls = {};
  const fakeGenkitMod = {
    genkit(opts) {
      calls.plugins = opts.plugins;
      return {
        async retrieve(args) {
          calls.retrieve = args;
          return [{ text: "Spain won.", metadata: { title: "2026 FIFA World Cup", score: 0.91, permalink: "https://en.wikipedia.org/w/index.php?oldid=1" } }];
        },
        defineModel(cfg) {
          return cfg.name;
        },
        async generate(args) {
          calls.generate = args;
          return { text: "Spain won (https://en.wikipedia.org/w/index.php?oldid=1)." };
        },
      };
    },
  };
  const fakeWvGenkitMod = {
    wikivectorsPlugin(opts) {
      calls.pluginOpts = opts;
      return { name: "wikivectors" };
    },
    wikivectorsRetrieverRef: { name: "wikivectors/wikipedia" },
    wikivectorsTools(opts) {
      calls.toolOpts = opts;
      return [{ name: "search_wikipedia" }];
    },
  };

  const docs = await runRetrieve("who won", 3, { genkitMod: fakeGenkitMod, wvGenkitMod: fakeWvGenkitMod });
  assert.equal(docs.length, 1);
  assert.deepEqual(calls.pluginOpts, { k: 3 });
  assert.deepEqual(calls.retrieve, { retriever: fakeWvGenkitMod.wikivectorsRetrieverRef, query: "who won", options: { k: 3 } });

  const ans = await runAgent("Who won?", { limit: 4, only: ["search_wikipedia"] }, {
    genkitMod: fakeGenkitMod,
    wvGenkitMod: fakeWvGenkitMod,
    env: { OPENAI_API_KEY: "sk-test" },
  });
  assert.match(ans, /Spain won/);
  assert.deepEqual(calls.toolOpts, { limit: 4, only: ["search_wikipedia"] });
  assert.equal(calls.generate.system, SYSTEM_PROMPT);
  assert.equal(calls.generate.prompt, "Who won?");
});

test("main runs --retrieve mode, agent mode, and usage/help exits", async () => {
  const retLines = [];
  const retCode = await main(["node", "agent.mjs", "--retrieve", "--limit", "2", "2026", "World", "Cup"], {
    out: (l) => retLines.push(l),
    retrieve: async (q, k) => {
      assert.equal(q, "2026 World Cup");
      assert.equal(k, 2);
      return [
        {
          text: "Spain won the final.",
          metadata: { title: "2026 FIFA World Cup", section: "Final", score: 0.92, permalink: "https://en.wikipedia.org/w/index.php?oldid=1" },
        },
      ];
    },
  });
  assert.equal(retCode, 0);
  assert.match(retLines[0], /\[0\.92\] 2026 FIFA World Cup — Final/);
  assert.equal(retLines[1], "Spain won the final.");
  assert.match(retLines[2], /oldid=1/);

  const agentLines = [];
  const agentCode = await main(["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia", "Who", "won?"], {
    out: (l) => agentLines.push(l),
    runner: async (q, opts) => {
      assert.equal(q, "Who won?");
      assert.deepEqual(opts, { limit: 4, only: ["search_wikipedia"] });
      return "Spain won the 2026 FIFA World Cup.";
    },
  });
  assert.equal(agentCode, 0);
  assert.match(agentLines[0], /Spain won/);

  const helpOut = [];
  assert.equal(await main(["node", "agent.mjs", "--help"], { out: (l) => helpOut.push(l) }), 0);
  assert.equal(helpOut[0], USAGE);

  const emptyOut = [];
  assert.equal(await main(["node", "agent.mjs"], { out: (l) => emptyOut.push(l) }), 2);
  assert.equal(emptyOut[0], USAGE);

  const errOut = [];
  assert.equal(await main(["node", "agent.mjs", "--limit", "0", "hi"], { err: (l) => errOut.push(l) }), 2);
  assert.match(errOut[0], /1 to 10/);
});
