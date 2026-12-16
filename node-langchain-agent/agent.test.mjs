// Tests for node-langchain-agent/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  createModel,
  main,
  parseArgs,
  resolveApiKey,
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

test("resolveApiKey enforces Rule 3 precedence and trims quotes and Bearer", () => {
  assert.equal(resolveApiKey({ WIKIVECTORS_KEY: "wv_live_primary", WIKIVECTORS_API_KEY: "wv_live_fallback" }), "wv_live_primary");
  assert.equal(resolveApiKey({ WIKIVECTORS_API_KEY: '  "Bearer wv_live_fallback"  ' }), "wv_live_fallback");
  assert.equal(resolveApiKey({ WIKIVECTORS_KEY: "'wv_live_quoted'" }), "wv_live_quoted");
  assert.equal(resolveApiKey({}), "");
});

test("resolveModelConfig picks Ollama, OpenAI, or Gemini and validates missing config", () => {
  assert.deepEqual(
    resolveModelConfig({ LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" }),
    { model: "qwen3-coder-32k:latest", baseUrl: "http://localhost:11434/v1", apiKey: "ollama" },
  );
  assert.deepEqual(
    resolveModelConfig({ OPENAI_API_KEY: "sk-test" }),
    { model: "gpt-4o-mini", apiKey: "sk-test" },
  );
  assert.deepEqual(
    resolveModelConfig({ GEMINI_API_KEY: "gem-test" }),
    {
      model: "gemini-2.5-flash",
      baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai/",
      apiKey: "gem-test",
    },
  );
  assert.throws(() => resolveModelConfig({ LLM_BASE_URL: "http://localhost:11434/v1" }), /LLM_MODEL/);
  assert.throws(() => resolveModelConfig({}), /OPENAI_API_KEY/);
});

test("createModel forwards ChatOpenAI options including optional baseURL", async () => {
  let seen = null;
  class FakeChatOpenAI {
    constructor(opts) {
      seen = opts;
      this.opts = opts;
    }
  }
  const m = await createModel(
    { model: "qwen3-coder-32k:latest", baseUrl: "http://localhost:11434/v1", apiKey: "ollama" },
    { ChatOpenAI: FakeChatOpenAI },
  );
  assert.deepEqual(seen, {
    model: "qwen3-coder-32k:latest",
    apiKey: "ollama",
    configuration: { baseURL: "http://localhost:11434/v1" },
  });
  assert.equal(m.opts.model, "qwen3-coder-32k:latest");
});

test("runRetrieve calls WikiVectorsRetriever with k and formats docs", async () => {
  let seenOpts = null;
  class FakeRetriever {
    constructor(opts) {
      seenOpts = opts;
    }
    async invoke(q) {
      return [
        {
          pageContent: `Spain won (${q}).`,
          metadata: {
            title: "2026 FIFA World Cup",
            section: "Final",
            permalink: "https://en.wikipedia.org/w/index.php?oldid=1390648811",
          },
        },
      ];
    }
  }
  const docs = await runRetrieve(
    "Who won?",
    { limit: 2, env: { WIKIVECTORS_API_KEY: "Bearer wv_live_test" } },
    { WikiVectorsRetriever: FakeRetriever },
  );
  assert.deepEqual(seenOpts, { apiKey: "wv_live_test", k: 2 });
  assert.equal(docs.length, 1);
  assert.equal(docs[0].metadata.title, "2026 FIFA World Cup");
});

test("runAgent binds wikivectorsTools, runs tool calls, and returns cited reply", async () => {
  let seenToolOpts = null;
  let boundTools = null;
  const toolCalls = [];
  const fakeTool = {
    name: "search_wikipedia",
    async invoke(args) {
      toolCalls.push(args);
      return { results: [{ title: "2026 FIFA World Cup", permalink: "https://en.wikipedia.org/w/index.php?oldid=1390648811" }] };
    },
  };
  const turns = [];
  const fakeModel = {
    bindTools(tools) {
      boundTools = tools;
      return {
        async invoke(messages) {
          turns.push([...messages]);
          if (turns.length === 1) {
            return {
              content: "",
              tool_calls: [{ id: "call_1", name: "search_wikipedia", args: { query: "Who won?" } }],
            };
          }
          return {
            content: "Spain won (https://en.wikipedia.org/w/index.php?oldid=1390648811, CC BY-SA 4.0).",
            tool_calls: [],
          };
        },
      };
    },
  };

  const res = await runAgent(
    "Who won?",
    { limit: 4, only: ["search_wikipedia"], env: { WIKIVECTORS_KEY: "wv_live_test", OPENAI_API_KEY: "sk-test" } },
    {
      wikivectorsTools: (opts) => {
        seenToolOpts = opts;
        return [fakeTool];
      },
      model: fakeModel,
      SystemMessage: class { constructor(c) { this.role = "system"; this.content = c; } },
      HumanMessage: class { constructor(c) { this.role = "human"; this.content = c; } },
      ToolMessage: class { constructor(o) { this.role = "tool"; Object.assign(this, o); } },
    },
  );

  assert.deepEqual(seenToolOpts, { apiKey: "wv_live_test", limit: 4, only: ["search_wikipedia"] });
  assert.deepEqual(boundTools, [fakeTool]);
  assert.deepEqual(toolCalls, [{ query: "Who won?" }]);
  assert.equal(turns.length, 2);
  assert.equal(res.steps, 2);
  assert.match(res.text, /Spain won/);
  assert.match(SYSTEM_PROMPT, /CC BY-SA 4\.0/);
});

test("main handles --help, --retrieve, agent success, missing question, and errors", async () => {
  const mkIO = () => {
    let out = "";
    let err = "";
    return {
      stdout: { write: (s) => { out += s; } },
      stderr: { write: (s) => { err += s; } },
      get out() { return out; },
      get err() { return err; },
    };
  };

  const ioHelp = mkIO();
  assert.equal(await main(["node", "agent.mjs", "--help"], {}, ioHelp), 0);
  assert.equal(ioHelp.out.trim(), USAGE);

  const ioEmpty = mkIO();
  assert.equal(await main(["node", "agent.mjs"], {}, ioEmpty), 2);
  assert.match(ioEmpty.out, /Usage:/);

  const ioBad = mkIO();
  assert.equal(await main(["node", "agent.mjs", "--limit", "0", "hi"], {}, ioBad), 2);
  assert.match(ioBad.err, /1 to 10/);

  const ioNoKey = mkIO();
  assert.equal(await main(["node", "agent.mjs", "--retrieve", "hi"], {}, ioNoKey), 1);
  assert.match(ioNoKey.err, /WIKIVECTORS_KEY/);

  const ioRet = mkIO();
  class FakeRetriever {
    async invoke() {
      return [{ pageContent: "Spain won.", metadata: { title: "2026 FIFA World Cup", section: "Final", permalink: "https://en.wikipedia.org/w/index.php?oldid=1390648811" } }];
    }
  }
  assert.equal(
    await main(["node", "agent.mjs", "--retrieve", "Who won?"], { WIKIVECTORS_KEY: "wv_live_test" }, { ...ioRet, WikiVectorsRetriever: FakeRetriever }),
    0,
  );
  assert.match(ioRet.out, /2026 FIFA World Cup/);
  assert.match(ioRet.out, /CC BY-SA 4\.0/);
});
