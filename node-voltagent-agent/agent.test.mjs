// Tests for node-voltagent-agent/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  createModel,
  main,
  parseArgs,
  resolveModelConfig,
  runAgent,
  runRetrieve,
  SYSTEM_PROMPT,
  USAGE,
} from "./agent.mjs";

test("parseArgs reads --retrieve, --rag, --limit, --only, --help, and question words", () => {
  assert.deepEqual(
    parseArgs(["node", "agent.mjs", "--retrieve", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]),
    { help: false, retrieve: true, rag: false, only: ["search_wikipedia", "answer_wikipedia_question"], limit: 4, words: ["Who", "won?"] },
  );
  assert.equal(parseArgs(["node", "agent.mjs", "--rag", "Who", "won?"]).rag, true);
  assert.equal(parseArgs(["node", "agent.mjs", "--help"]).help, true);
  assert.throws(() => parseArgs(["node", "agent.mjs", "--limit", "99", "hi"]), /1 to 10/);
});

test("resolveModelConfig picks Ollama, OpenAI, Gemini, or Anthropic and validates missing config", () => {
  assert.deepEqual(
    resolveModelConfig({ LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" }),
    { provider: "openai-compatible", model: "qwen3-coder-32k:latest", baseUrl: "http://localhost:11434/v1", apiKey: "ollama" },
  );
  assert.deepEqual(
    resolveModelConfig({ OPENAI_API_KEY: "sk-test" }),
    { provider: "voltagent-string", model: "openai/gpt-4o-mini" },
  );
  assert.deepEqual(
    resolveModelConfig({ GEMINI_API_KEY: "gem-test" }),
    { provider: "voltagent-string", model: "google/gemini-2.5-flash" },
  );
  assert.deepEqual(
    resolveModelConfig({ ANTHROPIC_API_KEY: "ant-test" }),
    { provider: "voltagent-string", model: "anthropic/claude-sonnet-4-5" },
  );
  assert.throws(() => resolveModelConfig({ LLM_BASE_URL: "http://localhost:11434/v1" }), /LLM_MODEL/);
  assert.throws(() => resolveModelConfig({}), /OPENAI_API_KEY/);
});

test("createModel passes through VoltAgent provider strings and wraps OpenAI-compatible endpoints", async () => {
  assert.equal(await createModel({ provider: "voltagent-string", model: "openai/gpt-4o-mini" }), "openai/gpt-4o-mini");

  let seen = null;
  const fakeModel = { id: "ollama-model" };
  const model = await createModel(
    { provider: "openai-compatible", model: "qwen3-coder-32k:latest", baseUrl: "http://localhost:11434/v1", apiKey: "ollama" },
    {
      createOpenAICompatible: (opts) => {
        seen = opts;
        return {
          chatModel: (name) => ({ ...fakeModel, name }),
        };
      },
    },
  );
  assert.deepEqual(seen, {
    name: "openai-compatible",
    baseURL: "http://localhost:11434/v1",
    apiKey: "ollama",
  });
  assert.equal(model.name, "qwen3-coder-32k:latest");
});

test("runRetrieve returns formatted Wikipedia text and references from WikiVectorsRetriever", async () => {
  let seenOpts = null;
  const res = await runRetrieve(
    "Who won the 2026 FIFA World Cup?",
    { limit: 2, env: { WIKIVECTORS_KEY: "wv_live_test" } },
    {
      wikivectorsRetriever: (opts) => {
        seenOpts = opts;
        return {
          retrieve: async (q, { context }) => {
            context.set("wikivectors.references", [
              { title: "2026 FIFA World Cup", permalink: "https://en.wikipedia.org/w/index.php?oldid=1" },
            ]);
            return `### 2026 FIFA World Cup\nSpain won (${q}).`;
          },
        };
      },
    },
  );
  assert.deepEqual(seenOpts, { apiKey: "wv_live_test", limit: 2 });
  assert.match(res.text, /Spain won/);
  assert.equal(res.references.length, 1);
  assert.equal(res.references[0].title, "2026 FIFA World Cup");
});

test("runAgent wires wikivectorsToolkit by default and WikiVectorsRetriever with --rag", async () => {
  const seenConfigs = [];
  class FakeAgent {
    constructor(cfg) {
      seenConfigs.push(cfg);
    }
    async generateText(q) {
      return { text: `Answered: ${q}`, steps: [{ step: 1 }] };
    }
  }

  // Toolkit mode (default)
  const r1 = await runAgent(
    "Who won?",
    { limit: 3, only: ["search_wikipedia"], env: { WIKIVECTORS_KEY: "wv_live_test", OPENAI_API_KEY: "sk-test" } },
    {
      Agent: FakeAgent,
      wikivectorsToolkit: (opts) => ({ name: "wikivectors", opts }),
    },
  );
  assert.equal(r1.text, "Answered: Who won?");
  assert.equal(seenConfigs[0].instructions, SYSTEM_PROMPT);
  assert.equal(seenConfigs[0].model, "openai/gpt-4o-mini");
  assert.deepEqual(seenConfigs[0].tools[0].opts, {
    apiKey: "wv_live_test",
    limit: 3,
    only: ["search_wikipedia"],
  });

  // Always-on RAG mode (--rag)
  const r2 = await runAgent(
    "Who won?",
    { limit: 4, rag: true, env: { WIKIVECTORS_KEY: "wv_live_test", GEMINI_API_KEY: "gem-test" } },
    {
      Agent: FakeAgent,
      wikivectorsRetriever: (opts) => ({ kind: "retriever", opts }),
    },
  );
  assert.equal(r2.text, "Answered: Who won?");
  assert.equal(seenConfigs[1].model, "google/gemini-2.5-flash");
  assert.deepEqual(seenConfigs[1].retriever.opts, { apiKey: "wv_live_test", limit: 4 });
  assert.equal(seenConfigs[1].tools, undefined);
});

test("main prints usage on --help and writes retriever or agent output", async () => {
  const makeBuf = () => {
    let s = "";
    return { write: (c) => { s += c; }, get: () => s };
  };

  const outHelp = makeBuf();
  assert.equal(await main(["node", "agent.mjs", "--help"], {}, { stdout: outHelp, stderr: makeBuf() }), 0);
  assert.equal(outHelp.get().trim(), USAGE);

  const outRet = makeBuf();
  const code = await main(
    ["node", "agent.mjs", "--retrieve", "Ada", "Lovelace"],
    { WIKIVECTORS_KEY: "wv_live_test" },
    {
      stdout: outRet,
      stderr: makeBuf(),
      wikivectorsRetriever: () => ({
        retrieve: async (_q, { context }) => {
          context.set("wikivectors.references", [{ title: "Ada Lovelace" }]);
          return "### Ada Lovelace\nEnglish mathematician.";
        },
      }),
    },
  );
  assert.equal(code, 0);
  assert.match(outRet.get(), /Ada Lovelace/);
  assert.match(outRet.get(), /1 passage retrieved/);
});

test("runRetrieve and runAgent support WIKIVECTORS_KEY > WIKIVECTORS_API_KEY with quote/Bearer trimming", async () => {
  let seenRetrieveKey = "";
  await runRetrieve(
    "Ada",
    { env: { WIKIVECTORS_KEY: "   ", WIKIVECTORS_API_KEY: '  "Bearer wv_live_alias"  ' } },
    {
      wikivectorsRetriever: (opts) => {
        seenRetrieveKey = opts.apiKey;
        return { retrieve: async (_q, { context }) => { context.set("wikivectors.references", []); return "ok"; } };
      },
    },
  );
  assert.equal(seenRetrieveKey, "wv_live_alias");

  let seenAgentKey = "";
  class FakeAgent {
    async generateText() { return { text: "ok", steps: [] }; }
  }
  await runAgent(
    "Ada",
    { env: { WIKIVECTORS_KEY: "Bearer 'wv_live_primary'", WIKIVECTORS_API_KEY: "wv_live_alias", OPENAI_API_KEY: "sk-test" } },
    {
      Agent: FakeAgent,
      wikivectorsToolkit: (opts) => { seenAgentKey = opts.apiKey; return {}; },
    },
  );
  assert.equal(seenAgentKey, "wv_live_primary");

  await assert.rejects(
    () => runRetrieve("Ada", { env: {} }),
    /WIKIVECTORS_KEY.*WIKIVECTORS_API_KEY/,
  );
  await assert.rejects(
    () => runAgent("Ada", { env: { OPENAI_API_KEY: "sk-test" } }),
    /WIKIVECTORS_KEY.*WIKIVECTORS_API_KEY/,
  );
});
