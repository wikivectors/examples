// Tests for node-openai-agents/researcher.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildModel, main, parseArgs, USAGE } from "./researcher.mjs";

test("parseArgs reads --limit, --only, --help, and question words", () => {
  assert.deepEqual(
    parseArgs(["node", "researcher.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]),
    { help: false, only: ["search_wikipedia", "answer_wikipedia_question"], limit: 4, words: ["Who", "won?"] },
  );
  assert.equal(parseArgs(["node", "researcher.mjs", "--help"]).help, true);
  assert.throws(() => parseArgs(["node", "researcher.mjs", "--limit", "99", "hi"]), /1 to 10/);
});

test("buildModel selects OpenAI model string or OpenAIProvider for local endpoints", async () => {
  assert.equal(await buildModel({ OPENAI_API_KEY: "sk-test" }), "gpt-4o-mini");
  assert.equal(await buildModel({ OPENAI_API_KEY: "sk-test", LLM_MODEL: "gpt-4.1-mini" }), "gpt-4.1-mini");

  let providerCfg = null;
  let requestedModel = null;
  let tracingDisabled = false;
  class FakeProvider {
    constructor(cfg) {
      providerCfg = cfg;
    }
    async getModel(name) {
      requestedModel = name;
      return { fakeModel: name };
    }
  }
  const m = await buildModel(
    { LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" },
    { agents: { OpenAIProvider: FakeProvider, setTracingDisabled: (v) => { tracingDisabled = v; } } },
  );
  assert.equal(tracingDisabled, true);
  assert.deepEqual(providerCfg, { apiKey: "ollama", baseURL: "http://localhost:11434/v1", useResponses: false });
  assert.equal(requestedModel, "qwen3-coder-32k:latest");
  assert.deepEqual(m, { fakeModel: "qwen3-coder-32k:latest" });

  await assert.rejects(() => buildModel({ LLM_BASE_URL: "http://localhost:11434/v1" }), /LLM_MODEL/);
  await assert.rejects(() => buildModel({}), /OPENAI_API_KEY/);
});

test("main wires tools, model, agent, and prints result", async () => {
  const seen = {};
  const lines = [];
  const code = await main(
    ["node", "researcher.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
    {
      out: (l) => lines.push(l),
      makeTools: async (opts) => {
        seen.tools = opts;
        return ["t1", "t2"];
      },
      makeModel: async () => "gpt-4o-mini",
      makeAgent: async (tools, model) => {
        seen.agent = { tools, model };
        return "fake-agent";
      },
      runner: async (agentObj, question) => {
        seen.run = { agentObj, question };
        return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1).";
      },
    },
  );
  assert.equal(code, 0);
  assert.deepEqual(seen.tools, { limit: 4, only: ["search_wikipedia", "answer_wikipedia_question"] });
  assert.deepEqual(seen.agent, { tools: ["t1", "t2"], model: "gpt-4o-mini" });
  assert.deepEqual(seen.run, { agentObj: "fake-agent", question: "Who won?" });
  assert.match(lines[0], /Spain won the 2026 FIFA World Cup/);

  const usageLines = [];
  assert.equal(await main(["node", "researcher.mjs"], { out: (l) => usageLines.push(l) }), 2);
  assert.equal(usageLines[0], USAGE);

  const helpLines = [];
  assert.equal(await main(["node", "researcher.mjs", "--help"], { out: (l) => helpLines.push(l) }), 0);
  assert.equal(helpLines[0], USAGE);
});
