// Tests for node-strands-agent/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildAgent, buildModel, main, parseArgs, runAgent, USAGE } from "./agent.mjs";

test("parseArgs reads --limit, --only, --help, and question words", () => {
  assert.deepEqual(
    parseArgs(["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]),
    { help: false, only: ["search_wikipedia", "answer_wikipedia_question"], limit: 4, words: ["Who", "won?"] },
  );
  assert.equal(parseArgs(["node", "agent.mjs", "--help"]).help, true);
  assert.throws(() => parseArgs(["node", "agent.mjs", "--limit", "99", "hi"]), /1 to 10/);
});

test("buildModel configures OpenAI, local Ollama/custom, Anthropic, and Bedrock", async () => {
  const seen = [];
  class FakeOpenAIModel {
    constructor(cfg) {
      seen.push({ kind: "openai", cfg });
      this.cfg = cfg;
    }
  }
  class FakeAnthropicModel {
    constructor(cfg) {
      seen.push({ kind: "anthropic", cfg });
      this.cfg = cfg;
    }
  }
  class FakeBedrockModel {
    constructor(cfg) {
      seen.push({ kind: "bedrock", cfg });
      this.cfg = cfg;
    }
  }
  const deps = {
    openaiMod: { OpenAIModel: FakeOpenAIModel },
    anthropicMod: { AnthropicModel: FakeAnthropicModel },
    strandsMod: { BedrockModel: FakeBedrockModel },
  };

  await buildModel({ OPENAI_API_KEY: "sk-test" }, deps);
  assert.deepEqual(seen.at(-1), {
    kind: "openai",
    cfg: { api: "chat", modelId: "gpt-4o-mini", apiKey: "sk-test" },
  });

  await buildModel(
    { LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" },
    deps,
  );
  assert.deepEqual(seen.at(-1), {
    kind: "openai",
    cfg: {
      api: "chat",
      modelId: "qwen3-coder-32k:latest",
      apiKey: "ollama",
      clientConfig: { baseURL: "http://localhost:11434/v1" },
    },
  });

  await buildModel({ ANTHROPIC_API_KEY: "sk-ant-test" }, deps);
  assert.deepEqual(seen.at(-1), {
    kind: "anthropic",
    cfg: { modelId: "claude-sonnet-4-6", apiKey: "sk-ant-test" },
  });

  await buildModel({ BEDROCK_MODEL_ID: "global.anthropic.claude-sonnet-4-6", AWS_REGION: "us-east-1" }, deps);
  assert.deepEqual(seen.at(-1), {
    kind: "bedrock",
    cfg: { modelId: "global.anthropic.claude-sonnet-4-6", region: "us-east-1" },
  });

  await assert.rejects(() => buildModel({ LLM_BASE_URL: "http://localhost:11434/v1" }, deps), /LLM_MODEL/);
  await assert.rejects(() => buildModel({}, deps), /OPENAI_API_KEY/);
});

test("buildAgent and runAgent wire Strands Agent cleanly", async () => {
  let received = null;
  const fakeTools = [{ name: "search_wikipedia" }];
  const fakeModel = { modelId: "gpt-4o-mini" };
  class FakeAgent {
    constructor(cfg) {
      received = cfg;
    }
    async invoke(q) {
      return { toString: () => `Answered: ${q}` };
    }
  }
  const agent = await buildAgent(fakeTools, fakeModel, { strandsMod: { Agent: FakeAgent } });
  assert.equal(received.model, fakeModel);
  assert.equal(received.tools, fakeTools);
  assert.equal(received.printer, false);
  assert.match(received.systemPrompt, /CC BY-SA 4\.0/);

  const text = await runAgent(agent, "Who won?");
  assert.equal(text, "Answered: Who won?");
});

test("main runs agent mode and usage/help exits", async () => {
  const seen = {};
  const lines = [];
  const code = await main(
    ["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
    {
      out: (l) => lines.push(l),
      makeTools: async (opts) => {
        seen.tools = opts;
        return [{ name: "search_wikipedia" }, { name: "answer_wikipedia_question" }];
      },
      makeModel: async () => "fake-model",
      makeAgent: async (tools, model) => {
        seen.agent = { tools, model };
        return "fake-agent";
      },
      runner: async (agent, question) => {
        seen.run = { agent, question };
        return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1).";
      },
    },
  );
  assert.equal(code, 0);
  assert.deepEqual(seen.tools, { limit: 4, only: ["search_wikipedia", "answer_wikipedia_question"] });
  assert.equal(seen.agent.model, "fake-model");
  assert.deepEqual(seen.run, { agent: "fake-agent", question: "Who won?" });
  assert.match(lines[0], /Spain won the 2026 FIFA World Cup/);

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
