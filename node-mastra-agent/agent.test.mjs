// Tests for node-mastra-agent/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildAgent, buildModel, main, parseArgs, USAGE } from "./agent.mjs";

test("parseArgs reads --limit, --only, --help, and question words", () => {
  assert.deepEqual(
    parseArgs(["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]),
    { help: false, only: ["search_wikipedia", "answer_wikipedia_question"], limit: 4, words: ["Who", "won?"] },
  );
  assert.equal(parseArgs(["node", "agent.mjs", "--help"]).help, true);
  assert.throws(() => parseArgs(["node", "agent.mjs", "--limit", "99", "hi"]), /1 to 10/);
});

test("buildModel selects OpenAI, Anthropic, Gemini, or OpenAI-compatible local model", () => {
  assert.equal(buildModel({ OPENAI_API_KEY: "sk-test" }), "openai/gpt-4o-mini");
  assert.equal(buildModel({ OPENAI_API_KEY: "sk-test", LLM_MODEL: "gpt-4.1-mini" }), "openai/gpt-4.1-mini");
  assert.equal(buildModel({ OPENAI_API_KEY: "sk-test", LLM_MODEL: "openai/gpt-5-mini" }), "openai/gpt-5-mini");
  assert.equal(buildModel({ ANTHROPIC_API_KEY: "sk-ant" }), "anthropic/claude-sonnet-4-5");
  assert.equal(buildModel({ GEMINI_API_KEY: "AIza-test" }), "google/gemini-2.5-flash");

  assert.deepEqual(
    buildModel({ LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" }),
    { id: "openai/qwen3-coder-32k:latest", url: "http://localhost:11434/v1", apiKey: "ollama" },
  );
  assert.deepEqual(
    buildModel({ LLM_BASE_URL: "https://api.groq.com/openai/v1", LLM_API_KEY: "gsk_1", LLM_MODEL: "openai/gpt-oss-120b" }),
    { id: "openai/openai/gpt-oss-120b", url: "https://api.groq.com/openai/v1", apiKey: "gsk_1" },
  );

  assert.throws(() => buildModel({ LLM_BASE_URL: "http://localhost:11434/v1" }), /LLM_MODEL/);
  assert.throws(() => buildModel({}), /OPENAI_API_KEY/);
});

test("buildAgent configures a Mastra Agent with the supplied tools and model", async () => {
  let received = null;
  class FakeAgent {
    constructor(cfg) {
      received = cfg;
    }
  }
  const fakeTools = { search_wikipedia: { id: "search_wikipedia" } };
  await buildAgent(fakeTools, "openai/gpt-4o-mini", { mastra: { Agent: FakeAgent } });
  assert.equal(received.id, "wikipedia-researcher");
  assert.equal(received.model, "openai/gpt-4o-mini");
  assert.equal(received.tools, fakeTools);
  assert.match(received.instructions, /CC BY-SA 4\.0/);
});

test("main wires tools, model, agent, and prints result", async () => {
  const seen = {};
  const lines = [];
  const code = await main(
    ["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
    {
      out: (l) => lines.push(l),
      makeTools: async (opts) => {
        seen.tools = opts;
        return { search_wikipedia: {}, answer_wikipedia_question: {} };
      },
      makeModel: () => "openai/gpt-4o-mini",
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
  assert.deepEqual(Object.keys(seen.agent.tools), ["search_wikipedia", "answer_wikipedia_question"]);
  assert.equal(seen.agent.model, "openai/gpt-4o-mini");
  assert.deepEqual(seen.run, { agentObj: "fake-agent", question: "Who won?" });
  assert.match(lines[0], /Spain won the 2026 FIFA World Cup/);

  const usageLines = [];
  assert.equal(await main(["node", "agent.mjs"], { out: (l) => usageLines.push(l) }), 2);
  assert.equal(usageLines[0], USAGE);

  const helpLines = [];
  assert.equal(await main(["node", "agent.mjs", "--help"], { out: (l) => helpLines.push(l) }), 0);
  assert.equal(helpLines[0], USAGE);
});
