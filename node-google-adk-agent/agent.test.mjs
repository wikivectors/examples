// Tests for node-google-adk-agent/agent.mjs with fake clients (no key, no network).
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

test("buildModel picks Gemini natively or OpenAI-compatible BaseLlm for Ollama/OpenAI", async () => {
  class FakeBaseLlm {
    constructor({ model }) {
      this.model = model;
    }
  }
  const fakeAdkMod = {
    BaseLlm: FakeBaseLlm,
    genaiSchemaToJsonSchema: (s) => s,
  };

  assert.equal(await buildModel({ GEMINI_API_KEY: "gem-test" }, { adkMod: fakeAdkMod }), "gemini-2.5-flash");
  assert.equal(
    await buildModel({ GOOGLE_API_KEY: "gem-test", LLM_MODEL: "gemini-2.5-pro" }, { adkMod: fakeAdkMod }),
    "gemini-2.5-pro",
  );

  const seenReq = [];
  const ollama = await buildModel(
    { LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" },
    {
      adkMod: fakeAdkMod,
      fetch: async (url, init) => {
        seenReq.push({ url, body: JSON.parse(init.body), auth: init.headers.Authorization });
        return {
          ok: true,
          json: async () => ({
            choices: [{ message: { content: "Spain won.", tool_calls: [] } }],
          }),
        };
      },
    },
  );
  assert.equal(ollama.model, "qwen3-coder-32k:latest");
  const gen = ollama.generateContentAsync({
    contents: [{ role: "user", parts: [{ text: "Who won?" }] }],
    config: { systemInstruction: "Cite Wikipedia." },
  });
  const first = (await gen.next()).value;
  assert.equal(first.content.parts[0].text, "Spain won.");
  assert.equal(seenReq[0].url, "http://localhost:11434/v1/chat/completions");
  assert.equal(seenReq[0].auth, "Bearer ollama");

  const oai = await buildModel({ OPENAI_API_KEY: "sk-test" }, { adkMod: fakeAdkMod });
  assert.equal(oai.model, "gpt-4o-mini");

  await assert.rejects(() => buildModel({ LLM_BASE_URL: "http://localhost:11434/v1" }, { adkMod: fakeAdkMod }), /LLM_MODEL/);
  await assert.rejects(() => buildModel({}, { adkMod: fakeAdkMod }), /GEMINI_API_KEY/);
});

test("buildAgent and runAgent wire LlmAgent and InMemoryRunner cleanly", async () => {
  let received = null;
  const fakeToolset = { kind: "toolset" };
  class FakeLlmAgent {
    constructor(cfg) {
      received = cfg;
    }
  }
  class FakeRunner {
    constructor({ agent, appName }) {
      this.agent = agent;
      this.appName = appName;
    }
    async *runEphemeral({ newMessage }) {
      yield { final: false, content: { parts: [{ text: "thinking" }] } };
      yield { final: true, content: { parts: [{ text: `Answered: ${newMessage.parts[0].text}` }] } };
    }
  }
  const fakeAdkMod = {
    LlmAgent: FakeLlmAgent,
    InMemoryRunner: FakeRunner,
    isFinalResponse: (e) => Boolean(e.final),
    stringifyContent: (e) => e.content.parts.map((p) => p.text).join(""),
  };

  const agent = await buildAgent(fakeToolset, "gemini-2.5-flash", { adkMod: fakeAdkMod });
  assert.equal(received.name, "wikipedia_researcher");
  assert.equal(received.model, "gemini-2.5-flash");
  assert.deepEqual(received.tools, [fakeToolset]);
  assert.match(received.instruction, /CC BY-SA 4\.0/);

  const text = await runAgent(agent, "Who won?", { adkMod: fakeAdkMod });
  assert.equal(text, "Answered: Who won?");
});

test("main runs agent mode and usage/help exits", async () => {
  const seen = {};
  const lines = [];
  const code = await main(
    ["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
    {
      out: (l) => lines.push(l),
      makeToolset: async (opts) => {
        seen.toolset = opts;
        return { kind: "fake-toolset" };
      },
      makeModel: async () => "gemini-2.5-flash",
      makeAgent: async (toolset, model) => {
        seen.agent = { toolset, model };
        return "fake-agent";
      },
      runner: async (agent, question) => {
        seen.run = { agent, question };
        return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1).";
      },
    },
  );
  assert.equal(code, 0);
  assert.deepEqual(seen.toolset, { limit: 4, only: ["search_wikipedia", "answer_wikipedia_question"] });
  assert.equal(seen.agent.model, "gemini-2.5-flash");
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
