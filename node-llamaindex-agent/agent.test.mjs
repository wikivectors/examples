// Tests for node-llamaindex-agent/agent.mjs with fake clients (no key, no network).
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildAgent, buildLLM, main, parseArgs, runAgent, USAGE } from "./agent.mjs";

test("parseArgs reads --retrieve, --limit, --only, --help, and question words", () => {
  assert.deepEqual(
    parseArgs(["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]),
    { help: false, retrieve: false, only: ["search_wikipedia", "answer_wikipedia_question"], limit: 4, words: ["Who", "won?"] },
  );
  assert.deepEqual(
    parseArgs(["node", "agent.mjs", "--retrieve", "--limit", "2", "Ada", "Lovelace"]),
    { help: false, retrieve: true, only: null, limit: 2, words: ["Ada", "Lovelace"] },
  );
  assert.equal(parseArgs(["node", "agent.mjs", "--help"]).help, true);
  assert.throws(() => parseArgs(["node", "agent.mjs", "--limit", "99", "hi"]), /1 to 10/);
});

test("buildLLM configures OpenAI or OpenAI-compatible local/custom endpoint", async () => {
  const seen = [];
  const fakeOpenAI = (cfg) => {
    seen.push(cfg);
    return { kind: "openai", cfg };
  };

  await buildLLM({ OPENAI_API_KEY: "sk-test" }, { openaiMod: { openai: fakeOpenAI } });
  assert.deepEqual(seen.at(-1), { model: "gpt-4o-mini", apiKey: "sk-test" });

  await buildLLM({ OPENAI_API_KEY: "sk-test", LLM_MODEL: "gpt-4.1-mini" }, { openaiMod: { openai: fakeOpenAI } });
  assert.deepEqual(seen.at(-1), { model: "gpt-4.1-mini", apiKey: "sk-test" });

  await buildLLM(
    { LLM_BASE_URL: "http://localhost:11434/v1/", LLM_MODEL: "qwen3-coder-32k:latest" },
    { openaiMod: { openai: fakeOpenAI } },
  );
  assert.deepEqual(seen.at(-1), {
    model: "qwen3-coder-32k:latest",
    apiKey: "ollama",
    baseURL: "http://localhost:11434/v1",
  });

  await assert.rejects(
    () => buildLLM({ LLM_BASE_URL: "http://localhost:11434/v1" }, { openaiMod: { openai: fakeOpenAI } }),
    /LLM_MODEL/,
  );
  await assert.rejects(
    () => buildLLM({}, { openaiMod: { openai: fakeOpenAI } }),
    /OPENAI_API_KEY/,
  );
});

test("buildAgent and runAgent wire LlamaIndex workflow agent cleanly", async () => {
  let received = null;
  const fakeTools = [{ metadata: { name: "search_wikipedia" } }];
  const fakeLLM = { model: "gpt-4o-mini" };
  const wf = await buildAgent(fakeTools, fakeLLM, {
    workflowMod: {
      agent: (cfg) => {
        received = cfg;
        return {
          run: async (q) => ({ data: { result: `Answered: ${q}` } }),
        };
      },
    },
  });
  assert.equal(received.name, "Wikipedia Researcher");
  assert.equal(received.tools, fakeTools);
  assert.equal(received.llm, fakeLLM);
  assert.match(received.systemPrompt, /CC BY-SA 4\.0/);

  const text = await runAgent(wf, "Who won?");
  assert.equal(text, "Answered: Who won?");
});

test("main runs agent mode, --retrieve mode, and usage/help exits", async () => {
  const seen = {};
  const lines = [];
  const code = await main(
    ["node", "agent.mjs", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
    {
      out: (l) => lines.push(l),
      makeTools: async (opts) => {
        seen.tools = opts;
        return [{ metadata: { name: "search_wikipedia" } }, { metadata: { name: "answer_wikipedia_question" } }];
      },
      makeLLM: async () => "fake-llm",
      makeAgent: async (tools, llm) => {
        seen.agent = { tools, llm };
        return "fake-wf";
      },
      runner: async (wf, question) => {
        seen.run = { wf, question };
        return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1).";
      },
    },
  );
  assert.equal(code, 0);
  assert.deepEqual(seen.tools, { limit: 4, only: ["search_wikipedia", "answer_wikipedia_question"] });
  assert.equal(seen.agent.llm, "fake-llm");
  assert.deepEqual(seen.run, { wf: "fake-wf", question: "Who won?" });
  assert.match(lines[0], /Spain won the 2026 FIFA World Cup/);

  // --retrieve mode
  const rLines = [];
  const rCode = await main(["node", "agent.mjs", "--retrieve", "--limit", "2", "Ada", "Lovelace"], {
    out: (l) => rLines.push(l),
    makeRetriever: async (opts) => {
      assert.deepEqual(opts, { k: 2 });
      return {
        retrieve: async (q) => {
          assert.equal(q, "Ada Lovelace");
          return [
            {
              score: 0.91,
              node: {
                text: "Augusta Ada King was an English mathematician.",
                metadata: {
                  title: "Ada Lovelace",
                  section: "Lead",
                  permalink: "https://en.wikipedia.org/w/index.php?oldid=2",
                },
              },
            },
          ];
        },
      };
    },
  });
  assert.equal(rCode, 0);
  assert.match(rLines.join("\n"), /Ada Lovelace/);
  assert.match(rLines.join("\n"), /oldid=2/);

  const usageLines = [];
  assert.equal(await main(["node", "agent.mjs"], { out: (l) => usageLines.push(l) }), 2);
  assert.equal(usageLines[0], USAGE);

  const helpLines = [];
  assert.equal(await main(["node", "agent.mjs", "--help"], { out: (l) => helpLines.push(l) }), 0);
  assert.equal(helpLines[0], USAGE);
});
