import { test } from "node:test";
import assert from "node:assert/strict";
import { detectProvider, run } from "./agent.mjs";

const SRC = {
  title: "2026 FIFA World Cup",
  section: "Final",
  url: "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup",
  permalink: "https://en.wikipedia.org/w/index.php?oldid=1390648811",
};

function makeOut() {
  const lines = [];
  return {
    write(s) { lines.push(s); },
    text() { return lines.join(""); },
  };
}

function makeFakeTools({ responses = {}, errors = {} } = {}) {
  const calls = [];
  return {
    calls,
    openaiChat() {
      return [{ type: "function", function: { name: "search_wikipedia", parameters: { type: "object" } } }];
    },
    anthropic() {
      return [{ name: "search_wikipedia", input_schema: { type: "object" } }];
    },
    async callJson(name, args) {
      calls.push([name, args]);
      if (errors[name]) throw errors[name];
      return JSON.stringify(responses[name] ?? { results: [SRC] });
    },
  };
}

test("OpenAI tool loop runs tools and prints the final answer", async () => {
  const tools = makeFakeTools();
  const turns = [
    {
      choices: [{
        message: {
          role: "assistant",
          content: null,
          tool_calls: [{
            id: "call_1",
            type: "function",
            function: { name: "search_wikipedia", arguments: '{"query":"2026 FIFA World Cup"}' },
          }],
        },
      }],
    },
    {
      choices: [{
        message: {
          role: "assistant",
          content: "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1390648811).",
        },
      }],
    },
  ];
  const seen = [];
  const fakeOpenAI = async (messages, toolDefs) => {
    seen.push({ messages: structuredClone(messages), toolDefs });
    return turns.shift();
  };

  const out = makeOut();
  const err = makeOut();
  const code = await run(["--provider", "openai", "Who won the 2026 FIFA World Cup?"], {
    tools,
    llm: fakeOpenAI,
    out,
    err,
  });

  assert.equal(code, 0);
  assert.deepEqual(tools.calls, [["search_wikipedia", '{"query":"2026 FIFA World Cup"}']]);
  assert.deepEqual(seen[0].toolDefs, tools.openaiChat());
  const toolMsgs = seen[1].messages.filter((m) => m.role === "tool");
  assert.equal(toolMsgs.length, 1);
  assert.equal(toolMsgs[0].tool_call_id, "call_1");
  assert.match(toolMsgs[0].content, /1390648811/);
  assert.match(err.text(), /\[tool\] search_wikipedia/);
  assert.match(out.text(), /Spain won the 2026 FIFA World Cup/);
});

test("Anthropic tool loop runs tools and sends tool_result blocks", async () => {
  const tools = makeFakeTools();
  const turns = [
    {
      stop_reason: "tool_use",
      content: [
        { type: "text", text: "Checking Wikipedia." },
        { type: "tool_use", id: "toolu_1", name: "search_wikipedia", input: { query: "2026 World Cup" } },
      ],
    },
    {
      stop_reason: "end_turn",
      content: [
        { type: "text", text: "Spain won (https://en.wikipedia.org/w/index.php?oldid=1390648811)." },
      ],
    },
  ];
  const seen = [];
  const fakeAnthropic = async (messages, toolDefs) => {
    seen.push({ messages: structuredClone(messages), toolDefs });
    return turns.shift();
  };

  const out = makeOut();
  const err = makeOut();
  const code = await run(["--provider", "anthropic", "--quiet", "Who won?"], {
    tools,
    llm: fakeAnthropic,
    out,
    err,
  });

  assert.equal(code, 0);
  assert.deepEqual(tools.calls, [["search_wikipedia", { query: "2026 World Cup" }]]);
  assert.deepEqual(seen[0].toolDefs, tools.anthropic());
  const toolResults = seen[1].messages.at(-1).content;
  assert.equal(toolResults[0].type, "tool_result");
  assert.equal(toolResults[0].tool_use_id, "toolu_1");
  assert.match(toolResults[0].content, /1390648811/);
  assert.equal(err.text(), "");
  assert.match(out.text(), /Spain won/);
});

test("returns tool validation errors to the model so it can recover", async () => {
  const tools = makeFakeTools({
    errors: { bad_tool: new Error('WikiVectorsTools: unknown tool "bad_tool"') },
  });
  const turns = [
    {
      stop_reason: "tool_use",
      content: [{ type: "tool_use", id: "toolu_bad", name: "bad_tool", input: {} }],
    },
    {
      stop_reason: "end_turn",
      content: [{ type: "text", text: "Recovered cleanly." }],
    },
  ];
  const seen = [];
  const fakeAnthropic = async (messages) => {
    seen.push(structuredClone(messages));
    return turns.shift();
  };

  const out = makeOut();
  const code = await run(["--provider", "anthropic", "Test?"], {
    tools,
    llm: fakeAnthropic,
    out,
    err: makeOut(),
  });

  assert.equal(code, 0);
  const res = seen[1].at(-1).content[0];
  assert.equal(res.is_error, true);
  assert.match(res.content, /unknown tool/);
  assert.match(out.text(), /Recovered cleanly\./);
});

test("stops after --max-steps when a model loops forever", async () => {
  const tools = makeFakeTools();
  const alwaysTool = async () => ({
    choices: [{
      message: {
        role: "assistant",
        content: null,
        tool_calls: [{
          id: "c1",
          type: "function",
          function: { name: "search_wikipedia", arguments: '{"query":"loop"}' },
        }],
      },
    }],
  });

  const out = makeOut();
  const err = makeOut();
  const code = await run(["--provider", "openai", "--max-steps", "2", "Loop?"], {
    tools,
    llm: alwaysTool,
    out,
    err,
  });

  assert.equal(code, 1);
  assert.equal(tools.calls.length, 2);
  assert.match(err.text(), /max steps/i);
});

test("detects provider from env and validates CLI arguments", async () => {
  assert.equal(detectProvider({ ANTHROPIC_API_KEY: "sk-ant-test" }), "anthropic");
  assert.equal(detectProvider({ LLM_BASE_URL: "http://localhost:11434/v1", ANTHROPIC_API_KEY: "x" }), "openai");
  assert.equal(detectProvider({}), "openai");

  const out1 = makeOut();
  assert.equal(await run([], { tools: makeFakeTools(), out: out1, err: makeOut() }), 2);
  assert.match(out1.text(), /Usage:/);

  const out2 = makeOut();
  assert.equal(await run(["--help"], { tools: makeFakeTools(), out: out2, err: makeOut() }), 0);
  assert.match(out2.text(), /Usage:/);

  const out3 = makeOut();
  assert.equal(await run(["--provider", "bogus", "hi"], { tools: makeFakeTools(), out: out3, err: makeOut() }), 2);
  assert.match(out3.text(), /Usage:/);
});
