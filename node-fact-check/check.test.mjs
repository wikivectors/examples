import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { run } from "./check.mjs";

function makeOut() {
  const lines = [];
  return {
    write(s) { lines.push(s); },
    text() { return lines.join(""); },
  };
}

test("checks claims in one batch and prints TRUE, FALSE, NO ANSWER and permalinks", async () => {
  const seen = [];
  const fake = {
    async checks(payload, opts) {
      seen.push({ payload, opts });
      return {
        answered: 2,
        searches_charged: 15,
        checks: [
          {
            name: "claim_1", answered: true, value: true,
            detail: "Spain beat Argentina 1-0 [1].",
            sources: [{ ref: 1, title: "2026 FIFA World Cup", section: "Final", url: "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup", permalink: "https://en.wikipedia.org/w/index.php?oldid=101" }],
          },
          {
            name: "claim_2", answered: true, value: false,
            detail: "Mount Everest is in the Himalayas in Asia [1].",
            sources: [{ ref: 1, title: "Mount Everest", url: "https://en.wikipedia.org/wiki/Mount_Everest", permalink: "https://en.wikipedia.org/w/index.php?oldid=102" }],
          },
          {
            name: "claim_3", answered: false, value: null,
            no_answer_reason: "No passage states this.",
            sources: [],
          },
        ],
      };
    },
  };
  const out = makeOut();
  const code = await run([
    "Spain won the 2026 FIFA World Cup.",
    "Mount Everest is in Africa.",
    "Did Mars have a mayor in 2025?",
  ], { client: fake, out });

  assert.equal(code, 0);
  assert.equal(seen.length, 1);
  assert.equal(seen[0].opts.type, "yes_no");
  assert.equal(seen[0].payload[0].question, "Is this claim true? Claim: Spain won the 2026 FIFA World Cup.");
  assert.equal(seen[0].payload[2].question, "Did Mars have a mayor in 2025?");
  const txt = out.text();
  assert.match(txt, /\[TRUE\] Spain won the 2026 FIFA World Cup\./);
  assert.match(txt, /\[1\] 2026 FIFA World Cup > Final: https:\/\/en\.wikipedia\.org\/w\/index\.php\?oldid=101/);
  assert.match(txt, /\[FALSE\] Mount Everest is in Africa\./);
  assert.match(txt, /\[NO ANSWER \(No passage states this\.\)\] Did Mars have a mayor in 2025\?/);
  assert.match(txt, /2\/3 answered · 15 searches · Sources: Wikipedia \(CC BY-SA 4\.0\)/);
});

test("chunks more than 10 claims into batches of 10", async () => {
  const sizes = [];
  const fake = {
    async checks(payload) {
      sizes.push(payload.length);
      return {
        answered: payload.length,
        searches_charged: payload.length * 5,
        checks: payload.map((p) => ({ name: p.name, answered: true, value: true, sources: [] })),
      };
    },
  };
  const claims = Array.from({ length: 12 }, (_, i) => `Claim ${i + 1}.`);
  const out = makeOut();
  const code = await run(claims, { client: fake, out });
  assert.equal(code, 0);
  assert.deepEqual(sizes, [10, 2]);
  assert.match(out.text(), /12\/12 answered · 60 searches/);
});

test("reads claims from --file ignoring blank lines and # comments", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "wv-fc-"));
  const file = path.join(dir, "claims.txt");
  fs.writeFileSync(file, "# header\n\nAda Lovelace was born in 1815.\n  # comment\nWater boils at 100 C.\n", "utf8");
  try {
    let got = null;
    const fake = {
      async checks(payload) {
        got = payload;
        return {
          answered: 2,
          searches_charged: 10,
          checks: payload.map((p) => ({ name: p.name, answered: true, value: true, sources: [] })),
        };
      },
    };
    const out = makeOut();
    const code = await run(["--file", file], { client: fake, out });
    assert.equal(code, 0);
    assert.equal(got.length, 2);
    assert.match(got[0].question, /Ada Lovelace/);
    assert.match(got[1].question, /Water boils/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("supports --type number without wrapping the question", async () => {
  let got = null;
  const fake = {
    async checks(payload, opts) {
      got = { payload, opts };
      return {
        answered: 1,
        searches_charged: 5,
        checks: [{ name: "claim_1", answered: true, value: 1815, answer: "1815", sources: [] }],
      };
    },
  };
  const out = makeOut();
  const code = await run(["--type", "number", "In what year was Ada Lovelace born?"], { client: fake, out });
  assert.equal(code, 0);
  assert.equal(got.opts.type, "number");
  assert.equal(got.payload[0].question, "In what year was Ada Lovelace born?");
  assert.match(out.text(), /\[1815\] In what year was Ada Lovelace born\?/);
});

test("exits 2 with no claims or bad type, 0 on --help, and 1 when nothing answered", async () => {
  const out1 = makeOut();
  assert.equal(await run([], { out: out1 }), 2);
  assert.match(out1.text(), /Usage:/);

  const out2 = makeOut();
  assert.equal(await run(["--help"], { out: out2 }), 0);
  assert.match(out2.text(), /Usage:/);

  const out3 = makeOut();
  assert.equal(await run(["--type", "bogus", "x"], { out: out3 }), 2);

  const out4 = makeOut();
  const none = {
    async checks() {
      return { answered: 0, searches_charged: 5, checks: [{ name: "claim_1", answered: false, value: null, sources: [] }] };
    },
  };
  assert.equal(await run(["Unknown claim."], { client: none, out: out4 }), 1);
});
