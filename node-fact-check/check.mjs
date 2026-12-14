#!/usr/bin/env node
/**
 * Check a list of claims against current English Wikipedia in one batch call.
 *
 *   npm install
 *   export WIKIVECTORS_KEY=wv_live_...   # free key: https://wikivectors.com/#get-key
 *   node check.mjs "Spain won the 2026 FIFA World Cup." "Mount Everest is in Africa."
 *   node check.mjs --file claims.txt
 *   node check.mjs --type number "In what year was Ada Lovelace born?"
 *
 * Sends up to 10 claims per call with wv.checks() (running in parallel on the server)
 * and prints each verdict with its exact Wikipedia revision permalink.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const BATCH_SIZE = 10;
const TYPES = new Set(["yes_no", "number", "text"]);
const USAGE = 'Usage: node check.mjs [--file claims.txt] [--type yes_no|number|text] "claim 1" "claim 2"';

function parseArgs(argv) {
  let file = null;
  let type = "yes_no";
  let help = false;
  const claims = [];

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") {
      help = true;
    } else if (a === "-f" || a === "--file") {
      if (i + 1 >= argv.length) return { error: USAGE };
      file = argv[++i];
    } else if (a.startsWith("--file=")) {
      file = a.slice("--file=".length);
    } else if (a === "-t" || a === "--type") {
      if (i + 1 >= argv.length) return { error: USAGE };
      type = argv[++i];
    } else if (a.startsWith("--type=")) {
      type = a.slice("--type=".length);
    } else if (a === "--") {
      claims.push(...argv.slice(i + 1));
      break;
    } else if (a.startsWith("-")) {
      return { error: USAGE };
    } else {
      claims.push(a);
    }
  }
  if (!TYPES.has(type)) return { error: USAGE };
  return { file, type, help, claims };
}

function asQuestion(claim, type) {
  if (type === "yes_no" && !claim.trimEnd().endsWith("?")) {
    return `Is this claim true? Claim: ${claim}`;
  }
  return claim;
}

function verdict(item, type) {
  if (!item.answered) {
    const why = item.no_answer_reason || "Wikipedia doesn't say.";
    return `NO ANSWER (${why})`;
  }
  if (type === "yes_no" && typeof item.value === "boolean") {
    return item.value ? "TRUE" : "FALSE";
  }
  return item.value !== null && item.value !== undefined ? String(item.value) : String(item.answer || "");
}

export async function run(argv, { client, out = process.stdout } = {}) {
  const parsed = parseArgs(argv);
  if (parsed.error) {
    out.write(parsed.error + "\n");
    return 2;
  }
  if (parsed.help) {
    out.write(USAGE + "\n");
    return 0;
  }

  const claims = [...parsed.claims];
  if (parsed.file) {
    for (const raw of fs.readFileSync(parsed.file, "utf8").split(/\r?\n/)) {
      const line = raw.trim();
      if (line && !line.startsWith("#")) claims.push(line);
    }
  }
  if (claims.length === 0) {
    out.write(USAGE + "\n");
    return 2;
  }

  let wv = client;
  if (!wv) {
    const { WikiVectors } = await import("wikivectors");
    wv = new WikiVectors(); // reads WIKIVECTORS_KEY
  }

  let totalAnswered = 0;
  let totalCharged = 0;

  for (let start = 0; start < claims.length; start += BATCH_SIZE) {
    const batch = claims.slice(start, start + BATCH_SIZE);
    const payload = batch.map((c, i) => ({
      name: `claim_${start + i + 1}`,
      question: asQuestion(c, parsed.type),
    }));
    const reply = await wv.checks(payload, { type: parsed.type });
    totalAnswered += Number(reply.answered || 0);
    totalCharged += Number(reply.searches_charged || 0);

    const results = reply.checks || [];
    for (let i = 0; i < batch.length; i++) {
      const claim = batch[i];
      const item = results[i] || {};
      out.write(`[${verdict(item, parsed.type)}] ${claim}\n`);
      if (item.detail) {
        out.write(`  ${item.detail}\n`);
      }
      for (const s of item.sources || []) {
        const where = s.title + (s.section ? ` > ${s.section}` : "");
        out.write(`  [${s.ref}] ${where}: ${s.permalink || s.url}\n`);
      }
      out.write("\n");
    }
  }

  out.write(`${totalAnswered}/${claims.length} answered · ${totalCharged} searches · Sources: Wikipedia (CC BY-SA 4.0)\n`);
  return totalAnswered > 0 ? 0 : 1;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  run(process.argv.slice(2)).then(
    (code) => { process.exitCode = code; },
    (err) => {
      console.error(err?.message || err);
      process.exitCode = 1;
    },
  );
}
