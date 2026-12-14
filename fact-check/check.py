"""Check a list of claims against current English Wikipedia in one batch call.

    pip install wikivectors
    export WIKIVECTORS_KEY=wv_live_...   # free key: https://wikivectors.com/#get-key
    python check.py "Spain won the 2026 FIFA World Cup." "Mount Everest is in Africa."
    python check.py --file claims.txt
    python check.py --type number "In what year was Ada Lovelace born?"

Sends up to 10 claims per call with wv.checks() (running in parallel on the server)
and prints each verdict with its exact Wikipedia revision permalink.
"""
import argparse
import sys

from wikivectors import WikiVectors

BATCH_SIZE = 10


def _read_claims(args):
    claims = list(args.claims)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    claims.append(line)
    return claims


def _as_question(claim, kind):
    if kind == "yes_no" and not claim.rstrip().endswith("?"):
        return f"Is this claim true? Claim: {claim}"
    return claim


def _verdict(item, kind):
    if not item.get("answered"):
        why = item.get("no_answer_reason") or "Wikipedia doesn't say."
        return f"NO ANSWER ({why})"
    if kind == "yes_no" and isinstance(item.get("value"), bool):
        return "TRUE" if item["value"] else "FALSE"
    val = item.get("value")
    return str(val) if val is not None else str(item.get("answer") or "")


def main(argv, client=None, out=sys.stdout):
    p = argparse.ArgumentParser(
        prog="check.py",
        usage='python check.py [--file claims.txt] [--type yes_no|number|text] "claim 1" "claim 2"',
        add_help=False,
    )
    p.add_argument("-h", "--help", action="store_true")
    p.add_argument("-f", "--file", help="Text file with one claim per line (# comments ignored).")
    p.add_argument("-t", "--type", default="yes_no", choices=("yes_no", "number", "text"))
    p.add_argument("claims", nargs="*")
    try:
        args = p.parse_args(argv[1:])
    except SystemExit:
        print(f"Usage: {p.usage}", file=out)
        return 2
    if args.help:
        print(f"Usage: {p.usage}", file=out)
        return 0
    claims = _read_claims(args)
    if not claims:
        print(f"Usage: {p.usage}", file=out)
        return 2

    wv = client or WikiVectors()  # reads WIKIVECTORS_KEY
    total_answered = 0
    total_charged = 0

    for start in range(0, len(claims), BATCH_SIZE):
        batch = claims[start:start + BATCH_SIZE]
        payload = [
            {"name": f"claim_{start + i + 1}", "question": _as_question(c, args.type)}
            for i, c in enumerate(batch)
        ]
        reply = wv.checks(payload, type=args.type)
        total_answered += int(reply.get("answered") or 0)
        total_charged += int(reply.get("searches_charged") or 0)
        for claim, item in zip(batch, reply.get("checks", [])):
            print(f"[{_verdict(item, args.type)}] {claim}", file=out)
            if item.get("detail"):
                print(f"  {item['detail']}", file=out)
            for s in item.get("sources", []):
                where = s["title"] + (" > " + s["section"] if s.get("section") else "")
                print(f"  [{s['ref']}] {where}: {s.get('permalink') or s['url']}", file=out)
            print(file=out)

    print(
        f"{total_answered}/{len(claims)} answered · {total_charged} searches · Sources: Wikipedia (CC BY-SA 4.0)",
        file=out,
    )
    return 0 if total_answered > 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
