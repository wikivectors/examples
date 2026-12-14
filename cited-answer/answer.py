"""Ask current English Wikipedia a question and get a short answer with its sources.

    pip install wikivectors
    export WIKIVECTORS_KEY=wv_live_...   # free key: https://wikivectors.com/#get-key
    python answer.py "Who won the 2026 FIFA World Cup?"

When Wikipedia doesn't say, you get "No answer" and the reason, not a guess.
"""
import sys

from wikivectors import WikiVectors


def main(argv, client=None, out=sys.stdout):
    if len(argv) < 2:
        print('Usage: python answer.py "your question"', file=out)
        return 2
    question = " ".join(argv[1:])
    wv = client or WikiVectors()  # reads WIKIVECTORS_KEY
    r = wv.answer(question)
    if not r.get("answered"):
        print("No answer:", r.get("no_answer_reason") or "Wikipedia doesn't say.", file=out)
        return 1
    print(r["answer"], file=out)
    if r.get("detail"):
        print("\n" + r["detail"], file=out)
    print("\nSources:", file=out)
    for s in r.get("sources", []):
        where = s["title"] + (" > " + s["section"] if s.get("section") else "")
        # permalink = the exact revision the answer was read from
        print(f"  [{s['ref']}] {where}\n      {s.get('permalink') or s['url']}", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
