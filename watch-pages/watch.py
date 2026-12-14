"""Watch Wikipedia pages and print (or post to Slack/Discord) each new edit, with its diff.

    pip install wikivectors
    export WIKIVECTORS_KEY=wv_live_...   # free key: https://wikivectors.com/#get-key
    python watch.py "Taylor Swift" "Elon Musk"
    python watch.py --since 2026-12-01T00:00:00Z "Taylor Swift"          # start from a date
    python watch.py --webhook https://hooks.slack.com/... "OpenAI"       # also post each edit

It polls GET /v1/changes every 5 minutes (--every) and remembers where it got to with
next_after, so nothing is missed or shown twice. Each poll is one call, however many
pages you watch (up to 50). No server needed; for push instead of polling, see
POST /v1/watches: https://wikivectors.com/docs/changes
"""
import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone

from wikivectors import WikiVectors


def line(c):
    note = "" if c.get("text_changed", True) else " (no text change: links, layout or tags)"
    return f"{c['changed_at']}  {c['title']} {c['kind']}{note}\n    {c.get('diff_url') or c['url']}"


def post(webhook, text):
    # "content" is what Discord reads, "text" what Slack reads.
    body = json.dumps({"content": text, "text": text}).encode()
    req = urllib.request.Request(webhook, data=body, headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=30).close()


def poll(wv, pages, since=None, after=None):
    """All changes since the last poll, oldest first, and where to start next time."""
    found = []
    while True:
        r = wv.changes(pages=pages, since=None if after else since, after=after, limit=100)
        found += r["changes"]
        after = r.get("next_after") or after
        if len(r["changes"]) < 100:
            return found, after


def main(argv, wv=None, out=sys.stdout, sleep=time.sleep, rounds=None):
    p = argparse.ArgumentParser(prog="watch.py", description="Watch Wikipedia pages for edits.")
    p.add_argument("pages", nargs="+", help="page titles, e.g. \"Taylor Swift\"")
    p.add_argument("--since", help="start from this time (ISO 8601); default: now")
    p.add_argument("--every", type=int, default=300, help="seconds between polls (default 300)")
    p.add_argument("--webhook", help="Slack or Discord webhook URL to post each edit to")
    a = p.parse_args(argv[1:])
    wv = wv or WikiVectors()  # reads WIKIVECTORS_KEY
    since = a.since or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"Watching {', '.join(a.pages)} from {since}. Ctrl-C to stop.", file=out, flush=True)
    after, n = None, 0
    while rounds is None or n < rounds:
        changes, after = poll(wv, a.pages, since, after)
        for c in changes:
            print(line(c), file=out, flush=True)
            if a.webhook:
                post(a.webhook, line(c))
        n += 1
        if rounds is None or n < rounds:
            sleep(a.every)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except KeyboardInterrupt:
        pass
