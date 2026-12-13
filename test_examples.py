"""Tests for the examples, with fake clients (no key, no network).

    python -m unittest discover -s examples -p "test_*.py"
"""
import http.server
import io
import json
import os
import sys
import threading
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
for d in ("cited-answer", "fact-check", "ground-any-llm", "watch-pages"):
    sys.path.insert(0, os.path.join(HERE, d))

try:
    import wikivectors  # noqa: F401
except ImportError:  # the examples import it; the tests never call it
    sys.modules["wikivectors"] = mock.MagicMock()

import answer  # noqa: E402
import chat  # noqa: E402
import check  # noqa: E402
import watch  # noqa: E402

SRC = {"ref": 1, "title": "2026 FIFA World Cup", "section": "Final", "url": "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup",
       "permalink": "https://en.wikipedia.org/w/index.php?oldid=1390648811"}


class FakeWV:
    def __init__(self, answer=None, results=None, change_pages=None, check_batches=None):
        self._answer, self._results, self._pages, self.calls = answer, results or [], change_pages or [], []
        self._check_batches, self.check_calls = list(check_batches or []), []

    def answer(self, q):
        return self._answer

    def checks(self, items, type=None):
        self.check_calls.append((list(items), type))
        return self._check_batches.pop(0) if self._check_batches else {"checks": [], "answered": 0, "searches_charged": 0}

    def search(self, q, limit=None):
        return self._results

    def changes(self, **kw):
        self.calls.append(kw)
        return self._pages.pop(0) if self._pages else {"changes": [], "next_after": kw.get("after")}


def change(i, text_changed=True):
    return {"change_id": i, "title": "Taylor Swift", "kind": "edited", "changed_at": f"2026-12-09T0{i % 10}:00:00Z",
            "url": "https://en.wikipedia.org/wiki/Taylor_Swift", "text_changed": text_changed,
            "diff_url": f"https://en.wikipedia.org/w/index.php?diff={i}"}


class CitedAnswer(unittest.TestCase):
    def test_answer_with_sources(self):
        out = io.StringIO()
        r = {"answered": True, "answer": "Spain", "detail": "Spain won [1].", "sources": [SRC]}
        self.assertEqual(answer.main(["answer.py", "who", "won"], FakeWV(answer=r), out), 0)
        self.assertIn("Spain", out.getvalue())
        self.assertIn("[1] 2026 FIFA World Cup > Final", out.getvalue())
        self.assertIn("oldid=1390648811", out.getvalue())  # the exact revision

    def test_no_answer_says_why(self):
        out = io.StringIO()
        r = {"answered": False, "no_answer_reason": "weak fit"}
        self.assertEqual(answer.main(["answer.py", "dragon?"], FakeWV(answer=r), out), 1)
        self.assertIn("No answer: weak fit", out.getvalue())

    def test_usage(self):
        out = io.StringIO()
        self.assertEqual(answer.main(["answer.py"], FakeWV(), out), 2)
        self.assertIn("Usage", out.getvalue())


class GroundAnyLLM(unittest.TestCase):
    def test_numbered_paragraphs_go_to_the_model_and_sources_come_back(self):
        seen = {}

        def llm(messages):
            seen["messages"] = messages
            return "Spain [1]."
        wv = FakeWV(results=[dict(SRC, text="Spain beat Argentina 1-0.", revised_at="2026-12-10T09:23:12Z")])
        out = io.StringIO()
        self.assertEqual(chat.main(["chat.py", "who won?"], wv, llm, out), 0)
        system = seen["messages"][0]["content"]
        self.assertIn("[1] 2026 FIFA World Cup > Final (edited 2026-12-10):\nSpain beat Argentina 1-0.", system)
        self.assertIn("only the numbered Wikipedia paragraphs", system)
        self.assertEqual(seen["messages"][1], {"role": "user", "content": "who won?"})
        self.assertIn("Spain [1].", out.getvalue())
        self.assertIn("[1] 2026 FIFA World Cup: https://en.wikipedia.org/w/index.php?oldid=1390648811", out.getvalue())
        self.assertIn("CC BY-SA 4.0", out.getvalue())

    def test_model_name_is_required(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as e:
                chat.ask_llm([{"role": "user", "content": "hi"}])
        self.assertIn("LLM_MODEL", str(e.exception))


class WatchPages(unittest.TestCase):
    def test_pages_on_and_never_repeats(self):
        first = {"changes": [change(i) for i in range(100)], "next_after": "100"}
        second = {"changes": [change(100, text_changed=False)], "next_after": "101"}
        wv = FakeWV(change_pages=[first, second])
        out = io.StringIO()
        watch.main(["watch.py", "--since", "2026-12-08T00:00:00Z", "Taylor Swift"], wv, out, sleep=lambda s: None, rounds=2)
        self.assertEqual(out.getvalue().count("diff="), 101)
        self.assertIn("(no text change", out.getvalue())
        self.assertEqual(wv.calls[0]["since"], "2026-12-08T00:00:00Z")
        self.assertEqual(wv.calls[1], {"pages": ["Taylor Swift"], "since": None, "after": "100", "limit": 100})
        self.assertEqual(wv.calls[-1]["after"], "101")  # the next round starts after the last one seen

    def test_webhook_gets_slack_and_discord_fields(self):
        got = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(204)
                self.end_headers()

            def log_message(self, *a):
                pass
        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            wv = FakeWV(change_pages=[{"changes": [change(1)], "next_after": "1"}])
            watch.main(["watch.py", "--webhook", f"http://127.0.0.1:{srv.server_port}/hook", "Taylor Swift"],
                       wv, io.StringIO(), sleep=lambda s: None, rounds=1)
        finally:
            srv.shutdown()
        self.assertEqual(len(got), 1)
        self.assertIn("Taylor Swift edited", got[0]["content"])
        self.assertEqual(got[0]["content"], got[0]["text"])


class FactCheck(unittest.TestCase):
    def test_batch_verdicts_with_permalinks(self):
        wv = FakeWV(check_batches=[{
            "checks": [
                {"name": "claim_1", "question": "Is this claim true? Claim: Spain won the 2026 FIFA World Cup.",
                 "type": "yes_no", "answered": True, "value": True, "answer": "Yes",
                 "detail": "Spain won the 2026 FIFA World Cup [1].", "sources": [SRC]},
                {"name": "claim_2", "question": "Is this claim true? Claim: Mount Everest is in Africa.",
                 "type": "yes_no", "answered": True, "value": False, "answer": "No",
                 "detail": "Mount Everest is in the Himalayas [1].", "sources": [SRC]},
                {"name": "claim_3", "question": "Is this claim true? Claim: My cat is named Biscuit.",
                 "type": "yes_no", "answered": False, "value": None, "no_answer_reason": "weak fit", "sources": []},
            ],
            "answered": 2,
            "searches_charged": 15,
        }])
        out = io.StringIO()
        code = check.main([
            "check.py",
            "Spain won the 2026 FIFA World Cup.",
            "Mount Everest is in Africa.",
            "My cat is named Biscuit.",
        ], wv, out)
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn("TRUE", text)
        self.assertIn("FALSE", text)
        self.assertIn("NO ANSWER", text)
        self.assertIn("weak fit", text)
        self.assertIn("oldid=1390648811", text)
        self.assertIn("CC BY-SA 4.0", text)
        sent, kind = wv.check_calls[0]
        self.assertEqual(kind, "yes_no")
        self.assertEqual(len(sent), 3)
        self.assertIn("Spain won the 2026 FIFA World Cup.", sent[0]["question"])

    def test_file_chunks_over_ten_and_skips_comments(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as f:
            f.write("# sample claims\n\n" + "\n".join(f"Claim {i}." for i in range(1, 13)) + "\n")
            path = f.name
        try:
            def make_batch(n):
                return {
                    "checks": [{"name": f"claim_{i}", "answered": True, "value": True, "answer": "Yes",
                                "detail": "Supported [1].", "sources": [SRC]} for i in range(n)],
                    "answered": n, "searches_charged": 5 * n,
                }
            wv = FakeWV(check_batches=[make_batch(10), make_batch(2)])
            out = io.StringIO()
            code = check.main(["check.py", "--file", path], wv, out)
            self.assertEqual(code, 0)
            self.assertEqual([len(c[0]) for c in wv.check_calls], [10, 2])
            self.assertIn("12/12 answered", out.getvalue())
        finally:
            os.remove(path)

    def test_custom_type_sends_questions_as_is(self):
        wv = FakeWV(check_batches=[{
            "checks": [{"name": "claim_1", "type": "number", "answered": True, "value": 1815,
                        "answer": "1815", "detail": "Born in 1815 [1].", "sources": [SRC]}],
            "answered": 1, "searches_charged": 5,
        }])
        out = io.StringIO()
        code = check.main(["check.py", "--type", "number", "In what year was Ada Lovelace born?"], wv, out)
        self.assertEqual(code, 0)
        self.assertEqual(wv.check_calls[0][1], "number")
        self.assertEqual(wv.check_calls[0][0][0]["question"], "In what year was Ada Lovelace born?")
        self.assertIn("1815", out.getvalue())

    def test_usage_and_all_unanswered_exit_codes(self):
        out = io.StringIO()
        self.assertEqual(check.main(["check.py"], FakeWV(), out), 2)
        self.assertIn("Usage", out.getvalue())

        wv = FakeWV(check_batches=[{
            "checks": [{"name": "claim_1", "answered": False, "value": None,
                        "no_answer_reason": "weak fit", "sources": []}],
            "answered": 0, "searches_charged": 5,
        }])
        out2 = io.StringIO()
        self.assertEqual(check.main(["check.py", "My cat is named Biscuit."], wv, out2), 1)


if __name__ == "__main__":
    unittest.main()
