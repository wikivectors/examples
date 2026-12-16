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
for d in ("agno-agent", "autogen-agent", "camel-agent", "cited-answer", "claude-agent-sdk", "crewai-agent", "dspy-agent", "fact-check", "google-adk-agent", "ground-any-llm", "haystack-agent", "langchain-agent", "livekit-agent", "microsoft-agent-framework", "openai-agents", "pipecat-agent", "pydantic-ai-agent", "smolagents-agent", "strands-agent", "tool-calling-agent", "watch-pages"):
    sys.path.insert(0, os.path.join(HERE, d))

try:
    import wikivectors  # noqa: F401
except ImportError:  # the examples import it; the tests never call it
    sys.modules["wikivectors"] = mock.MagicMock()
    sys.modules["wikivectors.tools"] = mock.MagicMock()

import adk_agent  # noqa: E402
import af_agent  # noqa: E402
import agent  # noqa: E402
import agno_agent  # noqa: E402
import answer  # noqa: E402
import autogen_agent  # noqa: E402
import camel_agent  # noqa: E402
import chat  # noqa: E402
import check  # noqa: E402
import claude_agent  # noqa: E402
import crew  # noqa: E402
import dspy_agent  # noqa: E402
import haystack_agent  # noqa: E402
import langchain_agent  # noqa: E402
import livekit_agent  # noqa: E402
import pipecat_agent  # noqa: E402
import pydantic_agent  # noqa: E402
import researcher  # noqa: E402
import smol_agent  # noqa: E402
import strands_agent  # noqa: E402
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


class FakeTools:
    def __init__(self, responses=None, errors=None):
        self.responses = dict(responses or {})
        self.errors = dict(errors or {})
        self.calls = []

    def openai_chat(self):
        return [{"type": "function", "function": {"name": "search_wikipedia", "parameters": {"type": "object"}}}]

    def anthropic(self):
        return [{"name": "search_wikipedia", "input_schema": {"type": "object"}}]

    def gemini(self):
        return [{"functionDeclarations": [{"name": "search_wikipedia", "parametersJsonSchema": {"type": "object"}}]}]

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if name in self.errors:
            raise self.errors[name]
        return self.responses.get(name, {"results": [SRC]})

    def call_json(self, name, arguments):
        return json.dumps(self.call(name, arguments))


class ToolCallingAgent(unittest.TestCase):
    def test_openai_tool_loop_runs_tools_and_returns_answer(self):
        tools = FakeTools({"search_wikipedia": {"results": [SRC]}})
        turns = [
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "search_wikipedia", "arguments": '{"query": "2026 FIFA World Cup"}'},
                        }],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1390648811).",
                    }
                }]
            },
        ]
        seen = []

        def fake_openai(messages, tool_defs):
            seen.append((list(messages), tool_defs))
            return turns.pop(0)

        out, err = io.StringIO(), io.StringIO()
        code = agent.main(
            ["agent.py", "--provider", "openai", "Who won the 2026 FIFA World Cup?"],
            tools=tools, llm=fake_openai, out=out, err=err,
        )
        self.assertEqual(code, 0)
        self.assertEqual(tools.calls, [("search_wikipedia", '{"query": "2026 FIFA World Cup"}')])
        self.assertEqual(seen[0][1], tools.openai_chat())
        # Second turn includes the tool result linked to call_1
        tool_msgs = [m for m in seen[1][0] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "call_1")
        self.assertIn("1390648811", tool_msgs[0]["content"])
        self.assertIn("search_wikipedia", err.getvalue())
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

    def test_anthropic_tool_loop_runs_tools_and_returns_answer(self):
        tools = FakeTools({"search_wikipedia": {"results": [SRC]}})
        turns = [
            {
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Let me check Wikipedia."},
                    {"type": "tool_use", "id": "toolu_1", "name": "search_wikipedia", "input": {"query": "2026 World Cup"}},
                ],
            },
            {
                "stop_reason": "end_turn",
                "content": [
                    {"type": "text", "text": "Spain won (https://en.wikipedia.org/w/index.php?oldid=1390648811)."},
                ],
            },
        ]
        seen = []

        def fake_anthropic(messages, tool_defs):
            seen.append((list(messages), tool_defs))
            return turns.pop(0)

        out, err = io.StringIO(), io.StringIO()
        code = agent.main(
            ["agent.py", "--provider", "anthropic", "--quiet", "Who won the 2026 FIFA World Cup?"],
            tools=tools, llm=fake_anthropic, out=out, err=err,
        )
        self.assertEqual(code, 0)
        self.assertEqual(tools.calls, [("search_wikipedia", {"query": "2026 World Cup"})])
        self.assertEqual(seen[0][1], tools.anthropic())
        tool_results = seen[1][0][-1]["content"]
        self.assertEqual(tool_results[0]["type"], "tool_result")
        self.assertEqual(tool_results[0]["tool_use_id"], "toolu_1")
        self.assertIn("1390648811", tool_results[0]["content"])
        self.assertEqual(err.getvalue(), "")
        self.assertIn("Spain won", out.getvalue())

    def test_gemini_tool_loop_runs_tools_and_sends_function_response(self):
        tools = FakeTools({"search_wikipedia": {"results": [SRC]}})
        turns = [
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            {"thought": True, "text": "Need to search Wikipedia."},
                            {"functionCall": {"name": "search_wikipedia", "args": {"query": "2026 World Cup"}}},
                        ],
                    }
                }]
            },
            {
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            {"thought": True, "text": "Summarizing."},
                            {"text": "Spain won (https://en.wikipedia.org/w/index.php?oldid=1390648811)."},
                        ],
                    }
                }]
            },
        ]
        seen = []

        def fake_gemini(contents, tool_defs):
            seen.append((list(contents), tool_defs))
            return turns.pop(0)

        out, err = io.StringIO(), io.StringIO()
        code = agent.main(
            ["agent.py", "--provider", "gemini", "--quiet", "Who won the 2026 FIFA World Cup?"],
            tools=tools, llm=fake_gemini, out=out, err=err,
        )
        self.assertEqual(code, 0)
        self.assertEqual(tools.calls, [("search_wikipedia", {"query": "2026 World Cup"})])
        self.assertEqual(seen[0][1], tools.gemini())
        # Second turn includes the original model parts and a user functionResponse part.
        fn_resp = seen[1][0][-1]["parts"][0]["functionResponse"]
        self.assertEqual(fn_resp["name"], "search_wikipedia")
        self.assertEqual(fn_resp["response"]["results"][0]["permalink"], SRC["permalink"])
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(out.getvalue().strip(), "Spain won (https://en.wikipedia.org/w/index.php?oldid=1390648811).")

    def test_tool_validation_error_returned_to_model(self):
        tools = FakeTools(errors={"bad_tool": ValueError("unknown tool 'bad_tool'")})
        turns = [
            {
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "toolu_bad", "name": "bad_tool", "input": {}}],
            },
            {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Recovered cleanly."}],
            },
        ]
        seen = []

        def fake_anthropic(messages, tool_defs):
            seen.append(list(messages))
            return turns.pop(0)

        out, err = io.StringIO(), io.StringIO()
        code = agent.main(["agent.py", "--provider", "anthropic", "Test?"], tools=tools, llm=fake_anthropic, out=out, err=err)
        self.assertEqual(code, 0)
        res = seen[1][-1]["content"][0]
        self.assertTrue(res["is_error"])
        self.assertIn("unknown tool", res["content"])
        self.assertIn("Recovered cleanly.", out.getvalue())

    def test_max_steps_stops_runaway_loop(self):
        tools = FakeTools()

        def always_tool(messages, tool_defs):
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "search_wikipedia", "arguments": '{"query": "loop"}'},
                        }],
                    }
                }]
            }

        out, err = io.StringIO(), io.StringIO()
        code = agent.main(
            ["agent.py", "--provider", "openai", "--max-steps", "2", "Loop forever?"],
            tools=tools, llm=always_tool, out=out, err=err,
        )
        self.assertEqual(code, 1)
        self.assertEqual(len(tools.calls), 2)
        self.assertIn("max steps", err.getvalue().lower())

    def test_provider_autodetect_and_usage(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test"}, clear=True):
            self.assertEqual(agent.detect_provider(), "anthropic")
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "gm-test"}, clear=True):
            self.assertEqual(agent.detect_provider(), "gemini")
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "gk-test"}, clear=True):
            self.assertEqual(agent.detect_provider(), "gemini")
        with mock.patch.dict(os.environ, {"LLM_BASE_URL": "http://localhost:11434/v1", "ANTHROPIC_API_KEY": "x"}, clear=True):
            self.assertEqual(agent.detect_provider(), "openai")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(agent.detect_provider(), "openai")

        out = io.StringIO()
        self.assertEqual(agent.main(["agent.py"], tools=FakeTools(), out=out, err=io.StringIO()), 2)
        self.assertIn("Usage:", out.getvalue())

        out_help = io.StringIO()
        self.assertEqual(agent.main(["agent.py", "--help"], tools=FakeTools(), out=out_help, err=io.StringIO()), 0)
        self.assertIn("Usage:", out_help.getvalue())

        out_bad = io.StringIO()
        self.assertEqual(agent.main(["agent.py", "--provider", "bogus", "hi"], tools=FakeTools(), out=out_bad, err=io.StringIO()), 2)
        self.assertIn("Usage:", out_bad.getvalue())


class CrewAIAgent(unittest.TestCase):
    def test_build_llm_env_providers(self):
        seen = []

        def fake_llm(**kw):
            seen.append(kw)
            return kw

        cfg = crew.build_llm({"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"}, llm_cls=fake_llm)
        self.assertEqual(cfg, {"model": "openai/qwen3-coder-32k:latest", "base_url": "http://localhost:11434/v1", "api_key": "ollama", "temperature": 0})

        self.assertEqual(crew.build_llm({"OPENAI_API_KEY": "sk-test"}, llm_cls=fake_llm)["model"], "openai/gpt-4o-mini")
        self.assertEqual(crew.build_llm({"ANTHROPIC_API_KEY": "sk-ant"}, llm_cls=fake_llm)["model"], "anthropic/claude-sonnet-4-5")
        self.assertEqual(crew.build_llm({"GEMINI_API_KEY": "gm-key"}, llm_cls=fake_llm)["model"], "gemini/gemini-2.5-flash")

        with self.assertRaises(SystemExit) as ctx:
            crew.build_llm({"LLM_BASE_URL": "http://localhost:11434/v1"}, llm_cls=fake_llm)
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            crew.build_llm({}, llm_cls=fake_llm)
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_tools_llm_and_prints_result(self):
        seen = {}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["t1", "t2"]

        def fake_llm():
            return "fake-llm"

        class FakeCrew:
            def kickoff(self):
                return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        def fake_crew(question, tools, llm, verbose=False):
            seen["crew"] = (question, tools, llm, verbose)
            return FakeCrew()

        out = io.StringIO()
        code = crew.main(
            ["crew.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "--verbose", "Who", "won?"],
            out=out, make_tools=fake_tools, make_llm=fake_llm, make_crew=fake_crew,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["crew"], ("Who won?", ["t1", "t2"], "fake-llm", True))
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(crew.main(["crew.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(crew.main(["crew.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class OpenAIAgentsExample(unittest.TestCase):
    def test_build_model_env_providers(self):
        seen = {}

        def fake_client(**kw):
            seen["client"] = kw
            return "fake-client"

        def fake_chat_model(**kw):
            seen["chat_model"] = kw
            return kw

        def fake_disable_tracing(v):
            seen["tracing_disabled"] = v

        m = researcher.build_model(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            chat_model_cls=fake_chat_model,
            client_cls=fake_client,
            disable_tracing=fake_disable_tracing,
        )
        self.assertTrue(seen["tracing_disabled"])
        self.assertEqual(seen["client"], {"base_url": "http://localhost:11434/v1", "api_key": "ollama"})
        self.assertEqual(m, {"model": "qwen3-coder-32k:latest", "openai_client": "fake-client"})

        self.assertEqual(researcher.build_model({"OPENAI_API_KEY": "sk-test"}), "gpt-4o-mini")
        self.assertEqual(
            researcher.build_model({"OPENAI_API_KEY": "sk-test", "LLM_MODEL": "gpt-4.1-mini"}),
            "gpt-4.1-mini",
        )

        with self.assertRaises(SystemExit) as ctx:
            researcher.build_model({"LLM_BASE_URL": "http://localhost:11434/v1"})
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            researcher.build_model({})
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_tools_model_and_prints_result(self):
        seen = {}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["t1", "t2"]

        def fake_model():
            return "gpt-4o-mini"

        def fake_agent(tools, model):
            seen["agent"] = (tools, model)
            return "fake-agent"

        def fake_runner(agent_obj, question):
            seen["run"] = (agent_obj, question)
            return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        out = io.StringIO()
        code = researcher.main(
            ["researcher.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_tools=fake_tools,
            make_model=fake_model,
            make_agent=fake_agent,
            runner=fake_runner,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], (["t1", "t2"], "gpt-4o-mini"))
        self.assertEqual(seen["run"], ("fake-agent", "Who won?"))
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(researcher.main(["researcher.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(researcher.main(["researcher.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class SmolagentsExample(unittest.TestCase):
    def test_build_model_env_providers(self):
        def fake_model(**kw):
            return kw

        m = smol_agent.build_model(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            model_cls=fake_model,
        )
        self.assertEqual(m, {"model_id": "qwen3-coder-32k:latest", "api_base": "http://localhost:11434/v1", "api_key": "ollama"})

        self.assertEqual(
            smol_agent.build_model({"OPENAI_API_KEY": "sk-test"}, model_cls=fake_model),
            {"model_id": "gpt-4o-mini", "api_key": "sk-test"},
        )

        with self.assertRaises(SystemExit) as ctx:
            smol_agent.build_model({"LLM_BASE_URL": "http://localhost:11434/v1"}, model_cls=fake_model)
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            smol_agent.build_model({}, model_cls=fake_model)
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_tools_model_code_flag_and_prints_result(self):
        seen = {}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["t1", "t2"]

        def fake_model():
            return "fake-model"

        class FakeAgent:
            def run(self, q):
                seen["question"] = q
                return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        def fake_agent(tools, model, use_code=False):
            seen["agent"] = (tools, model, use_code)
            return FakeAgent()

        out = io.StringIO()
        code = smol_agent.main(
            ["smol_agent.py", "--code", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_tools=fake_tools,
            make_model=fake_model,
            make_agent=fake_agent,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], (["t1", "t2"], "fake-model", True))
        self.assertEqual(seen["question"], "Who won?")
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(smol_agent.main(["smol_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(smol_agent.main(["smol_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class PydanticAIExample(unittest.TestCase):
    def test_build_model_env_providers(self):
        def fake_provider(**kw):
            return ("provider", kw)

        def fake_chat_model(model_name, provider=None):
            return ("chat", model_name, provider)

        m = pydantic_agent.build_model(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            model_cls=fake_chat_model,
            provider_cls=fake_provider,
        )
        self.assertEqual(
            m,
            ("chat", "qwen3-coder-32k:latest", ("provider", {"base_url": "http://localhost:11434/v1", "api_key": "ollama"})),
        )

        self.assertEqual(
            pydantic_agent.build_model({"PYDANTIC_AI_MODEL": "anthropic:claude-sonnet-4-0"}),
            "anthropic:claude-sonnet-4-0",
        )
        self.assertEqual(
            pydantic_agent.build_model({"OPENAI_API_KEY": "sk-test"}),
            "openai:gpt-4o-mini",
        )
        self.assertEqual(
            pydantic_agent.build_model({"ANTHROPIC_API_KEY": "sk-ant-test"}),
            "anthropic:claude-sonnet-4-0",
        )
        self.assertEqual(
            pydantic_agent.build_model({"GEMINI_API_KEY": "gm-test"}),
            "google-gla:gemini-2.5-flash",
        )

        with self.assertRaises(SystemExit) as ctx:
            pydantic_agent.build_model({"LLM_BASE_URL": "http://localhost:11434/v1"})
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            pydantic_agent.build_model({})
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_toolset_model_and_prints_result(self):
        seen = {}

        def fake_toolset(limit=3, only=None):
            seen["toolset"] = (limit, only)
            return "fake-toolset"

        def fake_model():
            return "fake-model"

        class FakeResult:
            output = "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        class FakeAgent:
            def run_sync(self, q):
                seen["question"] = q
                return FakeResult()

        def fake_agent(toolset, model):
            seen["agent"] = (toolset, model)
            return FakeAgent()

        out = io.StringIO()
        code = pydantic_agent.main(
            ["pydantic_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_toolset=fake_toolset,
            make_model=fake_model,
            make_agent=fake_agent,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["toolset"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], ("fake-toolset", "fake-model"))
        self.assertEqual(seen["question"], "Who won?")
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(pydantic_agent.main(["pydantic_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(pydantic_agent.main(["pydantic_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class GoogleADKExample(unittest.TestCase):
    def test_build_model_env_providers(self):
        def fake_litellm(**kw):
            return ("litellm", kw)

        m = adk_agent.build_model(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            litellm_cls=fake_litellm,
        )
        self.assertEqual(
            m,
            ("litellm", {"model": "openai/qwen3-coder-32k:latest", "api_base": "http://localhost:11434/v1", "api_key": "ollama"}),
        )

        self.assertEqual(
            adk_agent.build_model({"ADK_MODEL": "gemini-2.5-pro"}),
            "gemini-2.5-pro",
        )
        self.assertEqual(
            adk_agent.build_model({"GEMINI_API_KEY": "gm-test"}),
            "gemini-2.5-flash",
        )
        self.assertEqual(
            adk_agent.build_model({"OPENAI_API_KEY": "sk-test"}, litellm_cls=fake_litellm),
            ("litellm", {"model": "openai/gpt-4o-mini"}),
        )
        self.assertEqual(
            adk_agent.build_model({"ANTHROPIC_API_KEY": "sk-ant-test"}, litellm_cls=fake_litellm),
            ("litellm", {"model": "anthropic/claude-sonnet-4-0"}),
        )

        with self.assertRaises(SystemExit) as ctx:
            adk_agent.build_model({"LLM_BASE_URL": "http://localhost:11434/v1"}, litellm_cls=fake_litellm)
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            adk_agent.build_model({}, litellm_cls=fake_litellm)
        self.assertIn("GEMINI_API_KEY", str(ctx2.exception))

    def test_main_wires_toolset_model_and_prints_result(self):
        seen = {}

        def fake_toolset(limit=3, only=None):
            seen["toolset"] = (limit, only)
            return "fake-toolset"

        def fake_model():
            return "fake-model"

        def fake_agent(toolset, model):
            seen["agent"] = (toolset, model)
            return "fake-agent"

        def fake_runner(agent_obj, question):
            seen["run"] = (agent_obj, question)
            return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        out = io.StringIO()
        code = adk_agent.main(
            ["adk_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_toolset=fake_toolset,
            make_model=fake_model,
            make_agent=fake_agent,
            runner=fake_runner,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["toolset"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], ("fake-toolset", "fake-model"))
        self.assertEqual(seen["run"], ("fake-agent", "Who won?"))
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(adk_agent.main(["adk_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(adk_agent.main(["adk_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class StrandsAgentExample(unittest.TestCase):
    def test_build_model_env_providers(self):
        def fake_openai(**kw):
            return ("openai", kw)

        def fake_anthropic(**kw):
            return ("anthropic", kw)

        def fake_gemini(**kw):
            return ("gemini", kw)

        def fake_bedrock(**kw):
            return ("bedrock", kw)

        m = strands_agent.build_model(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            openai_cls=fake_openai,
        )
        self.assertEqual(
            m,
            ("openai", {"client_args": {"base_url": "http://localhost:11434/v1", "api_key": "ollama"}, "model_id": "qwen3-coder-32k:latest"}),
        )

        self.assertEqual(
            strands_agent.build_model({"STRANDS_MODEL": "us.anthropic.claude-sonnet-4-20250514-v1:0"}, bedrock_cls=fake_bedrock),
            ("bedrock", {"model_id": "us.anthropic.claude-sonnet-4-20250514-v1:0"}),
        )
        self.assertEqual(
            strands_agent.build_model({"AWS_REGION": "us-east-1"}, bedrock_cls=fake_bedrock),
            ("bedrock", {}),
        )
        self.assertEqual(
            strands_agent.build_model({"OPENAI_API_KEY": "sk-test"}, openai_cls=fake_openai),
            ("openai", {"client_args": {"api_key": "sk-test"}, "model_id": "gpt-4o-mini"}),
        )
        self.assertEqual(
            strands_agent.build_model({"ANTHROPIC_API_KEY": "sk-ant-test"}, anthropic_cls=fake_anthropic),
            ("anthropic", {"client_args": {"api_key": "sk-ant-test"}, "model_id": "claude-sonnet-4-0", "max_tokens": 1024}),
        )
        self.assertEqual(
            strands_agent.build_model({"GEMINI_API_KEY": "gm-test"}, gemini_cls=fake_gemini),
            ("gemini", {"client_args": {"api_key": "gm-test"}, "model_id": "gemini-2.5-flash"}),
        )

        with self.assertRaises(SystemExit) as ctx:
            strands_agent.build_model({"LLM_BASE_URL": "http://localhost:11434/v1"}, openai_cls=fake_openai)
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            strands_agent.build_model({})
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_provider_model_and_prints_result(self):
        seen = {}

        def fake_provider(limit=3, only=None):
            seen["provider"] = (limit, only)
            return "fake-provider"

        def fake_model():
            return "fake-model"

        class FakeAgent:
            def __call__(self, q):
                seen["question"] = q
                return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        def fake_agent(provider, model):
            seen["agent"] = (provider, model)
            return FakeAgent()

        out = io.StringIO()
        code = strands_agent.main(
            ["strands_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_provider=fake_provider,
            make_model=fake_model,
            make_agent=fake_agent,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["provider"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], ("fake-provider", "fake-model"))
        self.assertEqual(seen["question"], "Who won?")
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(strands_agent.main(["strands_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(strands_agent.main(["strands_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class AgnoAgentExample(unittest.TestCase):
    def test_build_model_env_providers(self):
        def fake_openai_like(**kw):
            return ("openai_like", kw)

        def fake_openai(**kw):
            return ("openai", kw)

        def fake_anthropic(**kw):
            return ("anthropic", kw)

        def fake_gemini(**kw):
            return ("gemini", kw)

        m = agno_agent.build_model(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            openai_like_cls=fake_openai_like,
        )
        self.assertEqual(
            m,
            ("openai_like", {"id": "qwen3-coder-32k:latest", "base_url": "http://localhost:11434/v1", "api_key": "ollama"}),
        )

        self.assertEqual(
            agno_agent.build_model({"OPENAI_API_KEY": "sk-test"}, openai_cls=fake_openai),
            ("openai", {"id": "gpt-4o-mini", "api_key": "sk-test"}),
        )
        self.assertEqual(
            agno_agent.build_model({"ANTHROPIC_API_KEY": "sk-ant-test"}, anthropic_cls=fake_anthropic),
            ("anthropic", {"id": "claude-sonnet-4-0", "api_key": "sk-ant-test"}),
        )
        self.assertEqual(
            agno_agent.build_model({"GEMINI_API_KEY": "gm-test"}, gemini_cls=fake_gemini),
            ("gemini", {"id": "gemini-2.5-flash", "api_key": "gm-test"}),
        )

        with self.assertRaises(SystemExit) as ctx:
            agno_agent.build_model({"LLM_BASE_URL": "http://localhost:11434/v1"}, openai_like_cls=fake_openai_like)
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            agno_agent.build_model({})
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_toolkit_model_and_prints_result(self):
        seen = {}

        def fake_toolkit(limit=3, only=None):
            seen["toolkit"] = (limit, only)
            return "fake-toolkit"

        def fake_model():
            return "fake-model"

        class FakeResult:
            content = "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        class FakeAgent:
            def run(self, q):
                seen["question"] = q
                return FakeResult()

        def fake_agent(toolkit, model):
            seen["agent"] = (toolkit, model)
            return FakeAgent()

        out = io.StringIO()
        code = agno_agent.main(
            ["agno_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_toolkit=fake_toolkit,
            make_model=fake_model,
            make_agent=fake_agent,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["toolkit"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], ("fake-toolkit", "fake-model"))
        self.assertEqual(seen["question"], "Who won?")
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(agno_agent.main(["agno_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(agno_agent.main(["agno_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class MicrosoftAgentFrameworkExample(unittest.TestCase):
    def test_build_client_env_providers(self):
        def fake_openai_completion(**kw):
            return ("openai_completion", kw)

        def fake_openai(**kw):
            return ("openai", kw)

        def fake_anthropic(**kw):
            return ("anthropic", kw)

        def fake_gemini(**kw):
            return ("gemini", kw)

        c = af_agent.build_client(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            openai_completion_cls=fake_openai_completion,
        )
        self.assertEqual(
            c,
            (
                "openai_completion",
                {"model": "qwen3-coder-32k:latest", "base_url": "http://localhost:11434/v1", "api_key": "ollama"},
            ),
        )

        self.assertEqual(
            af_agent.build_client({"OPENAI_API_KEY": "sk-test"}, openai_cls=fake_openai),
            ("openai", {"model": "gpt-4o-mini", "api_key": "sk-test"}),
        )
        self.assertEqual(
            af_agent.build_client({"ANTHROPIC_API_KEY": "sk-ant-test"}, anthropic_cls=fake_anthropic),
            ("anthropic", {"model": "claude-sonnet-4-0", "api_key": "sk-ant-test"}),
        )
        self.assertEqual(
            af_agent.build_client({"GEMINI_API_KEY": "gm-test"}, gemini_cls=fake_gemini),
            ("gemini", {"model": "gemini-2.5-flash", "api_key": "gm-test"}),
        )

        with self.assertRaises(SystemExit) as ctx:
            af_agent.build_client(
                {"LLM_BASE_URL": "http://localhost:11434/v1"},
                openai_completion_cls=fake_openai_completion,
            )
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            af_agent.build_client({})
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_tools_client_and_prints_result(self):
        seen = {}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["fake-tool"]

        def fake_client():
            return "fake-client"

        class FakeResult:
            text = "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        class FakeAgent:
            async def run(self, q):
                seen["question"] = q
                return FakeResult()

        def fake_agent(tools, client):
            seen["agent"] = (tools, client)
            return FakeAgent()

        out = io.StringIO()
        code = af_agent.main(
            ["af_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_tools=fake_tools,
            make_client=fake_client,
            make_agent=fake_agent,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], (["fake-tool"], "fake-client"))
        self.assertEqual(seen["question"], "Who won?")
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(af_agent.main(["af_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(af_agent.main(["af_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class AutoGenExample(unittest.TestCase):
    def test_build_client_env_providers(self):
        def fake_openai(**kw):
            return ("openai", kw)

        def fake_anthropic(**kw):
            return ("anthropic", kw)

        c = autogen_agent.build_client(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            openai_cls=fake_openai,
        )
        self.assertEqual(
            c,
            (
                "openai",
                {
                    "model": "qwen3-coder-32k:latest",
                    "base_url": "http://localhost:11434/v1",
                    "api_key": "ollama",
                    "model_info": {
                        "vision": False,
                        "function_calling": True,
                        "json_output": True,
                        "family": "unknown",
                        "structured_output": False,
                    },
                },
            ),
        )

        self.assertEqual(
            autogen_agent.build_client({"OPENAI_API_KEY": "sk-test"}, openai_cls=fake_openai),
            ("openai", {"model": "gpt-4o-mini", "api_key": "sk-test"}),
        )
        self.assertEqual(
            autogen_agent.build_client({"ANTHROPIC_API_KEY": "sk-ant-test"}, anthropic_cls=fake_anthropic),
            ("anthropic", {"model": "claude-sonnet-4-0", "api_key": "sk-ant-test"}),
        )
        self.assertEqual(
            autogen_agent.build_client({"GEMINI_API_KEY": "gm-test"}, openai_cls=fake_openai),
            ("openai", {"model": "gemini-2.5-flash", "api_key": "gm-test"}),
        )

        with self.assertRaises(SystemExit) as ctx:
            autogen_agent.build_client({"LLM_BASE_URL": "http://localhost:11434/v1"}, openai_cls=fake_openai)
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            autogen_agent.build_client({})
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_tools_client_closes_and_prints_result(self):
        seen = {"closed": False}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["fake-tool"]

        class FakeClient:
            async def close(self):
                seen["closed"] = True

        fake_client_obj = FakeClient()

        class FakeMessage:
            content = "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        class FakeResult:
            messages = [FakeMessage()]

        class FakeAgent:
            async def run(self, task):
                seen["question"] = task
                return FakeResult()

        def fake_agent(tools, client):
            seen["agent"] = (tools, client)
            return FakeAgent()

        out = io.StringIO()
        code = autogen_agent.main(
            ["autogen_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_tools=fake_tools,
            make_client=lambda: fake_client_obj,
            make_agent=fake_agent,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], (["fake-tool"], fake_client_obj))
        self.assertEqual(seen["question"], "Who won?")
        self.assertTrue(seen["closed"])
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(autogen_agent.main(["autogen_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(autogen_agent.main(["autogen_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class HaystackAgentExample(unittest.TestCase):
    def test_build_generator_env_providers(self):
        class FakeSecret:
            @classmethod
            def from_token(cls, tok):
                return ("secret", tok)

        def fake_openai(**kw):
            return ("openai", kw)

        g = haystack_agent.build_generator(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            openai_cls=fake_openai,
            secret_cls=FakeSecret,
        )
        self.assertEqual(
            g,
            (
                "openai",
                {
                    "model": "qwen3-coder-32k:latest",
                    "api_base_url": "http://localhost:11434/v1",
                    "api_key": ("secret", "ollama"),
                },
            ),
        )

        self.assertEqual(
            haystack_agent.build_generator(
                {"OPENAI_API_KEY": "sk-test"},
                openai_cls=fake_openai,
                secret_cls=FakeSecret,
            ),
            ("openai", {"model": "gpt-4o-mini", "api_key": ("secret", "sk-test")}),
        )

        self.assertEqual(
            haystack_agent.build_generator(
                {"GEMINI_API_KEY": "gm-test"},
                openai_cls=fake_openai,
                secret_cls=FakeSecret,
            ),
            (
                "openai",
                {
                    "model": "gemini-2.5-flash",
                    "api_base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                    "api_key": ("secret", "gm-test"),
                },
            ),
        )

        with self.assertRaises(SystemExit) as ctx:
            haystack_agent.build_generator(
                {"LLM_BASE_URL": "http://localhost:11434/v1"},
                openai_cls=fake_openai,
                secret_cls=FakeSecret,
            )
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            haystack_agent.build_generator({}, openai_cls=fake_openai, secret_cls=FakeSecret)
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_agent_and_retrieve_modes(self):
        seen = {}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["fake-tool"]

        def fake_gen():
            return "fake-gen"

        def fake_agent(tools, gen):
            seen["agent"] = (tools, gen)
            return "fake-agent"

        def fake_runner(agent_obj, question):
            seen["run"] = (agent_obj, question)
            return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        out = io.StringIO()
        code = haystack_agent.main(
            ["haystack_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_tools=fake_tools,
            make_generator=fake_gen,
            make_agent=fake_agent,
            runner=fake_runner,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], (["fake-tool"], "fake-gen"))
        self.assertEqual(seen["run"], ("fake-agent", "Who won?"))
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        class FakeDoc:
            content = "Spain won the final."
            meta = {"title": "2026 FIFA World Cup", "section": "Final", "permalink": SRC["permalink"]}

        def fake_retrieve(question, limit=3):
            seen["retrieve"] = (question, limit)
            return [FakeDoc()]

        out_ret = io.StringIO()
        code_ret = haystack_agent.main(
            ["haystack_agent.py", "--retrieve", "--limit", "2", "Who", "won?"],
            out=out_ret,
            retriever_runner=fake_retrieve,
        )
        self.assertEqual(code_ret, 0)
        self.assertEqual(seen["retrieve"], ("Who won?", 2))
        self.assertIn("2026 FIFA World Cup", out_ret.getvalue())
        self.assertIn(SRC["permalink"], out_ret.getvalue())
        self.assertIn("CC BY-SA 4.0", out_ret.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(haystack_agent.main(["haystack_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(haystack_agent.main(["haystack_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class DspyAgentExample(unittest.TestCase):
    def test_build_lm_env_providers(self):
        def fake_lm(model, **kw):
            return (model, kw)

        self.assertEqual(
            dspy_agent.build_lm(
                {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
                lm_cls=fake_lm,
            ),
            (
                "openai/qwen3-coder-32k:latest",
                {"api_base": "http://localhost:11434/v1", "api_key": "ollama"},
            ),
        )
        self.assertEqual(
            dspy_agent.build_lm({"OPENAI_API_KEY": "sk-test"}, lm_cls=fake_lm),
            ("openai/gpt-4o-mini", {"api_key": "sk-test"}),
        )
        self.assertEqual(
            dspy_agent.build_lm({"ANTHROPIC_API_KEY": "ak-test"}, lm_cls=fake_lm),
            ("anthropic/claude-sonnet-4-5", {"api_key": "ak-test"}),
        )
        self.assertEqual(
            dspy_agent.build_lm({"GEMINI_API_KEY": "gm-test"}, lm_cls=fake_lm),
            ("gemini/gemini-2.5-flash", {"api_key": "gm-test"}),
        )
        with self.assertRaises(SystemExit) as ctx:
            dspy_agent.build_lm({"LLM_BASE_URL": "http://localhost:11434/v1"}, lm_cls=fake_lm)
        self.assertIn("LLM_MODEL", str(ctx.exception))
        with self.assertRaises(SystemExit) as ctx2:
            dspy_agent.build_lm({}, lm_cls=fake_lm)
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_agent_and_retrieve_modes(self):
        seen = {}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["fake-tool"]

        def fake_lm():
            return "fake-lm"

        def fake_react(tools):
            seen["react"] = tools
            return "fake-react"

        def fake_runner(react_obj, lm, question):
            seen["run"] = (react_obj, lm, question)
            return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        out = io.StringIO()
        code = dspy_agent.main(
            ["dspy_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_tools=fake_tools,
            make_lm=fake_lm,
            make_react=fake_react,
            runner=fake_runner,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["react"], ["fake-tool"])
        self.assertEqual(seen["run"], ("fake-react", "fake-lm", "Who won?"))
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        def fake_retrieve(question, limit=3):
            seen["retrieve"] = (question, limit)
            return [
                {
                    "title": "2026 FIFA World Cup",
                    "section": "Final",
                    "permalink": SRC["permalink"],
                    "text": "Spain won the final.",
                }
            ]

        out_ret = io.StringIO()
        code_ret = dspy_agent.main(
            ["dspy_agent.py", "--retrieve", "--limit", "2", "Who", "won?"],
            out=out_ret,
            retriever_runner=fake_retrieve,
        )
        self.assertEqual(code_ret, 0)
        self.assertEqual(seen["retrieve"], ("Who won?", 2))
        self.assertIn("2026 FIFA World Cup", out_ret.getvalue())
        self.assertIn(SRC["permalink"], out_ret.getvalue())
        self.assertIn("CC BY-SA 4.0", out_ret.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(dspy_agent.main(["dspy_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(dspy_agent.main(["dspy_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class LiveKitAgentExample(unittest.TestCase):
    def test_build_llm_env_providers(self):
        def fake_openai(**kw):
            return ("openai", kw)

        def fake_anthropic(**kw):
            return ("anthropic", kw)

        def fake_google(**kw):
            return ("google", kw)

        self.assertEqual(
            livekit_agent.build_llm(
                {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
                openai_cls=fake_openai,
            ),
            (
                "openai",
                {
                    "model": "qwen3-coder-32k:latest",
                    "base_url": "http://localhost:11434/v1",
                    "api_key": "ollama",
                },
            ),
        )
        self.assertEqual(
            livekit_agent.build_llm({"OPENAI_API_KEY": "sk-test"}, openai_cls=fake_openai),
            ("openai", {"model": "gpt-4o-mini", "api_key": "sk-test"}),
        )
        self.assertEqual(
            livekit_agent.build_llm({"ANTHROPIC_API_KEY": "ak-test"}, anthropic_cls=fake_anthropic),
            ("anthropic", {"model": "claude-sonnet-4-0", "api_key": "ak-test"}),
        )
        self.assertEqual(
            livekit_agent.build_llm({"GEMINI_API_KEY": "gm-test"}, google_cls=fake_google),
            ("google", {"model": "gemini-2.5-flash", "api_key": "gm-test"}),
        )
        with self.assertRaises(SystemExit) as ctx:
            livekit_agent.build_llm({"LLM_BASE_URL": "http://localhost:11434/v1"}, openai_cls=fake_openai)
        self.assertIn("LLM_MODEL", str(ctx.exception))
        with self.assertRaises(SystemExit) as ctx2:
            livekit_agent.build_llm({}, openai_cls=fake_openai)
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_tools_and_toolset_modes(self):
        seen = {}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["fake-tool"]

        def fake_toolset(limit=3, only=None):
            seen["toolset"] = (limit, only)
            return "fake-toolset"

        def fake_llm():
            return "fake-llm"

        def fake_agent(tools):
            seen["agent_tools"] = tools
            return "fake-agent"

        async def fake_runner(agent_obj, llm_obj, question):
            seen["run"] = (agent_obj, llm_obj, question)
            return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        out = io.StringIO()
        code = livekit_agent.main(
            ["livekit_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_tools=fake_tools,
            make_llm=fake_llm,
            make_agent=fake_agent,
            runner=fake_runner,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent_tools"], ["fake-tool"])
        self.assertEqual(seen["run"], ("fake-agent", "fake-llm", "Who won?"))
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_ts = io.StringIO()
        code_ts = livekit_agent.main(
            ["livekit_agent.py", "--toolset", "--limit", "2", "Who", "won?"],
            out=out_ts,
            make_toolset=fake_toolset,
            make_llm=fake_llm,
            make_agent=fake_agent,
            runner=fake_runner,
        )
        self.assertEqual(code_ts, 0)
        self.assertEqual(seen["toolset"], (2, None))
        self.assertEqual(seen["agent_tools"], ["fake-toolset"])
        self.assertIn("Spain won the 2026 FIFA World Cup", out_ts.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(livekit_agent.main(["livekit_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(livekit_agent.main(["livekit_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class PipecatAgentExample(unittest.TestCase):
    def test_build_llm_env_providers(self):
        def fake_openai(**kw):
            return ("openai", kw)

        def fake_anthropic(**kw):
            return ("anthropic", kw)

        def fake_google(**kw):
            return ("google", kw)

        self.assertEqual(
            pipecat_agent.build_llm(
                {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
                openai_cls=fake_openai,
            ),
            (
                "openai",
                {
                    "model": "qwen3-coder-32k:latest",
                    "base_url": "http://localhost:11434/v1",
                    "api_key": "ollama",
                },
            ),
        )
        self.assertEqual(
            pipecat_agent.build_llm({"OPENAI_API_KEY": "sk-test"}, openai_cls=fake_openai),
            ("openai", {"model": "gpt-4o-mini", "api_key": "sk-test"}),
        )
        self.assertEqual(
            pipecat_agent.build_llm({"ANTHROPIC_API_KEY": "ak-test"}, anthropic_cls=fake_anthropic),
            ("anthropic", {"model": "claude-sonnet-4-0", "api_key": "ak-test"}),
        )
        self.assertEqual(
            pipecat_agent.build_llm({"GEMINI_API_KEY": "gm-test"}, google_cls=fake_google),
            ("google", {"model": "gemini-2.5-flash", "api_key": "gm-test"}),
        )
        with self.assertRaises(SystemExit) as ctx:
            pipecat_agent.build_llm({"LLM_BASE_URL": "http://localhost:11434/v1"}, openai_cls=fake_openai)
        self.assertIn("LLM_MODEL", str(ctx.exception))
        with self.assertRaises(SystemExit) as ctx2:
            pipecat_agent.build_llm({}, openai_cls=fake_openai)
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_auto_and_register_modes(self):
        seen = {}

        def fake_tools(limit=3, only=None):
            seen["tools"] = (limit, only)
            return ["fake-schema"]

        def fake_register(llm_obj, limit=3, only=None):
            seen["register"] = (llm_obj, limit, only)
            return "fake-tools-schema"

        def fake_llm():
            return "fake-llm"

        async def fake_runner(llm_obj, tools, question):
            seen["run"] = (llm_obj, tools, question)
            return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        out = io.StringIO()
        code = pipecat_agent.main(
            ["pipecat_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_tools=fake_tools,
            make_llm=fake_llm,
            runner=fake_runner,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["tools"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["run"], ("fake-llm", ["fake-schema"], "Who won?"))
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_reg = io.StringIO()
        code_reg = pipecat_agent.main(
            ["pipecat_agent.py", "--register", "--limit", "2", "Who", "won?"],
            out=out_reg,
            register_tools=fake_register,
            make_llm=fake_llm,
            runner=fake_runner,
        )
        self.assertEqual(code_reg, 0)
        self.assertEqual(seen["register"], ("fake-llm", 2, None))
        self.assertEqual(seen["run"], ("fake-llm", "fake-tools-schema", "Who won?"))
        self.assertIn("Spain won the 2026 FIFA World Cup", out_reg.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(pipecat_agent.main(["pipecat_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(pipecat_agent.main(["pipecat_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class ClaudeAgentSdkExample(unittest.TestCase):
    def test_build_options_and_extract_reply(self):
        def fake_options(**kw):
            return kw

        opts = claude_agent.build_options(
            {"type": "sdk", "name": "wikivectors", "instance": "srv"},
            ["mcp__wikivectors__search_wikipedia"],
            env={"CLAUDE_MODEL": "claude-sonnet-4-5"},
            options_cls=fake_options,
        )
        self.assertEqual(opts["tools"], [])
        self.assertTrue(opts["strict_mcp_config"])
        self.assertEqual(opts["model"], "claude-sonnet-4-5")
        self.assertIn("wikivectors", opts["mcp_servers"])
        self.assertEqual(opts["allowed_tools"], ["mcp__wikivectors__search_wikipedia"])

        opts_override = claude_agent.build_options(
            {"type": "sdk", "name": "wiki", "instance": "srv"},
            ["mcp__wiki__search_wikipedia"],
            server_name="wiki",
            model="claude-opus-4-1",
            env={},
            options_cls=fake_options,
        )
        self.assertEqual(opts_override["model"], "claude-opus-4-1")
        self.assertIn("wiki", opts_override["mcp_servers"])

        from types import SimpleNamespace

        msgs = [
            SimpleNamespace(content=[SimpleNamespace(text="Spain won the 2026 FIFA World Cup.")]),
            SimpleNamespace(result="fallback"),
        ]
        self.assertEqual(claude_agent.extract_reply(msgs), "Spain won the 2026 FIFA World Cup.")
        self.assertEqual(
            claude_agent.extract_reply([SimpleNamespace(result="Result fallback text")]),
            "Result fallback text",
        )

    def test_main_agent_and_check_modes(self):
        seen = {}

        def fake_server(limit=3, only=None, name="wikivectors"):
            seen["server"] = (limit, only, name)
            return {"type": "sdk", "name": name, "instance": "srv"}

        def fake_allowed(server_name="wikivectors", only=None):
            seen["allowed"] = (server_name, only)
            return [f"mcp__{server_name}__search_wikipedia"]

        def fake_options(server, allowed, server_name="wikivectors", model=None):
            seen["options"] = (server, allowed, server_name, model)
            return "fake-options"

        async def fake_runner(options, question):
            seen["run"] = (options, question)
            return "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        async def fake_check(server, question):
            seen["check"] = (server, question)
            return "MCP tools (5): search_wikipedia"

        out = io.StringIO()
        code = claude_agent.main(
            [
                "claude_agent.py",
                "--limit",
                "4",
                "--only",
                "search_wikipedia,answer_wikipedia_question",
                "--model",
                "claude-sonnet-4-5",
                "--server-name",
                "wiki",
                "Who",
                "won?",
            ],
            out=out,
            make_server=fake_server,
            make_allowed=fake_allowed,
            make_options=fake_options,
            runner=fake_runner,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["server"], (4, ["search_wikipedia", "answer_wikipedia_question"], "wiki"))
        self.assertEqual(seen["allowed"], ("wiki", ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["options"][2:], ("wiki", "claude-sonnet-4-5"))
        self.assertEqual(seen["run"], ("fake-options", "Who won?"))
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_check = io.StringIO()
        code_check = claude_agent.main(
            ["claude_agent.py", "--check", "--limit", "2", "Who", "won?"],
            out=out_check,
            make_server=fake_server,
            check_runner=fake_check,
        )
        self.assertEqual(code_check, 0)
        self.assertEqual(seen["check"][1], "Who won?")
        self.assertIn("MCP tools (5)", out_check.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(claude_agent.main(["claude_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(claude_agent.main(["claude_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class CamelAgentExample(unittest.TestCase):
    def test_build_model_env_providers(self):
        created = []

        def fake_create(**kw):
            created.append(kw)
            return ("model", kw)

        m = camel_agent.build_model(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            model_factory=fake_create,
        )
        self.assertEqual(
            m,
            (
                "model",
                {
                    "model_platform": "openai-compatible-model",
                    "model_type": "qwen3-coder-32k:latest",
                    "url": "http://localhost:11434/v1",
                    "api_key": "ollama",
                },
            ),
        )

        self.assertEqual(
            camel_agent.build_model({"OPENAI_API_KEY": "sk-test"}, model_factory=fake_create),
            ("model", {"model_platform": "openai", "model_type": "gpt-4o-mini", "api_key": "sk-test"}),
        )
        self.assertEqual(
            camel_agent.build_model({"ANTHROPIC_API_KEY": "sk-ant-test"}, model_factory=fake_create),
            ("model", {"model_platform": "anthropic", "model_type": "claude-sonnet-4-0", "api_key": "sk-ant-test"}),
        )
        self.assertEqual(
            camel_agent.build_model({"GEMINI_API_KEY": "gm-test"}, model_factory=fake_create),
            ("model", {"model_platform": "gemini", "model_type": "gemini-2.5-flash", "api_key": "gm-test"}),
        )

        with self.assertRaises(SystemExit) as ctx:
            camel_agent.build_model({"LLM_BASE_URL": "http://localhost:11434/v1"}, model_factory=fake_create)
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            camel_agent.build_model({}, model_factory=fake_create)
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_wires_toolkit_model_and_prints_result(self):
        seen = {}

        class FakeToolkit:
            def get_tools(self):
                return ["t1", "t2"]

        def fake_toolkit(limit=3, only=None):
            seen["toolkit"] = (limit, only)
            return FakeToolkit()

        def fake_model():
            return "fake-model"

        class FakeMsg:
            content = "Spain won the 2026 FIFA World Cup (https://en.wikipedia.org/w/index.php?oldid=1)."

        class FakeResponse:
            msgs = [FakeMsg()]

        class FakeAgent:
            def step(self, q):
                seen["question"] = q
                return FakeResponse()

        def fake_agent(tools, model):
            seen["agent"] = (tools, model)
            return FakeAgent()

        out = io.StringIO()
        code = camel_agent.main(
            ["camel_agent.py", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"],
            out=out,
            make_toolkit=fake_toolkit,
            make_model=fake_model,
            make_agent=fake_agent,
        )
        self.assertEqual(code, 0)
        self.assertEqual(seen["toolkit"], (4, ["search_wikipedia", "answer_wikipedia_question"]))
        self.assertEqual(seen["agent"], (["t1", "t2"], "fake-model"))
        self.assertEqual(seen["question"], "Who won?")
        self.assertIn("Spain won the 2026 FIFA World Cup", out.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(camel_agent.main(["camel_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(camel_agent.main(["camel_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


class LangChainAgentExample(unittest.TestCase):
    def test_parse_args_and_resolve_api_key(self):
        self.assertEqual(
            langchain_agent.parse_args(
                ["langchain_agent.py", "--retrieve", "--limit", "4", "--only", "search_wikipedia,answer_wikipedia_question", "Who", "won?"]
            ),
            (True, ["search_wikipedia", "answer_wikipedia_question"], 4, ["Who", "won?"]),
        )
        self.assertEqual(langchain_agent.parse_args(["langchain_agent.py", "--help"]), (False, None, 3, None))
        with self.assertRaises(SystemExit):
            langchain_agent.parse_args(["langchain_agent.py", "--limit", "99", "hi"])

        self.assertEqual(langchain_agent.resolve_api_key({"WIKIVECTORS_KEY": "wv_live_primary", "WIKIVECTORS_API_KEY": "wv_live_fallback"}), "wv_live_primary")
        self.assertEqual(langchain_agent.resolve_api_key({"WIKIVECTORS_API_KEY": '  "Bearer wv_live_fallback"  '}), "wv_live_fallback")
        self.assertEqual(langchain_agent.resolve_api_key({"WIKIVECTORS_KEY": "'wv_live_quoted'"}), "wv_live_quoted")
        self.assertEqual(langchain_agent.resolve_api_key({}), "")

    def test_build_model_env_providers(self):
        created = []

        def fake_chat(**kw):
            created.append(kw)
            return ("chat", kw)

        m = langchain_agent.build_model(
            {"LLM_BASE_URL": "http://localhost:11434/v1/", "LLM_MODEL": "qwen3-coder-32k:latest"},
            chat_cls=fake_chat,
        )
        self.assertEqual(
            m,
            (
                "chat",
                {
                    "model": "qwen3-coder-32k:latest",
                    "base_url": "http://localhost:11434/v1",
                    "api_key": "ollama",
                },
            ),
        )
        self.assertEqual(
            langchain_agent.build_model({"OPENAI_API_KEY": "sk-test"}, chat_cls=fake_chat),
            ("chat", {"model": "gpt-4o-mini", "api_key": "sk-test"}),
        )
        self.assertEqual(
            langchain_agent.build_model({"GEMINI_API_KEY": "gm-test"}, chat_cls=fake_chat),
            (
                "chat",
                {
                    "model": "gemini-2.5-flash",
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                    "api_key": "gm-test",
                },
            ),
        )

        with self.assertRaises(SystemExit) as ctx:
            langchain_agent.build_model({"LLM_BASE_URL": "http://localhost:11434/v1"}, chat_cls=fake_chat)
        self.assertIn("LLM_MODEL", str(ctx.exception))

        with self.assertRaises(SystemExit) as ctx2:
            langchain_agent.build_model({}, chat_cls=fake_chat)
        self.assertIn("OPENAI_API_KEY", str(ctx2.exception))

    def test_main_retrieve_and_agent_modes(self):
        seen = {}

        class FakeDoc:
            def __init__(self, content, metadata):
                self.page_content = content
                self.metadata = metadata

        class FakeRetriever:
            def __init__(self, k=3, **kw):
                seen["retriever_init"] = (k, kw)

            def invoke(self, q):
                seen["retrieve_q"] = q
                return [
                    FakeDoc(
                        "Spain won the 2026 FIFA World Cup final.",
                        {
                            "title": "2026 FIFA World Cup",
                            "section": "Final",
                            "permalink": "https://en.wikipedia.org/w/index.php?oldid=1390648811",
                        },
                    )
                ]

        out_r = io.StringIO()
        code_r = langchain_agent.main(
            ["langchain_agent.py", "--retrieve", "--limit", "2", "Who", "won?"],
            out=out_r,
            env={"WIKIVECTORS_KEY": "wv_live_test"},
            make_retriever=FakeRetriever,
        )
        self.assertEqual(code_r, 0)
        self.assertEqual(seen["retriever_init"][0], 2)
        self.assertEqual(seen["retrieve_q"], "Who won?")
        self.assertIn("2026 FIFA World Cup", out_r.getvalue())
        self.assertIn("oldid=1390648811", out_r.getvalue())
        self.assertIn("CC BY-SA 4.0", out_r.getvalue())

        class FakeTool:
            def __init__(self, name):
                self.name = name
                self.calls = []

            def invoke(self, args):
                self.calls.append(args)
                return {"results": [{"title": "2026 FIFA World Cup", "permalink": "https://en.wikipedia.org/w/index.php?oldid=1390648811"}]}

        fake_tool = FakeTool("search_wikipedia")

        def fake_tools(api_key=None, limit=3, only=None):
            seen["tools"] = (api_key, limit, only)
            return [fake_tool]

        class FakeResponse:
            def __init__(self, content, tool_calls=None):
                self.content = content
                self.tool_calls = tool_calls or []

        class FakeBoundModel:
            def __init__(self):
                self.turns = []

            def invoke(self, messages):
                self.turns.append(list(messages))
                if len(self.turns) == 1:
                    return FakeResponse("", tool_calls=[{"id": "call_1", "name": "search_wikipedia", "args": {"query": "Who won?"}}])
                return FakeResponse("Spain won (https://en.wikipedia.org/w/index.php?oldid=1390648811, CC BY-SA 4.0).")

        bound = FakeBoundModel()

        class FakeModel:
            def bind_tools(self, tools):
                seen["bound_tools"] = tools
                return bound

        class FakeMsg:
            def __init__(self, kind, content="", **kw):
                self.kind = kind
                self.content = content
                self.kw = kw

        out_a = io.StringIO()
        code_a = langchain_agent.main(
            ["langchain_agent.py", "--limit", "4", "--only", "search_wikipedia", "Who", "won?"],
            out=out_a,
            env={"WIKIVECTORS_API_KEY": "Bearer wv_live_test"},
            make_tools=fake_tools,
            make_model=lambda env=None: FakeModel(),
            msg_classes=(
                lambda content: FakeMsg("system", content),
                lambda content: FakeMsg("human", content),
                lambda content, tool_call_id="": FakeMsg("tool", content, tool_call_id=tool_call_id),
            ),
        )
        self.assertEqual(code_a, 0)
        self.assertEqual(seen["tools"], ("wv_live_test", 4, ["search_wikipedia"]))
        self.assertEqual(seen["bound_tools"], [fake_tool])
        self.assertEqual(fake_tool.calls, [{"query": "Who won?"}])
        self.assertEqual(len(bound.turns), 2)
        self.assertIn("Spain won", out_a.getvalue())

        out_usage = io.StringIO()
        self.assertEqual(langchain_agent.main(["langchain_agent.py"], out=out_usage), 2)
        self.assertIn("Usage:", out_usage.getvalue())

        out_help = io.StringIO()
        self.assertEqual(langchain_agent.main(["langchain_agent.py", "--help"], out=out_help), 0)
        self.assertIn("Usage:", out_help.getvalue())


if __name__ == "__main__":
    unittest.main()
