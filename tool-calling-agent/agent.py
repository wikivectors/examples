"""Tool-calling agent with current English Wikipedia via wikivectors.tools.

Works with OpenAI (and OpenRouter, Groq, Ollama, LM Studio), Anthropic, or Google
Gemini, with no extra packages beyond `wikivectors>=0.17`.

    pip install "wikivectors>=0.17"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3:4b
    python agent.py "Who won the 2026 FIFA World Cup, and who scored in the final?"

    # OpenAI:
    export OPENAI_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
    python agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Anthropic:
    export ANTHROPIC_API_KEY=sk-ant-... LLM_MODEL=claude-sonnet-4-5
    python agent.py "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."

    # Google Gemini:
    export GEMINI_API_KEY=... LLM_MODEL=gemini-2.5-flash
    python agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
"""
import json
import os
import sys
import urllib.error
import urllib.request

from wikivectors.tools import WikiVectorsTools

SYSTEM = (
    "You are a factual assistant with tools that read current English Wikipedia. "
    "Use the tools before answering questions about facts, people, places, numbers, or recent events. "
    "Cite the Wikipedia permalink (or url) from the tool results, and note Wikipedia (CC BY-SA 4.0). "
    "If the tools do not have the answer, say so instead of guessing."
)

USAGE = (
    'Usage: python agent.py [--provider openai|anthropic|gemini] [--only tool1,tool2] '
    '[--max-steps 6] [--quiet] "your question"'
)


def detect_provider():
    """Pick 'anthropic' or 'gemini' from env keys when no OpenAI/local base URL is set."""
    if os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    return "openai"


def _post_json(url, payload, headers):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        raise SystemExit(f"LLM HTTP {exc.code}: {body[:400]}") from exc


def call_openai(messages, tool_defs):
    base_url = (
        os.environ.get("LLM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).rstrip("/")
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "none"
    model = os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL")
    if not model:
        raise SystemExit("Set LLM_MODEL (or OPENAI_MODEL), e.g. qwen3:4b in Ollama or gpt-4o-mini.")
    return _post_json(
        base_url + "/chat/completions",
        {"model": model, "messages": messages, "tools": tool_defs, "temperature": 0},
        {"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
    )


def call_anthropic(messages, tool_defs):
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("Set ANTHROPIC_API_KEY for --provider anthropic.")
    model = os.environ.get("LLM_MODEL") or os.environ.get("ANTHROPIC_MODEL")
    if not model:
        raise SystemExit("Set LLM_MODEL (or ANTHROPIC_MODEL), e.g. claude-sonnet-4-5.")
    return _post_json(
        base_url + "/v1/messages",
        {
            "model": model,
            "max_tokens": 1024,
            "system": SYSTEM,
            "messages": messages,
            "tools": tool_defs,
        },
        {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )


def call_gemini(contents, tool_defs):
    base_url = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com").rstrip("/")
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY (or GOOGLE_API_KEY) for --provider gemini.")
    model = os.environ.get("LLM_MODEL") or os.environ.get("GEMINI_MODEL")
    if not model:
        raise SystemExit("Set LLM_MODEL (or GEMINI_MODEL), e.g. gemini-2.5-flash.")
    return _post_json(
        f"{base_url}/v1beta/models/{model}:generateContent",
        {
            "systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": contents,
            "tools": tool_defs,
            "generationConfig": {"temperature": 0},
        },
        {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
    )


def _format_args(args):
    if isinstance(args, str):
        return args.strip()
    return json.dumps(args, ensure_ascii=False)


def _run_tool_obj(tools, name, arguments):
    """Run one WikiVectors tool and return a dict (so bad model args can self-correct)."""
    try:
        return tools.call(name, arguments), False
    except ValueError as exc:
        return {"error": str(exc)}, True


def _run_tool(tools, name, arguments):
    """Run one WikiVectors tool; return (json_text, is_error) so bad model args can self-correct."""
    try:
        return tools.call_json(name, arguments), False
    except ValueError as exc:
        return json.dumps({"error": str(exc)}), True


def run_openai(question, tools, llm=call_openai, max_steps=6, err=sys.stderr, quiet=False):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    tool_defs = tools.openai_chat()
    for step in range(max_steps + 1):
        resp = llm(messages, tool_defs)
        msg = resp["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return (msg.get("content") or "").strip(), 0
        if step >= max_steps:
            print(f"Stopped after max steps ({max_steps}) without a final answer.", file=err)
            return "", 1
        messages.append(msg)
        for idx, tc in enumerate(tool_calls):
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments")
            if not quiet:
                print(f"[tool] {name}({_format_args(raw_args)})", file=err, flush=True)
            result_text, _ = _run_tool(tools, name, raw_args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id") or f"call_{step}_{idx}",
                "content": result_text,
            })
    return "", 1


def run_anthropic(question, tools, llm=call_anthropic, max_steps=6, err=sys.stderr, quiet=False):
    messages = [{"role": "user", "content": question}]
    tool_defs = tools.anthropic()
    for step in range(max_steps + 1):
        resp = llm(messages, tool_defs)
        blocks = resp.get("content") or []
        tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
        if not tool_uses:
            text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
            return text, 0
        if step >= max_steps:
            print(f"Stopped after max steps ({max_steps}) without a final answer.", file=err)
            return "", 1
        messages.append({"role": "assistant", "content": blocks})
        results = []
        for block in tool_uses:
            name = block.get("name", "")
            raw_input = block.get("input")
            if not quiet:
                print(f"[tool] {name}({_format_args(raw_input)})", file=err, flush=True)
            result_text, is_error = _run_tool(tools, name, raw_input)
            item = {
                "type": "tool_result",
                "tool_use_id": block["id"],
                "content": result_text,
            }
            if is_error:
                item["is_error"] = True
            results.append(item)
        messages.append({"role": "user", "content": results})
    return "", 1


def run_gemini(question, tools, llm=call_gemini, max_steps=6, err=sys.stderr, quiet=False):
    contents = [{"role": "user", "parts": [{"text": question}]}]
    tool_defs = tools.gemini()
    for step in range(max_steps + 1):
        resp = llm(contents, tool_defs)
        cand = (resp.get("candidates") or [{}])[0]
        content = cand.get("content") or {}
        parts = content.get("parts") or []
        fn_calls = [p["functionCall"] for p in parts if isinstance(p, dict) and p.get("functionCall")]
        if not fn_calls:
            text = "\n".join(
                p.get("text", "")
                for p in parts
                if isinstance(p, dict) and p.get("text") and not p.get("thought")
            ).strip()
            return text, 0
        if step >= max_steps:
            print(f"Stopped after max steps ({max_steps}) without a final answer.", file=err)
            return "", 1
        contents.append({"role": content.get("role") or "model", "parts": parts})
        response_parts = []
        for fc in fn_calls:
            name = fc.get("name", "")
            raw_args = fc.get("args") or {}
            if not quiet:
                print(f"[tool] {name}({_format_args(raw_args)})", file=err, flush=True)
            result_obj, _ = _run_tool_obj(tools, name, raw_args)
            fn_resp = {"name": name, "response": result_obj}
            if fc.get("id"):
                fn_resp["id"] = fc["id"]
            response_parts.append({"functionResponse": fn_resp})
        contents.append({"role": "user", "parts": response_parts})
    return "", 1


def parse_args(argv):
    provider = None
    only = None
    max_steps = 6
    quiet = False
    help_flag = False
    parts = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            help_flag = True
        elif a == "--provider":
            if i + 1 >= len(argv):
                return {"error": USAGE}
            provider = argv[i + 1]
            i += 1
        elif a.startswith("--provider="):
            provider = a.split("=", 1)[1]
        elif a == "--only":
            if i + 1 >= len(argv):
                return {"error": USAGE}
            only = [x.strip() for x in argv[i + 1].split(",") if x.strip()]
            i += 1
        elif a.startswith("--only="):
            only = [x.strip() for x in a.split("=", 1)[1].split(",") if x.strip()]
        elif a == "--max-steps":
            if i + 1 >= len(argv):
                return {"error": USAGE}
            try:
                max_steps = int(argv[i + 1])
            except ValueError:
                return {"error": USAGE}
            i += 1
        elif a.startswith("--max-steps="):
            try:
                max_steps = int(a.split("=", 1)[1])
            except ValueError:
                return {"error": USAGE}
        elif a in ("-q", "--quiet"):
            quiet = True
        elif a == "--":
            parts.extend(argv[i + 1:])
            break
        elif a.startswith("-"):
            return {"error": USAGE}
        else:
            parts.append(a)
        i += 1

    if provider is not None and provider not in ("openai", "anthropic", "gemini"):
        return {"error": USAGE}
    if max_steps < 1:
        return {"error": USAGE}
    return {
        "provider": provider,
        "only": only,
        "max_steps": max_steps,
        "quiet": quiet,
        "help": help_flag,
        "question": " ".join(parts).strip(),
    }


def main(argv, tools=None, llm=None, out=sys.stdout, err=sys.stderr):
    parsed = parse_args(argv)
    if "error" in parsed:
        print(parsed["error"], file=out)
        return 2
    if parsed["help"]:
        print(USAGE, file=out)
        return 0
    if not parsed["question"]:
        print(USAGE, file=out)
        return 2

    provider = parsed["provider"] or detect_provider()
    if tools is None:
        kwargs = {"limit": 3}
        if parsed["only"]:
            kwargs["only"] = parsed["only"]
        tools = WikiVectorsTools(**kwargs)  # reads WIKIVECTORS_KEY

    if provider == "anthropic":
        answer_text, code = run_anthropic(
            parsed["question"], tools, llm=llm or call_anthropic,
            max_steps=parsed["max_steps"], err=err, quiet=parsed["quiet"],
        )
    elif provider == "gemini":
        answer_text, code = run_gemini(
            parsed["question"], tools, llm=llm or call_gemini,
            max_steps=parsed["max_steps"], err=err, quiet=parsed["quiet"],
        )
    else:
        answer_text, code = run_openai(
            parsed["question"], tools, llm=llm or call_openai,
            max_steps=parsed["max_steps"], err=err, quiet=parsed["quiet"],
        )

    if answer_text:
        print(answer_text, file=out)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
