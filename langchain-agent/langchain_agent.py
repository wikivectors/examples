"""LangChain researcher agent and WikiVectorsRetriever grounded in current English Wikipedia via wikivectors.langchain.

    pip install "wikivectors[langchain]>=0.15" langchain-openai
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python langchain_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI or Gemini:
    export OPENAI_API_KEY=sk-...          # or GEMINI_API_KEY=...
    python langchain_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Retriever-only mode (no LLM needed):
    python langchain_agent.py --retrieve --limit 3 "Who won the 2026 FIFA World Cup?"
"""
import json
import os
import sys

USAGE = 'Usage: python langchain_agent.py [--retrieve] [--only tool1,tool2] [--limit 3] "your question"'
SYSTEM_PROMPT = (
    "Always verify facts with your Wikipedia tools before answering. "
    "Do not rely on memory (your training data may be out of date). "
    "Include the exact Wikipedia permalink (or url) returned by the tools, "
    "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
)
MAX_STEPS = 6


def _unquote(val):
    if len(val) >= 2 and val[0] in ('"', "'") and val[-1] == val[0]:
        return val[1:-1].strip()
    return val


def _clean_api_key(raw):
    if not isinstance(raw, str):
        return ""
    val = _unquote(raw.strip())
    if val[:7].lower() == "bearer ":
        val = _unquote(val[7:].strip())
    return val


def resolve_api_key(env=None):
    """Resolve WikiVectors API key from WIKIVECTORS_KEY (primary) or WIKIVECTORS_API_KEY (fallback)."""
    e = os.environ if env is None else env
    return _clean_api_key(e.get("WIKIVECTORS_KEY")) or _clean_api_key(e.get("WIKIVECTORS_API_KEY"))


def parse_args(argv):
    retrieve = False
    only = None
    limit = 3
    words = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--retrieve":
            retrieve = True
            i += 1
        elif a == "--only" and i + 1 < len(argv):
            only = [s.strip() for s in argv[i + 1].split(",") if s.strip()]
            i += 2
        elif a == "--limit" and i + 1 < len(argv):
            try:
                limit = int(argv[i + 1])
            except ValueError:
                raise SystemExit("--limit must be a whole number (1 to 10).")
            if limit < 1 or limit > 10:
                raise SystemExit("--limit must be a whole number (1 to 10).")
            i += 2
        elif a in ("-h", "--help"):
            return False, None, 3, None
        else:
            words.append(a)
            i += 1
    return retrieve, only, limit, words


def _load_chat_openai(cls=None):
    if cls is not None:
        return cls
    from langchain_openai import ChatOpenAI

    return ChatOpenAI


def build_model(env=None, chat_cls=None):
    """Build a LangChain ChatOpenAI client from environment variables."""
    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()
    cls = _load_chat_openai(chat_cls)

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return cls(model=model, base_url=base_url, api_key=api_key)

    if e.get("OPENAI_API_KEY"):
        return cls(model=model or "gpt-4o-mini", api_key=e["OPENAI_API_KEY"].strip())

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        api_key = (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "").strip()
        return cls(
            model=model or "gemini-2.5-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=api_key,
        )

    raise SystemExit(
        "Set OPENAI_API_KEY, GEMINI_API_KEY, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def _load_message_classes(msg_classes=None):
    if msg_classes is not None:
        return msg_classes
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    return SystemMessage, HumanMessage, ToolMessage


def _text_content(content):
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def run_retrieve(question, limit=3, api_key=None, make_retriever=None):
    """Run WikiVectorsRetriever and return the LangChain Document list."""
    if make_retriever is None:
        from wikivectors.langchain import WikiVectorsRetriever as make_retriever  # noqa: N813
    kwargs = {"k": limit}
    if api_key:
        kwargs["api_key"] = api_key
    return make_retriever(**kwargs).invoke(question)


def run_agent(question, tools, model, msg_classes=None, max_steps=MAX_STEPS):
    """Run a bounded LangChain tool-calling loop and return the final answer text."""
    SystemMessage, HumanMessage, ToolMessage = _load_message_classes(msg_classes)
    by_name = {t.name: t for t in tools}
    bound = model.bind_tools(tools)
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]

    for _ in range(max_steps):
        reply = bound.invoke(messages)
        messages.append(reply)
        calls = getattr(reply, "tool_calls", None) or []
        if not calls:
            return _text_content(getattr(reply, "content", ""))
        for call in calls:
            name = call.get("name", "") if isinstance(call, dict) else getattr(call, "name", "")
            args = call.get("args", {}) if isinstance(call, dict) else getattr(call, "args", {})
            call_id = call.get("id", "") if isinstance(call, dict) else getattr(call, "id", "")
            tool = by_name.get(name)
            if tool is None:
                payload = json.dumps({"error": f"unknown tool: {name}"})
            else:
                res = tool.invoke(args)
                payload = res if isinstance(res, str) else json.dumps(res)
            messages.append(ToolMessage(payload, tool_call_id=call_id))

    return _text_content(getattr(messages[-1], "content", "")) or "Reached maximum tool steps without a final answer."


def main(
    argv=None,
    out=None,
    env=None,
    make_retriever=None,
    make_tools=None,
    make_model=None,
    msg_classes=None,
):
    argv = sys.argv if argv is None else argv
    out = sys.stdout if out is None else out
    e = os.environ if env is None else env
    retrieve, only, limit, words = parse_args(argv)
    if words is None:
        print(USAGE, file=out, flush=True)
        return 0
    if not words:
        print(USAGE, file=out, flush=True)
        return 2

    question = " ".join(words)
    api_key = resolve_api_key(e)

    if retrieve:
        docs = run_retrieve(question, limit=limit, api_key=api_key, make_retriever=make_retriever)
        for i, doc in enumerate(docs, 1):
            meta = getattr(doc, "metadata", {}) or {}
            title = meta.get("title", "")
            section = meta.get("section", "")
            heading = f"{title} — {section}" if section else title
            link = meta.get("permalink") or meta.get("url") or ""
            print(f"[{i}] {heading}", file=out, flush=True)
            if link:
                print(f"    {link}", file=out, flush=True)
            print(f"    {getattr(doc, 'page_content', '')}\n", file=out, flush=True)
        if docs:
            print("Source: English Wikipedia, CC BY-SA 4.0.", file=out, flush=True)
        return 0

    if make_tools is None:
        from wikivectors.langchain import wikivectors_tools as make_tools  # noqa: N813
    if make_model is None:
        make_model = lambda env_map=e: build_model(env_map)  # noqa: E731

    tool_kwargs = {"limit": limit, "only": only}
    if api_key:
        tool_kwargs["api_key"] = api_key
    tools = make_tools(**tool_kwargs)
    model = make_model(e)
    text = run_agent(question, tools, model, msg_classes=msg_classes)
    print(text, file=out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
