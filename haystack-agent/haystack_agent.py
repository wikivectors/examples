"""Haystack researcher agent and Pipeline retriever grounded in current English Wikipedia via wikivectors.haystack.

    pip install "wikivectors[haystack]>=0.27"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python haystack_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI:
    export OPENAI_API_KEY=sk-...
    python haystack_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Retriever-only Haystack Pipeline (no LLM needed):
    python haystack_agent.py --retrieve "Who won the 2026 FIFA World Cup?"
"""
import os
import sys

USAGE = 'Usage: python haystack_agent.py [--retrieve] [--only tool1,tool2] [--limit 3] "your question"'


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
            i += 2
        elif a in ("-h", "--help"):
            return None, None, None, None
        else:
            words.append(a)
            i += 1
    return retrieve, only, limit, words


def _load_openai_generator(cls=None):
    if cls is not None:
        return cls
    from haystack.components.generators.chat import OpenAIChatGenerator

    return OpenAIChatGenerator


def _load_secret_cls(cls=None):
    if cls is not None:
        return cls
    from haystack.utils import Secret

    return Secret


def build_generator(env=None, openai_cls=None, secret_cls=None):
    """Build a Haystack OpenAIChatGenerator from environment variables."""
    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()
    gen_cls = _load_openai_generator(openai_cls)
    sec_cls = _load_secret_cls(secret_cls)

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return gen_cls(
            model=model,
            api_base_url=base_url,
            api_key=sec_cls.from_token(api_key),
        )

    if e.get("OPENAI_API_KEY"):
        return gen_cls(
            model=model or "gpt-4o-mini",
            api_key=sec_cls.from_token(e["OPENAI_API_KEY"].strip()),
        )

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        api_key = (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "").strip()
        return gen_cls(
            model=model or "gemini-2.5-flash",
            api_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=sec_cls.from_token(api_key),
        )

    raise SystemExit(
        "Set OPENAI_API_KEY, GEMINI_API_KEY, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(tools, chat_generator):
    """Create a Haystack Agent backed by WikiVectors Tool objects."""
    from haystack.components.agents import Agent

    return Agent(
        chat_generator=chat_generator,
        system_prompt=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        tools=tools,
    )


def run_retrieve(question, limit=3, make_retriever=None, make_pipeline=None):
    """Run a Haystack Pipeline with WikiVectorsRetriever and return the Document list."""
    if make_retriever is None:
        from wikivectors.haystack import WikiVectorsRetriever as make_retriever  # noqa: N813
    if make_pipeline is None:
        from haystack import Pipeline as make_pipeline  # noqa: N813

    pipe = make_pipeline()
    pipe.add_component("retriever", make_retriever(top_k=limit))
    out = pipe.run({"retriever": {"query": question}})
    return out["retriever"]["documents"]


def run_agent(agent_obj, question, make_user_message=None):
    """Run the Haystack Agent with a single user message and return the reply text."""
    if make_user_message is None:
        from haystack.dataclasses import ChatMessage

        make_user_message = ChatMessage.from_user
    res = agent_obj.run(messages=[make_user_message(question)])
    last = res.get("last_message") if isinstance(res, dict) else res
    return getattr(last, "text", None) or str(last)


def main(
    argv=None,
    out=None,
    make_tools=None,
    make_generator=None,
    make_agent=None,
    runner=None,
    retriever_runner=None,
):
    argv = sys.argv if argv is None else argv
    out = sys.stdout if out is None else out
    retrieve, only, limit, words = parse_args(argv)
    if words is None:
        print(USAGE, file=out)
        return 0
    if not words:
        print(USAGE, file=out)
        return 2
    question = " ".join(words)

    if retrieve:
        fn = run_retrieve if retriever_runner is None else retriever_runner
        docs = fn(question, limit=limit)
        for i, doc in enumerate(docs, 1):
            meta = getattr(doc, "meta", {}) or {}
            title = meta.get("title", "")
            section = meta.get("section", "")
            heading = f"{title} — {section}" if section else title
            link = meta.get("permalink") or meta.get("url") or ""
            print(f"[{i}] {heading}", file=out)
            if link:
                print(f"    {link}", file=out)
            print(f"    {getattr(doc, 'content', '')}\n", file=out)
        if docs:
            print("Source: English Wikipedia, CC BY-SA 4.0.", file=out)
        return 0

    if make_tools is None:
        from wikivectors.haystack import wikivectors_tools as make_tools  # noqa: N813
    if make_generator is None:
        make_generator = build_generator
    if make_agent is None:
        make_agent = build_agent
    if runner is None:
        runner = run_agent

    tools = make_tools(limit=limit, only=only)
    gen = make_generator()
    agent_obj = make_agent(tools, gen)
    text = runner(agent_obj, question)
    print(str(text).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
