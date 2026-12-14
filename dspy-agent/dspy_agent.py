"""DSPy researcher agent (dspy.ReAct) and WikiVectorsRM retriever grounded in current English Wikipedia.

    pip install "wikivectors[dspy]>=0.28"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python dspy_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI:
    export OPENAI_API_KEY=sk-...
    python dspy_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Retriever-only mode using WikiVectorsRM (no LLM needed):
    python dspy_agent.py --retrieve "Who won the 2026 FIFA World Cup?"
"""
import os
import sys

USAGE = 'Usage: python dspy_agent.py [--retrieve] [--only tool1,tool2] [--limit 3] "your question"'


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


def _load_lm_cls(cls=None):
    if cls is not None:
        return cls
    import dspy

    return dspy.LM


def _prefixed(provider, model):
    return model if "/" in model else f"{provider}/{model}"


def build_lm(env=None, lm_cls=None):
    """Build a DSPy LM from environment variables (Ollama/LM Studio, OpenAI, Anthropic, or Gemini)."""
    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()
    cls = _load_lm_cls(lm_cls)

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return cls(_prefixed("openai", model), api_base=base_url, api_key=api_key)

    if e.get("OPENAI_API_KEY"):
        return cls(_prefixed("openai", model or "gpt-4o-mini"), api_key=e["OPENAI_API_KEY"].strip())

    if e.get("ANTHROPIC_API_KEY"):
        return cls(_prefixed("anthropic", model or "claude-sonnet-4-5"), api_key=e["ANTHROPIC_API_KEY"].strip())

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        api_key = (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "").strip()
        return cls(_prefixed("gemini", model or "gemini-2.5-flash"), api_key=api_key)

    raise SystemExit(
        "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_react(tools, max_iters=6):
    """Create a DSPy ReAct module backed by WikiVectors Tool objects."""
    import dspy

    class WikipediaAnswer(dspy.Signature):
        """Always verify facts with your Wikipedia tools before answering. Do not rely on memory (your training data may be out of date). Include the exact Wikipedia permalink (or url) returned by the tools, credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."""

        question: str = dspy.InputField()
        answer: str = dspy.OutputField()

    return dspy.ReAct(WikipediaAnswer, tools=tools, max_iters=max_iters)


def run_retrieve(question, limit=3, make_rm=None):
    """Run WikiVectorsRM and return the retrieved passage objects."""
    if make_rm is None:
        from wikivectors.dspy import WikiVectorsRM as make_rm  # noqa: N813

    rm = make_rm(k=limit)
    return rm(question)


def run_agent(react_obj, lm, question):
    """Run the DSPy ReAct agent inside dspy.context(lm=lm) and return the answer text."""
    import dspy

    with dspy.context(lm=lm):
        res = react_obj(question=question)
    return getattr(res, "answer", None) or str(res)


def main(
    argv=None,
    out=None,
    make_tools=None,
    make_lm=None,
    make_react=None,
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
        hits = fn(question, limit=limit)
        for i, hit in enumerate(hits, 1):
            title = hit.get("title", "") if isinstance(hit, dict) else getattr(hit, "title", "")
            section = hit.get("section", "") if isinstance(hit, dict) else getattr(hit, "section", "")
            heading = f"{title} — {section}" if title and section else title
            link = (
                hit.get("permalink") or hit.get("url") or ""
                if isinstance(hit, dict)
                else getattr(hit, "permalink", "") or getattr(hit, "url", "")
            )
            text = (
                hit.get("text") or hit.get("long_text") or ""
                if isinstance(hit, dict)
                else getattr(hit, "text", "") or getattr(hit, "long_text", "")
            )
            print(f"[{i}] {heading}", file=out)
            if link:
                print(f"    {link}", file=out)
            print(f"    {text}\n", file=out)
        if hits:
            print("Source: English Wikipedia, CC BY-SA 4.0.", file=out)
        return 0

    if make_tools is None:
        from wikivectors.dspy import wikivectors_tools as make_tools  # noqa: N813
    if make_lm is None:
        make_lm = build_lm
    if make_react is None:
        make_react = build_react
    if runner is None:
        runner = run_agent

    tools = make_tools(limit=limit, only=only)
    lm = make_lm()
    react_obj = make_react(tools)
    text = runner(react_obj, lm, question)
    print(str(text).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
