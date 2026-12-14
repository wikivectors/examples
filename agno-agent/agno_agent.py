"""Agno researcher agent grounded in current English Wikipedia via wikivectors.agno.

    pip install "wikivectors[agno]>=0.24" openai
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python agno_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI (pip install openai):
    export OPENAI_API_KEY=sk-...
    python agno_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Anthropic (pip install anthropic) or Gemini (pip install google-genai):
    export ANTHROPIC_API_KEY=sk-ant-...
    python agno_agent.py "Who won the 2026 FIFA World Cup?"
"""
import os
import sys

USAGE = 'Usage: python agno_agent.py [--only tool1,tool2] [--limit 3] "your question"'


def parse_args(argv):
    only = None
    limit = 3
    words = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--only" and i + 1 < len(argv):
            only = [s.strip() for s in argv[i + 1].split(",") if s.strip()]
            i += 2
        elif a == "--limit" and i + 1 < len(argv):
            try:
                limit = int(argv[i + 1])
            except ValueError:
                raise SystemExit("--limit must be a whole number (1 to 10).")
            i += 2
        elif a in ("-h", "--help"):
            return None, None, None
        else:
            words.append(a)
            i += 1
    return only, limit, words


def _load_openai_like_model(cls=None):
    if cls is not None:
        return cls
    try:
        from agno.models.openai import OpenAILike
    except ImportError as exc:
        raise SystemExit("Install the OpenAI client for Ollama / OpenAI-compatible endpoints: pip install openai") from exc
    return OpenAILike


def _load_openai_model(cls=None):
    if cls is not None:
        return cls
    try:
        from agno.models.openai import OpenAIChat
    except ImportError as exc:
        raise SystemExit("Install the OpenAI client: pip install openai") from exc
    return OpenAIChat


def _load_anthropic_model(cls=None):
    if cls is not None:
        return cls
    try:
        from agno.models.anthropic import Claude
    except ImportError as exc:
        raise SystemExit("Install the Anthropic client: pip install anthropic") from exc
    return Claude


def _load_gemini_model(cls=None):
    if cls is not None:
        return cls
    try:
        from agno.models.google import Gemini
    except ImportError as exc:
        raise SystemExit("Install the Google GenAI client: pip install google-genai") from exc
    return Gemini


def build_model(env=None, openai_like_cls=None, openai_cls=None, anthropic_cls=None, gemini_cls=None):
    """Build an Agno model from environment variables (Ollama/OpenAI-compatible, OpenAI, Anthropic, Gemini)."""
    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        cls = _load_openai_like_model(openai_like_cls)
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return cls(id=model, base_url=base_url, api_key=api_key)

    if e.get("OPENAI_API_KEY"):
        cls = _load_openai_model(openai_cls)
        return cls(id=model or "gpt-4o-mini", api_key=e["OPENAI_API_KEY"].strip())

    if e.get("ANTHROPIC_API_KEY"):
        cls = _load_anthropic_model(anthropic_cls)
        return cls(id=model or "claude-sonnet-4-0", api_key=e["ANTHROPIC_API_KEY"].strip())

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        cls = _load_gemini_model(gemini_cls)
        api_key = (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "").strip()
        return cls(id=model or "gemini-2.5-flash", api_key=api_key)

    raise SystemExit(
        "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(toolkit, model):
    """Create an Agno Agent backed by WikiVectorsTools."""
    from agno.agent import Agent

    return Agent(
        model=model,
        instructions=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        tools=[toolkit],
        markdown=False,
    )


def main(argv=None, out=None, make_toolkit=None, make_model=None, make_agent=None):
    argv = sys.argv if argv is None else argv
    out = sys.stdout if out is None else out
    only, limit, words = parse_args(argv)
    if words is None:
        print(USAGE, file=out)
        return 0
    if not words:
        print(USAGE, file=out)
        return 2
    question = " ".join(words)

    if make_toolkit is None:
        from wikivectors.agno import wikivectors_toolkit as make_toolkit  # noqa: N813
    if make_model is None:
        make_model = build_model
    if make_agent is None:
        make_agent = build_agent

    toolkit = make_toolkit(limit=limit, only=only)
    model = make_model()
    agent_obj = make_agent(toolkit, model)
    result = agent_obj.run(question)
    content = getattr(result, "content", result)
    print(str(content).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
