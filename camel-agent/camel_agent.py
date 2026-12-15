"""CAMEL-AI researcher agent grounded in current English Wikipedia via wikivectors.camel.

    pip install "wikivectors[camel]>=0.32"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama or LM Studio (no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python camel_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI:
    export OPENAI_API_KEY=sk-...
    python camel_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Anthropic or Gemini:
    export ANTHROPIC_API_KEY=sk-ant-...
    python camel_agent.py "Who won the 2026 FIFA World Cup?"
"""
import os
import sys

USAGE = 'Usage: python camel_agent.py [--only tool1,tool2] [--limit 3] "your question"'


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


def _load_model_factory(factory=None):
    if factory is not None:
        return factory
    from camel.models import ModelFactory

    return ModelFactory.create


def build_model(env=None, model_factory=None):
    """Build a CAMEL-AI model backend from environment variables (Ollama/OpenAI-compatible, OpenAI, Anthropic, Gemini)."""
    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        create = _load_model_factory(model_factory)
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return create(
            model_platform="openai-compatible-model",
            model_type=model,
            url=base_url,
            api_key=api_key,
        )

    if e.get("OPENAI_API_KEY"):
        create = _load_model_factory(model_factory)
        return create(
            model_platform="openai",
            model_type=model or "gpt-4o-mini",
            api_key=e["OPENAI_API_KEY"].strip(),
        )

    if e.get("ANTHROPIC_API_KEY"):
        create = _load_model_factory(model_factory)
        return create(
            model_platform="anthropic",
            model_type=model or "claude-sonnet-4-0",
            api_key=e["ANTHROPIC_API_KEY"].strip(),
        )

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        create = _load_model_factory(model_factory)
        api_key = (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "").strip()
        return create(
            model_platform="gemini",
            model_type=model or "gemini-2.5-flash",
            api_key=api_key,
        )

    raise SystemExit(
        "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(tools, model):
    """Create a CAMEL-AI ChatAgent backed by WikiVectors FunctionTool objects."""
    from camel.agents import ChatAgent

    return ChatAgent(
        system_message=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        model=model,
        tools=tools,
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
        from wikivectors.camel import wikivectors_toolkit as make_toolkit  # noqa: N813
    if make_model is None:
        make_model = build_model
    if make_agent is None:
        make_agent = build_agent

    toolkit = make_toolkit(limit=limit, only=only)
    model = make_model()
    agent = make_agent(toolkit.get_tools(), model)
    response = agent.step(question)
    msgs = getattr(response, "msgs", None) or []
    content = getattr(msgs[0], "content", "") if msgs else str(response)
    print(content, file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
