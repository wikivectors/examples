"""Pydantic AI agent grounded in current English Wikipedia via wikivectors.pydantic_ai.

    pip install "wikivectors[pydantic-ai]>=0.21" openai
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no OpenAI key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python pydantic_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI (or set ANTHROPIC_API_KEY / GEMINI_API_KEY / PYDANTIC_AI_MODEL):
    export OPENAI_API_KEY=sk-...
    python pydantic_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
"""
import os
import sys

USAGE = 'Usage: python pydantic_agent.py [--only tool1,tool2] [--limit 3] "your question"'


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


def build_model(env=None, model_cls=None, provider_cls=None):
    """Build a Pydantic AI model from environment variables (Ollama/OpenAI-compatible, OpenAI, Anthropic, Gemini)."""
    e = os.environ if env is None else env
    explicit = (e.get("PYDANTIC_AI_MODEL") or "").strip()
    if explicit:
        return explicit

    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        if model_cls is None:
            from pydantic_ai.models.openai import OpenAIChatModel as model_cls  # noqa: N813
        if provider_cls is None:
            from pydantic_ai.providers.openai import OpenAIProvider as provider_cls  # noqa: N813
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return model_cls(model, provider=provider_cls(base_url=base_url, api_key=api_key))

    if e.get("OPENAI_API_KEY"):
        return f"openai:{model or 'gpt-4o-mini'}"
    if e.get("ANTHROPIC_API_KEY"):
        return f"anthropic:{model or 'claude-sonnet-4-0'}"
    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        return f"google-gla:{model or 'gemini-2.5-flash'}"

    raise SystemExit(
        "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, PYDANTIC_AI_MODEL, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(toolset, model):
    """Create a Pydantic AI Agent backed by WikiVectors FunctionToolset."""
    from pydantic_ai import Agent

    return Agent(
        model,
        instructions=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        toolsets=[toolset],
    )


def main(argv=None, out=None, make_toolset=None, make_model=None, make_agent=None):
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

    if make_toolset is None:
        from wikivectors.pydantic_ai import wikivectors_toolset as make_toolset  # noqa: N813
    if make_model is None:
        make_model = build_model
    if make_agent is None:
        make_agent = build_agent

    toolset = make_toolset(limit=limit, only=only)
    model = make_model()
    agent_obj = make_agent(toolset, model)
    result = agent_obj.run_sync(question)
    print(str(result.output).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
