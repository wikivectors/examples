"""Hugging Face smolagents agent grounded in current English Wikipedia via wikivectors.smolagents.

    pip install "wikivectors[smolagents]>=0.20" openai
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no OpenAI key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python smol_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI:
    export OPENAI_API_KEY=sk-...
    python smol_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Use CodeAgent instead of ToolCallingAgent:
    python smol_agent.py --code "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."
"""
import os
import sys

USAGE = 'Usage: python smol_agent.py [--code] [--only tool1,tool2] [--limit 3] "your question"'


def parse_args(argv):
    use_code = False
    only = None
    limit = 3
    words = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--code":
            use_code = True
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
            return False, None, None, None
        else:
            words.append(a)
            i += 1
    return use_code, only, limit, words


def build_model(env=None, model_cls=None):
    """Build a smolagents OpenAIModel from environment variables (OpenAI, Ollama, Groq, OpenRouter)."""
    if model_cls is None:
        from smolagents import OpenAIModel as model_cls  # noqa: N813

    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return model_cls(model_id=model, api_base=base_url, api_key=api_key)

    if e.get("OPENAI_API_KEY"):
        return model_cls(model_id=model or "gpt-4o-mini", api_key=e["OPENAI_API_KEY"].strip())

    raise SystemExit(
        "Set OPENAI_API_KEY, or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(tools, model, use_code=False):
    """Create a smolagents ToolCallingAgent (default) or CodeAgent with WikiVectors tools."""
    from smolagents import CodeAgent, ToolCallingAgent

    cls = CodeAgent if use_code else ToolCallingAgent
    return cls(
        tools=tools,
        model=model,
        max_steps=6,
        instructions=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
    )


def main(argv=None, out=None, make_tools=None, make_model=None, make_agent=None):
    argv = sys.argv if argv is None else argv
    out = sys.stdout if out is None else out
    use_code, only, limit, words = parse_args(argv)
    if words is None:
        print(USAGE, file=out)
        return 0
    if not words:
        print(USAGE, file=out)
        return 2
    question = " ".join(words)

    if make_tools is None:
        from wikivectors.smolagents import wikivectors_tools as make_tools  # noqa: N813
    if make_model is None:
        make_model = build_model
    if make_agent is None:
        make_agent = build_agent

    tools = make_tools(limit=limit, only=only)
    model = make_model()
    agent_obj = make_agent(tools, model, use_code=use_code)
    result = agent_obj.run(question)
    print(str(result).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
