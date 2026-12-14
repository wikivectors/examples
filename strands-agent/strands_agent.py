"""AWS Strands Agents researcher grounded in current English Wikipedia via wikivectors.strands.

    pip install "wikivectors[strands]>=0.23"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Amazon Bedrock (built into strands-agents, uses your AWS credentials):
    export AWS_REGION=us-east-1
    python strands_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # Local model in Ollama (pip install "strands-agents[openai]"; no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python strands_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI (pip install "strands-agents[openai]"):
    export OPENAI_API_KEY=sk-...
    python strands_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Anthropic (pip install "strands-agents[anthropic]") or Gemini (pip install "strands-agents[gemini]"):
    export ANTHROPIC_API_KEY=sk-ant-...
    python strands_agent.py "Who won the 2026 FIFA World Cup?"
"""
import os
import sys

USAGE = 'Usage: python strands_agent.py [--only tool1,tool2] [--limit 3] "your question"'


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


def _load_openai_model(cls=None):
    if cls is not None:
        return cls
    try:
        from strands.models.openai import OpenAIModel
    except ImportError as exc:
        raise SystemExit('Install the OpenAI extra for OpenAI or Ollama models: pip install "strands-agents[openai]"') from exc
    return OpenAIModel


def _load_anthropic_model(cls=None):
    if cls is not None:
        return cls
    try:
        from strands.models.anthropic import AnthropicModel
    except ImportError as exc:
        raise SystemExit('Install the Anthropic extra: pip install "strands-agents[anthropic]"') from exc
    return AnthropicModel


def _load_gemini_model(cls=None):
    if cls is not None:
        return cls
    try:
        from strands.models.gemini import GeminiModel
    except ImportError as exc:
        raise SystemExit('Install the Gemini extra: pip install "strands-agents[gemini]"') from exc
    return GeminiModel


def _load_bedrock_model(cls=None):
    if cls is not None:
        return cls
    from strands.models import BedrockModel

    return BedrockModel


def build_model(env=None, openai_cls=None, anthropic_cls=None, gemini_cls=None, bedrock_cls=None):
    """Build a Strands model from environment variables (Ollama/OpenAI-compatible, Bedrock, OpenAI, Anthropic, Gemini)."""
    e = os.environ if env is None else env
    explicit_bedrock = (e.get("STRANDS_MODEL") or e.get("BEDROCK_MODEL_ID") or "").strip()
    if explicit_bedrock:
        cls = _load_bedrock_model(bedrock_cls)
        return cls(model_id=explicit_bedrock)

    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        cls = _load_openai_model(openai_cls)
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return cls(client_args={"base_url": base_url, "api_key": api_key}, model_id=model)

    if e.get("OPENAI_API_KEY"):
        cls = _load_openai_model(openai_cls)
        return cls(client_args={"api_key": e["OPENAI_API_KEY"].strip()}, model_id=model or "gpt-4o-mini")

    if e.get("ANTHROPIC_API_KEY"):
        cls = _load_anthropic_model(anthropic_cls)
        return cls(
            client_args={"api_key": e["ANTHROPIC_API_KEY"].strip()},
            model_id=model or "claude-sonnet-4-0",
            max_tokens=1024,
        )

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        cls = _load_gemini_model(gemini_cls)
        api_key = (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "").strip()
        return cls(client_args={"api_key": api_key}, model_id=model or "gemini-2.5-flash")

    if any(e.get(k) for k in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_ACCESS_KEY_ID", "AWS_PROFILE")):
        cls = _load_bedrock_model(bedrock_cls)
        return cls(model_id=model) if model else cls()

    raise SystemExit(
        "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, AWS_REGION / STRANDS_MODEL (Bedrock), "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(provider, model):
    """Create a Strands Agent backed by WikiVectorsToolProvider."""
    from strands import Agent

    return Agent(
        model=model,
        system_prompt=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        tools=[provider],
        callback_handler=None,
    )


def main(argv=None, out=None, make_provider=None, make_model=None, make_agent=None):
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

    if make_provider is None:
        from wikivectors.strands import wikivectors_tool_provider as make_provider  # noqa: N813
    if make_model is None:
        make_model = build_model
    if make_agent is None:
        make_agent = build_agent

    provider = make_provider(limit=limit, only=only)
    model = make_model()
    agent_obj = make_agent(provider, model)
    result = agent_obj(question)
    print(str(result).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
