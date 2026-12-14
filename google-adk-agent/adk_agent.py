"""Google ADK agent grounded in current English Wikipedia via wikivectors.google_adk.

    pip install "wikivectors[google-adk]>=0.22"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Gemini (built into google-adk, no extra package needed):
    export GEMINI_API_KEY=...
    python adk_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # Local model in Ollama (pip install litellm; no Gemini/OpenAI key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python adk_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI or Anthropic via LiteLLM (pip install litellm):
    export OPENAI_API_KEY=sk-...
    python adk_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."
"""
import asyncio
import os
import sys

USAGE = 'Usage: python adk_agent.py [--only tool1,tool2] [--limit 3] "your question"'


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


def _load_litellm(litellm_cls=None):
    if litellm_cls is not None:
        return litellm_cls
    try:
        from google.adk.models.lite_llm import LiteLlm
    except ImportError as exc:
        raise SystemExit("Install litellm to use Ollama, OpenAI, or Anthropic with Google ADK: pip install litellm") from exc
    return LiteLlm


def build_model(env=None, litellm_cls=None):
    """Build a Google ADK model from environment variables (Gemini, Ollama/OpenAI-compatible, OpenAI, Anthropic)."""
    e = os.environ if env is None else env
    explicit = (e.get("ADK_MODEL") or "").strip()
    if explicit:
        return explicit

    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        cls = _load_litellm(litellm_cls)
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        model_name = model if "/" in model else f"openai/{model}"
        return cls(model=model_name, api_base=base_url, api_key=api_key)

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        return model or "gemini-2.5-flash"
    if e.get("OPENAI_API_KEY"):
        cls = _load_litellm(litellm_cls)
        return cls(model=f"openai/{model or 'gpt-4o-mini'}")
    if e.get("ANTHROPIC_API_KEY"):
        cls = _load_litellm(litellm_cls)
        return cls(model=f"anthropic/{model or 'claude-sonnet-4-0'}")

    raise SystemExit(
        "Set GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, ADK_MODEL, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(toolset, model):
    """Create a Google ADK LlmAgent backed by WikiVectorsToolset."""
    from google.adk.agents import LlmAgent

    return LlmAgent(
        name="wikipedia_researcher",
        model=model,
        description="Answers factual questions grounded in current English Wikipedia.",
        instruction=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        tools=[toolset],
    )


async def _run_agent_async(agent_obj, question):
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    runner = InMemoryRunner(agent=agent_obj, app_name="wikivectors_example")
    try:
        session = await runner.session_service.create_session(
            app_name="wikivectors_example",
            user_id="user",
        )
        final_text = ""
        async for event in runner.run_async(
            user_id="user",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part.from_text(text=question)]),
        ):
            if event.is_final_response() and event.content and event.content.parts:
                final_text = "".join(p.text or "" for p in event.content.parts)
        return final_text
    finally:
        await runner.close()


def run_agent(agent_obj, question):
    return asyncio.run(_run_agent_async(agent_obj, question))


def main(argv=None, out=None, make_toolset=None, make_model=None, make_agent=None, runner=None):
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
        from wikivectors.google_adk import wikivectors_toolset as make_toolset  # noqa: N813
    if make_model is None:
        make_model = build_model
    if make_agent is None:
        make_agent = build_agent
    if runner is None:
        runner = run_agent

    toolset = make_toolset(limit=limit, only=only)
    model = make_model()
    agent_obj = make_agent(toolset, model)
    result = runner(agent_obj, question)
    print(str(result).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
