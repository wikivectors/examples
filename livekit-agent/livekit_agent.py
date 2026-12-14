"""LiveKit Agents researcher grounded in current English Wikipedia via wikivectors.livekit.

    pip install "wikivectors[livekit]>=0.29" livekit-plugins-openai
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python livekit_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI (pip install livekit-plugins-openai):
    export OPENAI_API_KEY=sk-...
    python livekit_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Anthropic (pip install livekit-plugins-anthropic):
    export ANTHROPIC_API_KEY=sk-ant-...
    python livekit_agent.py "Who won the 2026 FIFA World Cup?"

    # Google Gemini (pip install livekit-plugins-google):
    export GEMINI_API_KEY=...
    python livekit_agent.py "Who won the 2026 FIFA World Cup?"

    # Pass --toolset to attach WikiVectorsToolset instead of a raw list of tools:
    python livekit_agent.py --toolset "Who won the 2026 FIFA World Cup?"
"""
import asyncio
import os
import sys

USAGE = 'Usage: python livekit_agent.py [--only tool1,tool2] [--limit 3] [--toolset] "your question"'


def parse_args(argv):
    only = None
    limit = 3
    use_toolset = False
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
        elif a == "--toolset":
            use_toolset = True
            i += 1
        elif a in ("-h", "--help"):
            return None, None, False, None
        else:
            words.append(a)
            i += 1
    return only, limit, use_toolset, words


def _load_openai_llm(cls=None):
    if cls is not None:
        return cls
    try:
        from livekit.plugins.openai import LLM as OpenAILLM
    except ImportError as exc:
        raise SystemExit(
            "Install the LiveKit OpenAI plugin: pip install livekit-plugins-openai"
        ) from exc
    return OpenAILLM


def _load_anthropic_llm(cls=None):
    if cls is not None:
        return cls
    try:
        from livekit.plugins.anthropic import LLM as AnthropicLLM
    except ImportError as exc:
        raise SystemExit(
            "Install the LiveKit Anthropic plugin: pip install livekit-plugins-anthropic"
        ) from exc
    return AnthropicLLM


def _load_google_llm(cls=None):
    if cls is not None:
        return cls
    try:
        from livekit.plugins.google import LLM as GoogleLLM
    except ImportError as exc:
        raise SystemExit(
            "Install the LiveKit Google plugin: pip install livekit-plugins-google"
        ) from exc
    return GoogleLLM


def build_llm(env=None, openai_cls=None, anthropic_cls=None, google_cls=None):
    """Build a LiveKit Agents LLM plugin from environment variables."""
    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        cls = _load_openai_llm(openai_cls)
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return cls(model=model, base_url=base_url, api_key=api_key)

    if e.get("OPENAI_API_KEY"):
        cls = _load_openai_llm(openai_cls)
        return cls(model=model or "gpt-4o-mini", api_key=e["OPENAI_API_KEY"].strip())

    if e.get("ANTHROPIC_API_KEY"):
        cls = _load_anthropic_llm(anthropic_cls)
        return cls(model=model or "claude-sonnet-4-0", api_key=e["ANTHROPIC_API_KEY"].strip())

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        cls = _load_google_llm(google_cls)
        api_key = (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "").strip()
        return cls(model=model or "gemini-2.5-flash", api_key=api_key)

    raise SystemExit(
        "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(tools):
    """Create a LiveKit Agent backed by WikiVectors tools or WikiVectorsToolset."""
    try:
        from livekit.agents import Agent
    except ImportError as exc:
        raise SystemExit('Install livekit-agents: pip install "wikivectors[livekit]"') from exc

    return Agent(
        instructions=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        tools=tools,
    )


async def run_question(agent_obj, llm_obj, question):
    """Run one text turn through LiveKit AgentSession and return the assistant reply."""
    from livekit.agents import AgentSession

    async with AgentSession(llm=llm_obj) as session:
        await session.start(agent_obj)
        result = await session.run(user_input=question)

    messages = []
    for ev in result.events:
        item = getattr(ev, "item", None)
        if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "assistant":
            content = getattr(item, "content", "")
            if isinstance(content, list):
                messages.append("".join(str(part) for part in content))
            else:
                messages.append(str(content))
    return "\n".join(m.strip() for m in messages if m and m.strip())


def main(
    argv=None,
    out=None,
    make_tools=None,
    make_toolset=None,
    make_llm=None,
    make_agent=None,
    runner=None,
):
    argv = sys.argv if argv is None else argv
    out = sys.stdout if out is None else out
    only, limit, use_toolset, words = parse_args(argv)
    if words is None:
        print(USAGE, file=out)
        return 0
    if not words:
        print(USAGE, file=out)
        return 2
    question = " ".join(words)

    if use_toolset:
        if make_toolset is None:
            from wikivectors.livekit import wikivectors_toolset as make_toolset  # noqa: N813
        tools = [make_toolset(limit=limit, only=only)]
    else:
        if make_tools is None:
            from wikivectors.livekit import wikivectors_tools as make_tools  # noqa: N813
        tools = make_tools(limit=limit, only=only)

    if make_llm is None:
        make_llm = build_llm
    if make_agent is None:
        make_agent = build_agent
    if runner is None:
        runner = run_question

    llm_obj = make_llm()
    agent_obj = make_agent(tools)
    text = asyncio.run(runner(agent_obj, llm_obj, question))
    print(str(text).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
