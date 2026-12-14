"""AutoGen researcher agent grounded in current English Wikipedia via wikivectors.autogen.

    pip install "wikivectors[autogen]>=0.26" autogen-agentchat "autogen-ext[openai]"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python autogen_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI or Gemini (pip install "autogen-ext[openai]"):
    export OPENAI_API_KEY=sk-...
    python autogen_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Anthropic (pip install "autogen-ext[anthropic]"):
    export ANTHROPIC_API_KEY=sk-ant-...
    python autogen_agent.py "Who won the 2026 FIFA World Cup?"
"""
import asyncio
import os
import sys

USAGE = 'Usage: python autogen_agent.py [--only tool1,tool2] [--limit 3] "your question"'

_CUSTOM_MODEL_INFO = {
    "vision": False,
    "function_calling": True,
    "json_output": True,
    "family": "unknown",
    "structured_output": False,
}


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


def _load_openai_client(cls=None):
    if cls is not None:
        return cls
    try:
        from autogen_ext.models.openai import OpenAIChatCompletionClient
    except ImportError as exc:
        raise SystemExit(
            'Install the AutoGen OpenAI model client: pip install "autogen-ext[openai]"'
        ) from exc
    return OpenAIChatCompletionClient


def _load_anthropic_client(cls=None):
    if cls is not None:
        return cls
    try:
        from autogen_ext.models.anthropic import AnthropicChatCompletionClient
    except ImportError as exc:
        raise SystemExit(
            'Install the AutoGen Anthropic model client: pip install "autogen-ext[anthropic]"'
        ) from exc
    return AnthropicChatCompletionClient


def build_client(env=None, openai_cls=None, anthropic_cls=None):
    """Build an AutoGen ChatCompletionClient from environment variables."""
    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        cls = _load_openai_client(openai_cls)
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return cls(
            model=model,
            base_url=base_url,
            api_key=api_key,
            model_info=dict(_CUSTOM_MODEL_INFO),
        )

    if e.get("OPENAI_API_KEY"):
        cls = _load_openai_client(openai_cls)
        return cls(model=model or "gpt-4o-mini", api_key=e["OPENAI_API_KEY"].strip())

    if e.get("ANTHROPIC_API_KEY"):
        cls = _load_anthropic_client(anthropic_cls)
        return cls(model=model or "claude-sonnet-4-0", api_key=e["ANTHROPIC_API_KEY"].strip())

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        cls = _load_openai_client(openai_cls)
        api_key = (e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY") or "").strip()
        return cls(model=model or "gemini-2.5-flash", api_key=api_key)

    raise SystemExit(
        "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(tools, model_client):
    """Create an AutoGen AssistantAgent backed by WikiVectors FunctionTool objects."""
    try:
        from autogen_agentchat.agents import AssistantAgent
    except ImportError as exc:
        raise SystemExit("Install autogen-agentchat: pip install autogen-agentchat") from exc

    return AssistantAgent(
        name="wikipedia_researcher",
        model_client=model_client,
        system_message=(
            "Always verify facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        tools=tools,
        reflect_on_tool_use=True,
    )


async def _run_and_close(agent_obj, model_client, question):
    try:
        result = await agent_obj.run(task=question)
        messages = getattr(result, "messages", None)
        if messages:
            return getattr(messages[-1], "content", messages[-1])
        return result
    finally:
        close = getattr(model_client, "close", None)
        if callable(close):
            maybe = close()
            if asyncio.iscoroutine(maybe):
                await maybe


def main(argv=None, out=None, make_tools=None, make_client=None, make_agent=None):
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

    if make_tools is None:
        from wikivectors.autogen import wikivectors_tools as make_tools  # noqa: N813
    if make_client is None:
        make_client = build_client
    if make_agent is None:
        make_agent = build_agent

    tools = make_tools(limit=limit, only=only)
    model_client = make_client()
    agent_obj = make_agent(tools, model_client)
    text = asyncio.run(_run_and_close(agent_obj, model_client, question))
    print(str(text).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
