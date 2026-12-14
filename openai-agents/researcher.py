"""OpenAI Agents SDK researcher grounded in current English Wikipedia via wikivectors.openai_agents.

    pip install "wikivectors[openai-agents]>=0.19"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # OpenAI (Responses API):
    export OPENAI_API_KEY=sk-...
    python researcher.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # Local model in Ollama (no OpenAI key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python researcher.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Groq, OpenRouter, or LM Studio:
    export LLM_BASE_URL=https://api.groq.com/openai/v1 LLM_API_KEY=gsk_... LLM_MODEL=openai/gpt-oss-120b
    python researcher.py "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."
"""
import os
import sys

USAGE = 'Usage: python researcher.py [--only tool1,tool2] [--limit 3] "your question"'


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


def build_model(env=None, chat_model_cls=None, client_cls=None, disable_tracing=None):
    """Pick an OpenAI model name or an OpenAIChatCompletionsModel for Ollama/Groq/OpenRouter."""
    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or e.get("OPENAI_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        if chat_model_cls is None:
            from agents import OpenAIChatCompletionsModel as chat_model_cls  # noqa: N813
        if client_cls is None:
            from openai import AsyncOpenAI as client_cls  # noqa: N813
        if disable_tracing is None:
            from agents import set_tracing_disabled as disable_tracing  # noqa: N813
        disable_tracing(True)
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return chat_model_cls(model=model, openai_client=client_cls(base_url=base_url, api_key=api_key))

    if e.get("OPENAI_API_KEY"):
        return model or "gpt-4o-mini"

    raise SystemExit(
        "Set OPENAI_API_KEY, or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_agent(tools, model):
    """Create an OpenAI Agents SDK Agent equipped with WikiVectors Wikipedia tools."""
    from agents import Agent

    return Agent(
        name="Wikipedia Researcher",
        instructions=(
            "You always check facts with your Wikipedia tools before answering. "
            "Do not rely on memory (your training data may be out of date). "
            "Cite the exact Wikipedia permalink (or url) returned by the tools, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        tools=tools,
        model=model,
    )


def run_agent(agent_obj, question):
    from agents import Runner

    return Runner.run_sync(agent_obj, question).final_output


def main(argv=None, out=None, make_tools=None, make_model=None, make_agent=None, runner=None):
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
        from wikivectors.openai_agents import wikivectors_tools as make_tools  # noqa: N813
    if make_model is None:
        make_model = build_model
    if make_agent is None:
        make_agent = build_agent
    if runner is None:
        runner = run_agent

    tools = make_tools(limit=limit, only=only)
    model = make_model()
    agent_obj = make_agent(tools, model)
    result = runner(agent_obj, question)
    print(str(result).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
