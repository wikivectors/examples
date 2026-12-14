"""CrewAI agent grounded in current English Wikipedia via wikivectors.crewai.

    pip install "wikivectors[crewai]>=0.18"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python crew.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI:
    export OPENAI_API_KEY=sk-... LLM_MODEL=gpt-4o-mini
    python crew.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Anthropic:
    export ANTHROPIC_API_KEY=sk-ant-... LLM_MODEL=claude-sonnet-4-5
    python crew.py "Check if Ada Lovelace was born in 1815 and if Mount Everest is in Asia."

    # Google Gemini:
    export GEMINI_API_KEY=... LLM_MODEL=gemini-2.5-flash
    python crew.py "Who won the 2026 FIFA World Cup, and who scored in the final?"
"""
import os
import sys

USAGE = 'Usage: python crew.py [--only tool1,tool2] [--limit 3] [--verbose] "your question"'


def parse_args(argv):
    only = None
    limit = 3
    verbose = False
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
        elif a in ("--verbose", "-v"):
            verbose = True
            i += 1
        elif a in ("-h", "--help"):
            return None, None, False, None
        else:
            words.append(a)
            i += 1
    return only, limit, verbose, words


def build_llm(env=None, llm_cls=None):
    """Build a CrewAI LLM from environment variables (OpenAI/Ollama, Anthropic, or Gemini)."""
    if llm_cls is None:
        from crewai import LLM as llm_cls  # noqa: N813

    e = os.environ if env is None else env
    base_url = (e.get("LLM_BASE_URL") or e.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    model = (e.get("LLM_MODEL") or "").strip()

    if base_url:
        if not model:
            raise SystemExit("Set LLM_MODEL when using LLM_BASE_URL (e.g. qwen3-coder-32k:latest in Ollama).")
        if "/" not in model:
            model = "openai/" + model
        api_key = (e.get("LLM_API_KEY") or e.get("OPENAI_API_KEY") or "ollama").strip()
        return llm_cls(model=model, base_url=base_url, api_key=api_key, temperature=0)

    if e.get("OPENAI_API_KEY"):
        m = model or e.get("OPENAI_MODEL") or "gpt-4o-mini"
        if "/" not in m:
            m = "openai/" + m
        return llm_cls(model=m, temperature=0)

    if e.get("ANTHROPIC_API_KEY"):
        m = model or e.get("ANTHROPIC_MODEL") or "claude-sonnet-4-5"
        if "/" not in m:
            m = "anthropic/" + m
        return llm_cls(model=m, temperature=0)

    if e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"):
        m = model or e.get("GEMINI_MODEL") or "gemini-2.5-flash"
        if "/" not in m:
            m = "gemini/" + m
        return llm_cls(model=m, temperature=0)

    raise SystemExit(
        "Set an LLM key (OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY), "
        "or set LLM_BASE_URL + LLM_MODEL for a local model in Ollama or LM Studio."
    )


def build_crew(question, tools, llm, verbose=False):
    """Create a one-agent CrewAI Crew equipped with WikiVectors Wikipedia tools."""
    from crewai import Agent, Crew, Task

    researcher = Agent(
        role="Wikipedia Researcher",
        goal="Answer factual questions accurately using current English Wikipedia with links.",
        backstory=(
            "You always check facts with your Wikipedia tools before answering. "
            "You cite the exact Wikipedia permalink (or url) from tool results, "
            "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
        ),
        tools=tools,
        llm=llm,
        verbose=verbose,
    )
    task = Task(
        description=(
            f"Look up the answer using your Wikipedia tools before responding: {question}\n"
            "Do not rely on memory (your training data may be out of date). "
            "Include the exact Wikipedia permalink(s) returned by the tools."
        ),
        expected_output=(
            "A clear, concise factual answer grounded in the Wikipedia tool results, "
            "with the exact Wikipedia permalink(s) and CC BY-SA 4.0 credit."
        ),
        agent=researcher,
    )
    return Crew(agents=[researcher], tasks=[task], verbose=verbose)


def main(argv=None, out=None, make_tools=None, make_llm=None, make_crew=None):
    argv = sys.argv if argv is None else argv
    out = sys.stdout if out is None else out
    only, limit, verbose, words = parse_args(argv)
    if words is None:
        print(USAGE, file=out)
        return 0
    if not words:
        print(USAGE, file=out)
        return 2
    question = " ".join(words)

    if make_tools is None:
        from wikivectors.crewai import wikivectors_tools as make_tools  # noqa: N813
    if make_llm is None:
        make_llm = build_llm
    if make_crew is None:
        make_crew = build_crew

    tools = make_tools(limit=limit, only=only)
    llm = make_llm()
    crew = make_crew(question, tools, llm, verbose=verbose)
    result = crew.kickoff()
    print(str(result).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
