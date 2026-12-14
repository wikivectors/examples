"""Pipecat voice/multimodal agent researcher grounded in current English Wikipedia via wikivectors.pipecat.

    pip install "wikivectors[pipecat]>=0.30"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Local model in Ollama (no cloud LLM key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
    python pipecat_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # OpenAI:
    export OPENAI_API_KEY=sk-...
    python pipecat_agent.py "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Anthropic (pip install "pipecat-ai[anthropic]"):
    export ANTHROPIC_API_KEY=sk-ant-...
    python pipecat_agent.py "Who won the 2026 FIFA World Cup?"

    # Google Gemini (pip install "pipecat-ai[google]"):
    export GEMINI_API_KEY=...
    python pipecat_agent.py "Who won the 2026 FIFA World Cup?"

    # Pass --register to explicitly register handlers with register_wikivectors_tools(llm, ...):
    python pipecat_agent.py --register "Who won the 2026 FIFA World Cup?"
"""
import asyncio
import os
import sys

USAGE = 'Usage: python pipecat_agent.py [--only tool1,tool2] [--limit 3] [--register] "your question"'

SYSTEM_PROMPT = (
    "Always verify facts with your Wikipedia tools before answering. "
    "Do not rely on memory (your training data may be out of date). "
    "Include the exact Wikipedia permalink (or url) returned by the tools, "
    "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
)


def parse_args(argv):
    only = None
    limit = 3
    use_register = False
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
        elif a == "--register":
            use_register = True
            i += 1
        elif a in ("-h", "--help"):
            return None, None, False, None
        else:
            words.append(a)
            i += 1
    return only, limit, use_register, words


def _load_openai_llm(cls=None):
    if cls is not None:
        return cls
    try:
        from pipecat.services.openai.llm import OpenAILLMService
    except ImportError as exc:
        raise SystemExit('Install Pipecat: pip install "wikivectors[pipecat]"') from exc
    return OpenAILLMService


def _load_anthropic_llm(cls=None):
    if cls is not None:
        return cls
    try:
        from pipecat.services.anthropic.llm import AnthropicLLMService
    except ImportError as exc:
        raise SystemExit('Install Anthropic support: pip install "pipecat-ai[anthropic]"') from exc
    return AnthropicLLMService


def _load_google_llm(cls=None):
    if cls is not None:
        return cls
    try:
        from pipecat.services.google.llm import GoogleLLMService
    except ImportError as exc:
        raise SystemExit('Install Google support: pip install "pipecat-ai[google]"') from exc
    return GoogleLLMService


def build_llm(env=None, openai_cls=None, anthropic_cls=None, google_cls=None):
    """Build a Pipecat LLMService from environment variables."""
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


async def run_question(llm_obj, tools, question):
    """Run one text turn through a Pipecat Pipeline and return the assistant reply."""
    from pipecat.frames.frames import EndFrame, LLMFullResponseEndFrame, LLMRunFrame, LLMTextFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
    from pipecat.processors.frame_processor import FrameProcessor

    try:
        from pipecat.pipeline.worker import PipelineWorker
        from pipecat.workers.runner import WorkerRunner
        use_worker = True
    except ImportError:
        from pipecat.pipeline.runner import PipelineRunner  # type: ignore[no-redef]
        from pipecat.pipeline.task import PipelineTask  # type: ignore[no-redef]
        use_worker = False

    class _CaptureReply(FrameProcessor):
        def __init__(self, worker_ref):
            super().__init__()
            self._worker_ref = worker_ref
            self.parts = []

        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMTextFrame):
                self.parts.append(frame.text)
            elif isinstance(frame, LLMFullResponseEndFrame) and "".join(self.parts).strip():
                await self._worker_ref["worker"].queue_frame(EndFrame())
            await self.push_frame(frame, direction)

    context = LLMContext(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        tools=tools,
    )
    aggregators = LLMContextAggregatorPair(context)
    worker_ref = {}
    capture = _CaptureReply(worker_ref)
    pipeline = Pipeline([aggregators.user(), llm_obj, capture, aggregators.assistant()])

    if use_worker:
        worker = PipelineWorker(pipeline)
        worker_ref["worker"] = worker
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await worker.queue_frame(LLMRunFrame())
        await runner.run()
    else:
        task = PipelineTask(pipeline)
        worker_ref["worker"] = task
        runner = PipelineRunner(handle_sigint=False)
        await task.queue_frame(LLMRunFrame())
        await runner.run(task)

    return "".join(capture.parts).strip()


def main(
    argv=None,
    out=None,
    make_tools=None,
    register_tools=None,
    make_llm=None,
    runner=None,
):
    argv = sys.argv if argv is None else argv
    out = sys.stdout if out is None else out
    only, limit, use_register, words = parse_args(argv)
    if words is None:
        print(USAGE, file=out)
        return 0
    if not words:
        print(USAGE, file=out)
        return 2
    question = " ".join(words)

    if make_llm is None:
        make_llm = build_llm
    if runner is None:
        runner = run_question

    llm_obj = make_llm()
    if use_register:
        if register_tools is None:
            from wikivectors.pipecat import register_wikivectors_tools as register_tools  # noqa: N813
        tools = register_tools(llm_obj, limit=limit, only=only)
    else:
        if make_tools is None:
            from wikivectors.pipecat import wikivectors_tools as make_tools  # noqa: N813
        tools = make_tools(limit=limit, only=only)

    text = asyncio.run(runner(llm_obj, tools, question))
    print(str(text).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
