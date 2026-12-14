"""Claude Agent SDK researcher grounded in current English Wikipedia via wikivectors.claude_agent_sdk.

    pip install "wikivectors[claude-agent-sdk]>=0.31"
    export WIKIVECTORS_KEY=wv_live_...    # free key: https://wikivectors.com/#get-key

    # Uses your Claude Code login or ANTHROPIC_API_KEY:
    python claude_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

    # Pick a specific Claude model or subset of tools:
    python claude_agent.py --model claude-sonnet-4-5 --only search_wikipedia,answer_wikipedia_question \
      "Compare the populations of Tokyo and London from their Wikipedia infoboxes."

    # Verify the in-process SDK MCP server directly against WikiVectors (no Claude key needed):
    python claude_agent.py --check "Who won the 2026 FIFA World Cup?"
"""
import asyncio
import json
import os
import sys

USAGE = (
    'Usage: python claude_agent.py [--only tool1,tool2] [--limit 3] '
    '[--model claude-sonnet-4-5] [--server-name wikivectors] [--check] "your question"'
)

SYSTEM_PROMPT = (
    "Always verify facts with your Wikipedia tools before answering. "
    "Do not rely on memory (your training data may be out of date). "
    "Include the exact Wikipedia permalink (or url) returned by the tools, "
    "credit Wikipedia (CC BY-SA 4.0), and say so instead of guessing when a fact is not found."
)


def parse_args(argv):
    only = None
    limit = 3
    model = None
    server_name = "wikivectors"
    check_only = False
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
        elif a == "--model" and i + 1 < len(argv):
            model = argv[i + 1].strip() or None
            i += 2
        elif a == "--server-name" and i + 1 < len(argv):
            server_name = argv[i + 1].strip() or "wikivectors"
            i += 2
        elif a == "--check":
            check_only = True
            i += 1
        elif a in ("-h", "--help"):
            return None, None, None, None, False, None
        else:
            words.append(a)
            i += 1
    return only, limit, model, server_name, check_only, words


def build_options(
    server,
    allowed_tools,
    *,
    server_name="wikivectors",
    model=None,
    env=None,
    options_cls=None,
):
    """Build ClaudeAgentOptions wired to the in-process WikiVectors SDK MCP server."""
    if options_cls is None:
        try:
            from claude_agent_sdk import ClaudeAgentOptions as options_cls  # noqa: N813
        except ImportError as exc:
            raise SystemExit(
                'Install Claude Agent SDK: pip install "wikivectors[claude-agent-sdk]"'
            ) from exc

    e = os.environ if env is None else env
    chosen_model = model or (e.get("CLAUDE_MODEL") or e.get("ANTHROPIC_MODEL") or "").strip() or None
    kwargs = {
        "system_prompt": SYSTEM_PROMPT,
        "tools": [],
        "mcp_servers": {server_name: server},
        "allowed_tools": list(allowed_tools),
        "strict_mcp_config": True,
    }
    if chosen_model:
        kwargs["model"] = chosen_model
    return options_cls(**kwargs)


def extract_reply(messages):
    """Extract the final assistant text from a list of Claude Agent SDK messages."""
    parts = []
    result_text = None
    for msg in messages:
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            for block in content:
                text = getattr(block, "text", None)
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        res = getattr(msg, "result", None)
        if isinstance(res, str) and res.strip():
            result_text = res.strip()
    if parts:
        return "\n\n".join(parts)
    return result_text or ""


async def run_question(options, question):
    """Run one turn through ClaudeSDKClient and return the assistant reply."""
    from claude_agent_sdk import ClaudeSDKClient

    messages = []
    async with ClaudeSDKClient(options=options) as client:
        await client.query(question)
        async for message in client.receive_response():
            messages.append(message)
    return extract_reply(messages)


async def run_mcp_check(server, question):
    """Exercise the in-process SDK MCP server over MCP ClientSession (no Claude key needed)."""
    import anyio
    from mcp import ClientSession
    from mcp.shared.memory import create_client_server_memory_streams

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        c_read, c_write = client_streams
        s_read, s_write = server_streams
        srv = server["instance"]
        async with anyio.create_task_group() as tg:
            tg.start_soon(srv.run, s_read, s_write, srv.create_initialization_options())
            async with ClientSession(c_read, c_write) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = [t.name for t in listed.tools]
                tool_name = "search_wikipedia" if "search_wikipedia" in names else names[0]
                tool_args = {"query": question} if tool_name == "search_wikipedia" else {}
                res = await session.call_tool(tool_name, tool_args)
            tg.cancel_scope.cancel()
    payload = json.loads(res.content[0].text)
    lines = [f"MCP tools ({len(names)}): {', '.join(names)}"]
    for item in (payload.get("results") or [])[:3]:
        lines.append(f"- {item.get('title')}: {item.get('permalink') or item.get('url')}")
    if not payload.get("results"):
        lines.append(json.dumps(payload, indent=2, ensure_ascii=False))
    return "\n".join(lines)


def main(
    argv=None,
    out=None,
    make_server=None,
    make_allowed=None,
    make_options=None,
    runner=None,
    check_runner=None,
):
    argv = sys.argv if argv is None else argv
    out = sys.stdout if out is None else out
    only, limit, model, server_name, check_only, words = parse_args(argv)
    if words is None:
        print(USAGE, file=out)
        return 0
    if not words:
        print(USAGE, file=out)
        return 2
    question = " ".join(words)

    if make_server is None:
        from wikivectors.claude_agent_sdk import wikivectors_mcp_server as make_server  # noqa: N813
    server = make_server(limit=limit, only=only, name=server_name)

    if check_only:
        if check_runner is None:
            check_runner = run_mcp_check
        text = asyncio.run(check_runner(server, question))
        print(str(text).strip(), file=out)
        return 0

    if make_allowed is None:
        from wikivectors.claude_agent_sdk import wikivectors_allowed_tools as make_allowed  # noqa: N813
    allowed = make_allowed(server_name=server_name, only=only)

    if make_options is None:
        make_options = build_options
    if runner is None:
        runner = run_question

    options = make_options(server, allowed, server_name=server_name, model=model)
    text = asyncio.run(runner(options, question))
    print(str(text).strip(), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
