# WikiVectors examples

**Today's Wikipedia for your AI app, in one call.** AI models stop learning the day they're made, and they guess at facts few people know. [WikiVectors](https://wikivectors.com) hands your app the right paragraphs from current English Wikipedia, found by meaning, each with its link, exact revision and license line, so the model answers from sources it can cite.

## What it fixes

We tested each one. Full method and data in the linked guides.

| Problem | Without WikiVectors | With WikiVectors |
|---|---|---|
| **Out-of-date knowledge.** The model doesn't know what happened after its cutoff. | AI alone: **0 of 15** questions about 2026 right | **15 of 15**. Wikipedia edits reach us within the hour. ([test](https://wikivectors.com/guides/llm-knowledge-cutoff)) |
| **Wrong on hard facts.** Little-known facts get made up or missed. | With Wikipedia's own search: **3 to 6 of 15** right | **15 of 15** ([test](https://wikivectors.com/guides/ground-llm-in-wikipedia)) |
| **Web search costs too much.** Most questions don't need the whole web. | Web search (Exa) + model: **$7.18** per 1,000 questions | **$2.09**, 71% less, 43 of 45 right vs 45 ([test](https://wikivectors.com/guides/web-search-vs-wikipedia-for-llms)) |

**Free:** 1,000 searches a month, no card ([get a key](https://wikivectors.com/account)). Then $2 per 1,000, no subscription. [Try it in the browser](https://wikivectors.com/#try) with no key · [Docs](https://wikivectors.com/docs)

## What's in this repo

Small Python, Node.js, and Go apps that use current English Wikipedia through [WikiVectors](https://wikivectors.com).
Each one is a single file. Every passage comes with its Wikipedia link and revision.

| Example | Language | What it does |
|---|---|---|
| [cited-answer](cited-answer/answer.py) | Python | Ask a question, get a short answer and its sources. When Wikipedia doesn't say, you get "No answer" with the reason. |
| [tool-calling-agent](tool-calling-agent/agent.py) | Python | Tool-calling agent for OpenAI (or Ollama, Groq, OpenRouter), Anthropic, and Google Gemini using `wikivectors.tools` (5 Wikipedia tools, zero extra packages). |
| [langchain-agent](langchain-agent/langchain_agent.py) | Python | LangChain researcher agent and `WikiVectorsRetriever` grounded in current English Wikipedia using `wikivectors.langchain` (`BaseTool` tools + retriever, works with OpenAI, Gemini, or Ollama / LM Studio). |
| [crewai-agent](crewai-agent/crew.py) | Python | CrewAI researcher agent grounded in current English Wikipedia using `wikivectors.crewai` (`BaseTool` subclasses, works with OpenAI, Ollama, Anthropic, or Gemini). |
| [openai-agents](openai-agents/researcher.py) | Python | OpenAI Agents SDK researcher grounded in current English Wikipedia using `wikivectors.openai_agents` (strict `FunctionTool` objects, works with OpenAI Responses API or Ollama / Groq / OpenRouter). |
| [smolagents-agent](smolagents-agent/smol_agent.py) | Python | Hugging Face smolagents (`ToolCallingAgent` / `CodeAgent`) grounded in current English Wikipedia using `wikivectors.smolagents` (`Tool` subclasses, works with OpenAI or Ollama / Groq / OpenRouter). |
| [pydantic-ai-agent](pydantic-ai-agent/pydantic_agent.py) | Python | Pydantic AI researcher agent grounded in current English Wikipedia using `wikivectors.pydantic_ai` (`FunctionToolset`, works with OpenAI, Anthropic, Gemini, or Ollama / Groq / OpenRouter). |
| [google-adk-agent](google-adk-agent/adk_agent.py) | Python | Google ADK (`LlmAgent` + `InMemoryRunner`) researcher agent grounded in current English Wikipedia using `wikivectors.google_adk` (`WikiVectorsToolset`, works with Gemini natively or Ollama / OpenAI / Anthropic via LiteLLM). |
| [strands-agent](strands-agent/strands_agent.py) | Python | AWS Strands Agents (`Agent` + `WikiVectorsToolProvider`) researcher grounded in current English Wikipedia using `wikivectors.strands` (works with Amazon Bedrock natively or Ollama / OpenAI / Anthropic / Gemini). |
| [agno-agent](agno-agent/agno_agent.py) | Python | Agno (`Agent` + sync/async `WikiVectorsTools` toolkit) researcher grounded in current English Wikipedia using `wikivectors.agno` (works with OpenAI, Anthropic, Gemini, or Ollama / LM Studio). |
| [microsoft-agent-framework](microsoft-agent-framework/af_agent.py) | Python | Microsoft Agent Framework (`Agent` + `FunctionTool`) researcher grounded in current English Wikipedia using `wikivectors.agent_framework` (works with OpenAI, Anthropic, Gemini, or Ollama / LM Studio). |
| [autogen-agent](autogen-agent/autogen_agent.py) | Python | AutoGen (`AssistantAgent` + `FunctionTool`) researcher grounded in current English Wikipedia using `wikivectors.autogen` (works with OpenAI, Anthropic, Gemini, or Ollama / LM Studio). |
| [haystack-agent](haystack-agent/haystack_agent.py) | Python | Haystack (`Agent` + `Tool` + `WikiVectorsRetriever` `Pipeline` component) researcher grounded in current English Wikipedia using `wikivectors.haystack` (works with OpenAI, Gemini, or Ollama / LM Studio, or `--retrieve` with no LLM). |
| [dspy-agent](dspy-agent/dspy_agent.py) | Python | DSPy (`dspy.ReAct` + `dspy.Tool` + `WikiVectorsRM` retriever) researcher grounded in current English Wikipedia using `wikivectors.dspy` (works with OpenAI, Anthropic, Gemini, or Ollama / LM Studio, or `--retrieve` with no LLM). |
| [livekit-agent](livekit-agent/livekit_agent.py) | Python | LiveKit Agents (`Agent` + `AgentSession` + `FunctionTool` / `WikiVectorsToolset`) researcher grounded in current English Wikipedia using `wikivectors.livekit` (works with OpenAI, Anthropic, Gemini, or Ollama / LM Studio). |
| [pipecat-agent](pipecat-agent/pipecat_agent.py) | Python | Pipecat (`Pipeline` + `LLMContext` + `FunctionSchema` / `ToolsSchema`) voice/multimodal researcher grounded in current English Wikipedia using `wikivectors.pipecat` (works with OpenAI, Anthropic, Gemini, or Ollama / LM Studio). |
| [claude-agent-sdk](claude-agent-sdk/claude_agent.py) | Python | Claude Agent SDK (`ClaudeSDKClient` + in-process SDK MCP server) researcher grounded in current English Wikipedia using `wikivectors.claude_agent_sdk` (`wikivectors_mcp_server` + `wikivectors_allowed_tools`, or `--check` to test the MCP server directly). |
| [camel-agent](camel-agent/camel_agent.py) | Python | CAMEL-AI (`ChatAgent` + `WikiVectorsToolkit`) researcher grounded in current English Wikipedia using `wikivectors.camel` (`BaseToolkit` + OpenAI-strict `FunctionTool` objects, works with OpenAI, Anthropic, Gemini, or Ollama / LM Studio). |
| [node-tool-calling-agent](node-tool-calling-agent/agent.mjs) | Node.js | The same OpenAI / Anthropic / Gemini tool-calling agent in plain JavaScript using `wikivectors/tools` (Node 18+, zero extra dependencies beyond `wikivectors`). |
| [node-langchain-agent](node-langchain-agent/agent.mjs) | Node.js | LangChain.js researcher agent and `WikiVectorsRetriever` grounded in current English Wikipedia using `wikivectors/langchain` (5 LangChain.js tools + retriever, works with OpenAI, Gemini, or Ollama / LM Studio). |
| [node-openai-agents](node-openai-agents/researcher.mjs) | Node.js | OpenAI Agents SDK (`@openai/agents`) researcher grounded in current English Wikipedia using `wikivectors/openai-agents` (strict `FunctionTool` objects, works with OpenAI Responses API or Ollama / Groq / OpenRouter). |
| [node-mastra-agent](node-mastra-agent/agent.mjs) | Node.js | Mastra (`@mastra/core`) researcher grounded in current English Wikipedia using `wikivectors/mastra` (5 Mastra tools, zero Zod dependency, works with OpenAI, Anthropic, Gemini, or Ollama / Groq / OpenRouter). |
| [node-llamaindex-agent](node-llamaindex-agent/agent.mjs) | Node.js | LlamaIndex.TS (`@llamaindex/workflow`) researcher and `WikiVectorsRetriever` grounded in current English Wikipedia using `wikivectors/llamaindex` (5 `FunctionTool` objects + retriever, works with OpenAI or Ollama / Groq / OpenRouter, or `--retrieve` with no LLM). |
| [node-strands-agent](node-strands-agent/agent.mjs) | Node.js | AWS Strands Agents (`@strands-agents/sdk`) researcher grounded in current English Wikipedia using `wikivectors/strands` (5 `FunctionTool` objects, works with Amazon Bedrock, OpenAI, Anthropic, or Ollama / Groq / OpenRouter). |
| [node-google-adk-agent](node-google-adk-agent/agent.mjs) | Node.js | Google ADK (`@google/adk`) `LlmAgent` + `InMemoryRunner` researcher grounded in current English Wikipedia using `wikivectors/google-adk` (`WikiVectorsToolset`, works with Gemini natively or Ollama / OpenAI / Groq / OpenRouter). |
| [node-genkit-agent](node-genkit-agent/agent.mjs) | Node.js | Firebase Genkit (`genkit`) researcher and retriever grounded in current English Wikipedia using `wikivectors/genkit` (`wikivectorsPlugin` + `wikivectorsTools`, works with Ollama / Gemini / OpenAI / Groq / OpenRouter, or `--retrieve` with no LLM). |
| [node-livekit-agent](node-livekit-agent/agent.mjs) | Node.js | LiveKit Agents (`@livekit/agents`) researcher grounded in current English Wikipedia using `wikivectors/livekit` (`wikivectorsTools` / `WikiVectorsToolset`, works with OpenAI, Gemini, or Ollama / LM Studio / Groq / OpenRouter). |
| [node-claude-agent-sdk](node-claude-agent-sdk/agent.mjs) | Node.js | Claude Agent SDK (`@anthropic-ai/claude-agent-sdk`) researcher and in-process MCP server grounded in current English Wikipedia using `wikivectors/claude-agent-sdk` (`wikivectorsMcpServer` + `wikivectorsAllowedTools`, or `--check` to test the MCP server directly). |
| [node-tanstack-ai](node-tanstack-ai/agent.mjs) | Node.js | TanStack AI (`@tanstack/ai`) researcher grounded in current English Wikipedia using `wikivectors/tanstack-ai` (`wikivectorsTools`, zero Zod dep, works with OpenAI, Gemini, or Ollama / LM Studio / Groq / OpenRouter). |
| [node-voltagent-agent](node-voltagent-agent/agent.mjs) | Node.js | VoltAgent (`@voltagent/core`) researcher and RAG retriever grounded in current English Wikipedia using `wikivectors/voltagent` (`WikiVectorsRetriever` + `wikivectorsToolkit`, works with OpenAI, Gemini, Anthropic, or Ollama / LM Studio / Groq / OpenRouter, or `--retrieve` with no LLM). |
| [go-tool-calling-agent](go-tool-calling-agent/main.go) | Go | The same OpenAI / Anthropic / Gemini tool-calling agent in Go using `github.com/wikivectors/wikivectors-go/tools` (Go 1.22+, zero extra dependencies beyond `wikivectors-go`). |
| [go-langchaingo-agent](go-langchaingo-agent/main.go) | Go | LangChainGo (`github.com/tmc/langchaingo`) Wikipedia researcher agent using `github.com/wikivectors/wikivectors-go/langchaingo` (`OpenAIFunctionsAgent` or `--agent react` `OneShotAgent`, works with OpenAI or Ollama / Groq / OpenRouter). |
| [go-google-adk-agent](go-google-adk-agent/main.go) | Go | Google ADK for Go (`google.golang.org/adk/v2`) `llmagent` + `runner` researcher using `github.com/wikivectors/wikivectors-go/adk` (`NewToolset` / `NewTools`, works with Gemini natively or OpenAI / Ollama / Groq / OpenRouter via `openaimodel`). |
| [go-eino-agent](go-eino-agent/main.go) | Go | CloudWeGo Eino (`github.com/cloudwego/eino`) ReAct researcher and Graph RAG retriever using `github.com/wikivectors/wikivectors-go/eino` (`NewTools` + `NewRetriever`, works with OpenAI / Ollama / Groq / OpenRouter, or `--retrieve` with no LLM). |
| [go-genkit-agent](go-genkit-agent/main.go) | Go | Firebase Genkit for Go (`github.com/firebase/genkit/go`) researcher and RAG retriever using `github.com/wikivectors/wikivectors-go/genkit` (`Plugin` + `RetrieverRef` + `ToolRefs`, works with Gemini, OpenAI, or Ollama / Groq / OpenRouter, or `--retrieve` with no LLM). |
| [fact-check](fact-check/check.py) | Python | Check up to 10 claims at once in one parallel `checks` call (or a whole file in chunks of 10). Prints `TRUE`, `FALSE` or `NO ANSWER` with exact Wikipedia revision permalinks. |
| [node-fact-check](node-fact-check/check.mjs) | Node.js | The same parallel batch fact-checker in plain JavaScript (Node 18+, zero extra dependencies beyond `wikivectors`). |
| [ground-any-llm](ground-any-llm/chat.py) | Python | Give any chat model today's Wikipedia: OpenAI, OpenRouter, Groq, or a local model in Ollama or LM Studio. It searches first, then the model answers only from the paragraphs it found and cites them. |
| [watch-pages](watch-pages/watch.py) | Python | Watch pages for edits. It prints each edit with its diff link, and can also post it to a Slack or Discord webhook. |

## Run them

```bash
pip install -r requirements.txt
export WIKIVECTORS_KEY=wv_live_...    # free key, 1,000 searches a month: https://wikivectors.com/#get-key

python cited-answer/answer.py "Who won the 2026 FIFA World Cup?"

python fact-check/check.py \
  "Spain won the 2026 FIFA World Cup." \
  "Mount Everest is in Africa." \
  "A day on Venus is longer than a year on Venus."

# a local model in Ollama, no other key needed:
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=gemma3:12b
python ground-any-llm/chat.py "Who is the current UK prime minister?"

# tool-calling agent (OpenAI, Ollama, Groq, OpenRouter, Anthropic, or Gemini):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python tool-calling-agent/agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# LangChain (pip install "wikivectors[langchain]>=0.15" langchain-openai):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python langchain-agent/langchain_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or retriever-only WikiVectorsRetriever (no LLM needed):
python langchain-agent/langchain_agent.py --retrieve --limit 3 "Who won the 2026 FIFA World Cup?"

# CrewAI agent (pip install "wikivectors[crewai]>=0.18"):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python crewai-agent/crew.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# OpenAI Agents SDK researcher (pip install "wikivectors[openai-agents]>=0.19"):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python openai-agents/researcher.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# Hugging Face smolagents (pip install "wikivectors[smolagents]>=0.20" openai):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python smolagents-agent/smol_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# Pydantic AI agent (pip install "wikivectors[pydantic-ai]>=0.21" openai):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python pydantic-ai-agent/pydantic_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# Google ADK agent (pip install "wikivectors[google-adk]>=0.22"; add litellm for Ollama/OpenAI/Anthropic):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python google-adk-agent/adk_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# AWS Strands Agents (pip install "wikivectors[strands]>=0.23"; add "strands-agents[openai]" for Ollama/OpenAI):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python strands-agent/strands_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# Agno agent (pip install "wikivectors[agno]>=0.24" openai):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python agno-agent/agno_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# Microsoft Agent Framework (pip install "wikivectors[agent-framework]>=0.25" agent-framework-openai):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python microsoft-agent-framework/af_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# AutoGen (pip install "wikivectors[autogen]>=0.26" autogen-agentchat "autogen-ext[openai]"):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python autogen-agent/autogen_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# Haystack (pip install "wikivectors[haystack]>=0.27"):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python haystack-agent/haystack_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or retriever-only Pipeline (no LLM needed):
python haystack-agent/haystack_agent.py --retrieve "Who won the 2026 FIFA World Cup?"

# DSPy (pip install "wikivectors[dspy]>=0.28"):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python dspy-agent/dspy_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or retriever-only WikiVectorsRM (no LLM needed):
python dspy-agent/dspy_agent.py --retrieve "Who won the 2026 FIFA World Cup?"

# LiveKit Agents (pip install "wikivectors[livekit]>=0.29" livekit-plugins-openai):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python livekit-agent/livekit_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# Pipecat (pip install "wikivectors[pipecat]>=0.30"):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python pipecat-agent/pipecat_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

# Claude Agent SDK (pip install "wikivectors[claude-agent-sdk]>=0.31"):
python claude-agent-sdk/claude_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or test the in-process SDK MCP server directly (no Claude key needed):
python claude-agent-sdk/claude_agent.py --check "Who won the 2026 FIFA World Cup?"

# CAMEL-AI (pip install "wikivectors[camel]>=0.32"):
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
python camel-agent/camel_agent.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"

python watch-pages/watch.py "Taylor Swift" "Elon Musk"
```

Node.js (18+):

```bash
cd node-fact-check && npm install
export WIKIVECTORS_KEY=wv_live_...
node check.mjs \
  "Spain won the 2026 FIFA World Cup." \
  "Mount Everest is in Africa."

cd ../node-tool-calling-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"

cd ../node-langchain-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or retriever only (no LLM needed):
node agent.mjs --retrieve --limit 3 "who won the 2026 FIFA World Cup"

cd ../node-openai-agents && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node researcher.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"

cd ../node-mastra-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"

cd ../node-llamaindex-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"
# Or retriever only (no LLM needed):
node agent.mjs --retrieve --limit 3 "who won the 2026 FIFA World Cup"

cd ../node-strands-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"

cd ../node-google-adk-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"

cd ../node-genkit-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"
# Or retriever only (no LLM needed):
node agent.mjs --retrieve --limit 3 "who won the 2026 FIFA World Cup"

cd ../node-livekit-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"
# Or pass --toolset to use WikiVectorsToolset:
node agent.mjs --toolset "Who won the 2026 FIFA World Cup?"

cd ../node-claude-agent-sdk && npm install
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"
# Or test the in-process SDK MCP server directly (no Claude key needed):
node agent.mjs --check "Who won the 2026 FIFA World Cup?"

cd ../node-tanstack-ai && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"

cd ../node-voltagent-agent && npm install
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
node agent.mjs "Who won the 2026 FIFA World Cup, and what was the score in the final?"
# Or retriever only (no LLM needed) or always-on RAG (--rag):
node agent.mjs --retrieve --limit 3 "who won the 2026 FIFA World Cup"
node agent.mjs --rag "Who won the 2026 FIFA World Cup?"
```

Go (1.22+, `go-genkit-agent` needs Go 1.25+, `go-langchaingo-agent` and `go-google-adk-agent` need Go 1.26):

```bash
cd go-tool-calling-agent
export WIKIVECTORS_KEY=wv_live_...
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
go run . "Who won the 2026 FIFA World Cup, and what was the score in the final?"

cd ../go-langchaingo-agent
export WIKIVECTORS_KEY=wv_live_...
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
go run . "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or ReAct mode:
go run . --agent react "When was Ada Lovelace born?"

cd ../go-google-adk-agent
export WIKIVECTORS_KEY=wv_live_...
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
go run . "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or Gemini natively:
# export GEMINI_API_KEY=...
# go run . "Who won the 2026 FIFA World Cup?"

cd ../go-eino-agent
export WIKIVECTORS_KEY=wv_live_...
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
go run . "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or retriever-only Eino Graph (no LLM needed):
go run . --retrieve --limit 3 "Who won the 2026 FIFA World Cup?"

cd ../go-genkit-agent
export WIKIVECTORS_KEY=wv_live_...
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3-coder-32k:latest
go run . "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
# Or Gemini natively (GEMINI_API_KEY) or retriever-only mode (no LLM needed):
go run . --retrieve --limit 3 "Who won the 2026 FIFA World Cup?"
```

On Windows PowerShell, set the key with `$env:WIKIVECTORS_KEY = "wv_live_..."`.

Real output, 2026-12-10, from `gemma3:12b` running in Ollama. The model itself was trained long before the final:

```
$ python ground-any-llm/chat.py "Who won the 2026 FIFA World Cup, and who did they beat in the final?"
Spain won the 2026 FIFA World Cup, beating Argentina [4][5].

Sources (Wikipedia, CC BY-SA 4.0):
  [1] 2026 FIFA World Cup: https://en.wikipedia.org/w/index.php?oldid=1390648811
  [2] 2026 FIFA World Cup final: https://en.wikipedia.org/w/index.php?oldid=1390662861
  ...
```

## Costs

- A search costs 1 from your monthly allowance.
- An answer costs 5 (each check in `fact-check` costs 5; any check that fails is not charged).
- In watch-pages, each poll costs 1, however many pages you watch.

After the free 1,000, it's $2 per 1,000 searches, prepaid. See [pricing](https://wikivectors.com/#pricing).

## Tests

```bash
python -m unittest discover -s . -p "test_*.py"
node --test node-fact-check/check.test.mjs node-tool-calling-agent/agent.test.mjs node-langchain-agent/agent.test.mjs node-openai-agents/researcher.test.mjs node-mastra-agent/agent.test.mjs node-llamaindex-agent/agent.test.mjs node-strands-agent/agent.test.mjs node-google-adk-agent/agent.test.mjs node-genkit-agent/agent.test.mjs node-livekit-agent/agent.test.mjs node-claude-agent-sdk/agent.test.mjs node-tanstack-ai/agent.test.mjs node-voltagent-agent/agent.test.mjs
(cd go-tool-calling-agent && go test ./...)
(cd go-langchaingo-agent && go test ./...)
(cd go-google-adk-agent && go test ./...)
(cd go-eino-agent && go test ./...)
(cd go-genkit-agent && go test ./...)
```

They use fake clients, so they need no key and no network.

## More

- [API docs](https://wikivectors.com/docs) and the [Python client](https://pypi.org/project/wikivectors/), which also has LangChain, LlamaIndex, CrewAI, OpenAI Agents SDK, smolagents, Pydantic AI, Google ADK, AWS Strands Agents, Agno, Microsoft Agent Framework, AutoGen, Haystack, DSPy, and LiveKit Agents tools.
- [JavaScript client](https://www.npmjs.com/package/wikivectors).
- [Go client](https://pkg.go.dev/github.com/wikivectors/wikivectors-go) (`github.com/wikivectors/wikivectors-go`).
- [MCP server](https://wikivectors.com/docs/mcp) for Claude, ChatGPT, Cursor and other agents.

Wikipedia text is CC BY-SA 4.0: keep the links when you show it. The code here is MIT.
