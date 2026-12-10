# WikiVectors examples

Small Python apps that use current English Wikipedia through [WikiVectors](https://wikivectors.com).
Each one is a single file. Every passage comes with its Wikipedia link and revision.

| Example | What it does |
|---|---|
| [cited-answer](cited-answer/answer.py) | Ask a question, get a short answer and its sources. When Wikipedia doesn't say, you get "No answer" with the reason. |
| [ground-any-llm](ground-any-llm/chat.py) | Give any chat model today's Wikipedia: OpenAI, OpenRouter, Groq, or a local model in Ollama or LM Studio. It searches first, then the model answers only from the paragraphs it found and cites them. |
| [watch-pages](watch-pages/watch.py) | Watch pages for edits. It prints each edit with its diff link, and can also post it to a Slack or Discord webhook. |

## Run them

```bash
pip install -r requirements.txt
export WIKIVECTORS_KEY=wv_live_...    # free key, 1,000 searches a month: https://wikivectors.com/#get-key

python cited-answer/answer.py "Who won the 2026 FIFA World Cup?"

# a local model in Ollama, no other key needed:
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=gemma3:12b
python ground-any-llm/chat.py "Who is the current UK prime minister?"

python watch-pages/watch.py "Taylor Swift" "Elon Musk"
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
- An answer costs 5.
- In watch-pages, each poll costs 1, however many pages you watch.

After the free 1,000, it's $2 per 1,000 searches, prepaid. See [pricing](https://wikivectors.com/#pricing).

## Tests

```bash
python -m unittest discover -s . -p "test_*.py"
```

They use fake clients, so they need no key and no network.

## More

- [API docs](https://wikivectors.com/docs) and the [Python client](https://pypi.org/project/wikivectors/), which also has a LangChain retriever and LlamaIndex tools.
- [JavaScript client](https://www.npmjs.com/package/wikivectors).
- [MCP server](https://wikivectors.com/docs/mcp) for Claude, ChatGPT, Cursor and other agents.

Wikipedia text is CC BY-SA 4.0: keep the links when you show it. The code here is MIT.
