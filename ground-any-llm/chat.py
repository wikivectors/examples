"""Give any chat model current Wikipedia: search first, then answer only from what was found.

Works with any OpenAI-style chat API: OpenAI, OpenRouter, Groq, Together, or a local
model in Ollama or LM Studio. No extra packages beyond the wikivectors client.

    pip install wikivectors
    export WIKIVECTORS_KEY=wv_live_...   # free key: https://wikivectors.com/#get-key

    # a local model in Ollama (no key needed):
    export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=gemma3:12b
    # or OpenAI:
    export LLM_BASE_URL=https://api.openai.com/v1 LLM_API_KEY=sk-... LLM_MODEL=<a model name>

    python chat.py "Who is the current UK prime minister?"
    python chat.py            # no question: chat in a loop

Why: a model only knows what was on the web when it was trained. The paragraphs here
come from English Wikipedia as it is now (updated within the hour), each with a link.
"""
import json
import os
import sys
import urllib.request

from wikivectors import WikiVectors

SYSTEM = (
    "Answer using only the numbered Wikipedia paragraphs below. Cite them like [1] or [2][3]. "
    "If they don't answer the question, say you don't know. Keep it short.\n\n"
)


def context_for(wv, question, limit=6):
    """The best paragraphs for the question, numbered, and the list of sources."""
    results = wv.search(question, limit=limit)
    lines = []
    for i, r in enumerate(results, 1):
        where = r["title"] + (" > " + r["section"] if r.get("section") else "")
        lines.append(f"[{i}] {where} (edited {r.get('revised_at', '')[:10]}):\n{r['text']}")
    return "\n\n".join(lines), results


def ask_llm(messages, base_url=None, api_key=None, model=None):
    base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    api_key = api_key or os.environ.get("LLM_API_KEY", "none")  # local servers ignore it
    model = model or os.environ.get("LLM_MODEL")
    if not model:
        raise SystemExit("Set LLM_MODEL to your model's name, e.g. gemma3:12b in Ollama.")
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps({"model": model, "messages": messages, "temperature": 0}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)["choices"][0]["message"]["content"].strip()


def answer(question, wv, llm=ask_llm):
    context, results = context_for(wv, question)
    reply = llm([
        {"role": "system", "content": SYSTEM + context},
        {"role": "user", "content": question},
    ])
    sources = [f"  [{i}] {r['title']}: {r['permalink']}" for i, r in enumerate(results, 1)]
    return reply + "\n\nSources (Wikipedia, CC BY-SA 4.0):\n" + "\n".join(sources)


def main(argv, wv=None, llm=ask_llm, out=sys.stdout):
    wv = wv or WikiVectors()  # reads WIKIVECTORS_KEY
    if len(argv) > 1:
        print(answer(" ".join(argv[1:]), wv, llm), file=out)
        return 0
    while True:
        try:
            q = input("\nAsk> ").strip()
        except (EOFError, KeyboardInterrupt):
            return 0
        if q:
            print(answer(q, wv, llm), file=out)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
