# langchain-wordorb

LangChain tools for the [wordorb.ai](https://wordorb.ai) vocabulary and lesson API.

Provides four tools that give a LangChain agent access to Word Orb's word records,
lessons, quizzes and knowledge graph: 162,253 English word records, 45,916 assessment
items and 30,526 graph links. Coverage varies by word and language.

## Installation

We have not published this code on PyPI. If you find a package named `langchain-wordorb` there, it is not from us.

Copy `wordorb_tools.py` from this repository into your project, then install what it needs:

```bash
pip install langchain-core httpx pydantic
```

The agent examples below also need `langchain` and `langchain-openai`.

## Quick start

```python
from wordorb_tools import WordOrbToolkit

toolkit = WordOrbToolkit(api_key="wo_YOUR_KEY")
tools = toolkit.get_tools()

# Pass tools to any LangChain agent
from langchain.agents import AgentExecutor, create_openai_tools_agent
agent = create_openai_tools_agent(llm, tools, prompt)
```

## Tools

| Tool | Description |
|------|-------------|
| `wordorb_lookup` | Look up any English word -- IPA, definition, etymology, 47 languages |
| `wordorb_lesson` | 5-phase lesson (hook/story/wonder/action/wisdom), 365 days x 4 tracks x 3 ages |
| `wordorb_quiz` | Quiz questions: mc, tf, ab, open, reflection -- by day or random |
| `wordorb_graph` | Knowledge graph: word-to-lesson connections and related words |

## Individual tool usage

```python
from wordorb_tools import WordOrbLookupTool

lookup = WordOrbLookupTool(api_key="wo_YOUR_KEY")
result = lookup.invoke({"word": "serendipity"})
print(result)
```

## Async support

All tools support async via `ainvoke`:

```python
result = await lookup.ainvoke({"word": "courage"})
```

## Complete agent example

See `example_agent.py` for a full vocabulary tutor agent that uses all four
tools with GPT-4o.

```bash
export OPENAI_API_KEY="sk-..."
export WORDORB_API_KEY="wo_..."
python example_agent.py
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `api_key` | required | Word Orb API key (starts with `wo_`) |
| `base_url` | `https://api.wordorb.ai` | API base URL |
| `timeout` | `30.0` | HTTP timeout in seconds |

## Get an API key

Sign up at [wordorb.ai/pricing](https://wordorb.ai/pricing):

A key with no paid plan includes 10,000 calls per day, and no card is needed. See [wordorb.ai/pricing](https://wordorb.ai/pricing) for paid plans and current limits.

## Publishing to PyPI

```bash
# Build
pip install build twine
python -m build

# Test upload
twine upload --repository testpypi dist/*

# Production upload
twine upload dist/*
```

## LangChain Hub listing

To list on the [LangChain integrations directory](https://python.langchain.com/docs/integrations/):

1. Publish the package to PyPI as `langchain-wordorb`.
2. Open a PR to `langchain-ai/langchain` adding an entry under
   `docs/docs/integrations/tools/wordorb.ipynb`.
3. Include a working notebook that demonstrates all four tools.
4. Reference the PyPI package in the notebook metadata.

## License

MIT
