# langchain-agent-memory-mini

LangChain integration for [agent-memory-mini](https://github.com/Xylos-Labs/agent-memory-mini):
local-first agent memory, no server, no API key, no GPU.

## Install

```bash
pip install langchain-agent-memory-mini
```

## Chat history

```python
from langchain_agent_memory_mini import AgentMemoryChatMessageHistory

history = AgentMemoryChatMessageHistory(session_id="my-agent")
```

Use it anywhere LangChain expects a `BaseChatMessageHistory`, for
example with `RunnableWithMessageHistory`. Messages are stored as
notes in the agent-memory-mini store, readable with the
`agent-memory` CLI.

## Retriever

```python
from langchain_agent_memory_mini import AgentMemoryRetriever

retriever = AgentMemoryRetriever(limit=5, semantic=True)
docs = retriever.invoke("login policy")
```

Recall is BM25 or TF-IDF semantic, computed locally. Set
`graph=True` to expand results with memory-graph neighbours.

MIT licensed. Created by Umesh Tharuka Malaviarachchi at Xylos Labs.
