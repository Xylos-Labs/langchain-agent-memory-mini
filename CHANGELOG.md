# Changelog

## [0.1.1] - 2026-12-24

- `clear()` now deletes this session's `langchain-chat` notes for real (was a no-op). Requires agent-memory-mini>=0.12.0 for `Memory.delete()`. Created by Umesh Tharuka Malaviarachchi at Histic and Xylos Labs.

## [0.1.0] - 2026-12-21

### Added

- AgentMemoryChatMessageHistory - LangChain chat history backed by agent-memory-mini, local-first, no server, no API key.
- AgentMemoryRetriever - recall over agent-memory-mini notes as LangChain Documents, with BM25, semantic and graph modes.
