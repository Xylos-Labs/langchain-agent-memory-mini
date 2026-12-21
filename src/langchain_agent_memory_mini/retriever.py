"""Recall retriever backed by agent-memory-mini."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_memory import Memory
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class AgentMemoryRetriever(BaseRetriever):
    """Retrieve notes by BM25 or semantic recall, fully offline."""

    store: str | None = None
    limit: int = 5
    semantic: bool = False
    graph: bool = False

    def _get_relevant_documents(self, query: str, **kwargs: Any) -> list[Document]:
        memory = Memory(Path(self.store) if self.store else None)
        try:
            notes = memory.recall(
                query, limit=self.limit, semantic=self.semantic, graph=self.graph
            )
        except TypeError:
            # agent-memory-mini before graph support (<=0.8.0)
            notes = memory.recall(query, limit=self.limit, semantic=self.semantic)
        return [
            Document(
                page_content=note.get("text", ""),
                metadata={
                    "id": note.get("id"),
                    "session": note.get("session"),
                    "tags": note.get("tags", []),
                },
            )
            for note in notes
        ]
