"""Chat message history backed by agent-memory-mini."""

from __future__ import annotations

import json
from pathlib import Path

from agent_memory import Memory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

_TAG = "langchain-chat"


class AgentMemoryChatMessageHistory(BaseChatMessageHistory):
    """Local-first chat history stored in an agent-memory-mini store.

    Each message is one note tagged ``langchain-chat`` in the given
    session, so the same store stays readable with the
    ``agent-memory`` CLI. No server, no API key.
    """

    def __init__(
        self,
        session_id: str = "default",
        *,
        store: str | Path | None = None,
    ) -> None:
        self.session_id = session_id
        self._memory = Memory(store, session=session_id)

    @property
    def messages(self) -> list[BaseMessage]:
        records = self._memory.list(session=self.session_id, tag=_TAG)
        dicts = []
        for record in records:
            try:
                dicts.append(json.loads(record["text"]))
            except (ValueError, KeyError):
                continue
        return messages_from_dict(dicts)

    def add_message(self, message: BaseMessage) -> None:
        self._memory.remember(
            json.dumps(message_to_dict(message)),
            tags=[_TAG],
            session=self.session_id,
        )

    def clear(self) -> None:
        # Delete only this session's langchain-chat notes; other
        # notes in the shared store stay untouched.
        for record in self._memory.list(session=self.session_id, tag=_TAG):
            self._memory.delete(record["id"])
