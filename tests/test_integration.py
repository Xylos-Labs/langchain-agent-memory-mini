from langchain_core.messages import AIMessage, HumanMessage

from langchain_agent_memory_mini import (
    AgentMemoryChatMessageHistory,
    AgentMemoryRetriever,
)


def test_chat_history_roundtrip(tmp_path):
    store = tmp_path / "memory.jsonl"
    history = AgentMemoryChatMessageHistory("s1", store=store)
    history.add_message(HumanMessage(content="hello"))
    history.add_message(AIMessage(content="hi there"))
    messages = AgentMemoryChatMessageHistory("s1", store=store).messages
    assert [m.content for m in messages] == ["hello", "hi there"]
    assert AgentMemoryChatMessageHistory("other", store=store).messages == []


def test_retriever_recall(tmp_path):
    from agent_memory import Memory

    store = tmp_path / "memory.jsonl"
    Memory(store).remember("login attempts limited to 3", tags=["auth"])
    Memory(store).remember("deploy on fridays", tags=["ops"])
    docs = AgentMemoryRetriever(store=str(store)).invoke("login")
    assert docs and "login" in docs[0].page_content
    assert docs[0].metadata["tags"] == ["auth"]


def test_clear_deletes_only_own_session_chat_notes(tmp_path):
    from agent_memory import Memory

    store = tmp_path / "memory.jsonl"
    history = AgentMemoryChatMessageHistory("s1", store=store)
    history.add_message(HumanMessage(content="hello"))
    Memory(store, session="s1").remember("cli note", session="s1")
    AgentMemoryChatMessageHistory("s2", store=store).add_message(
        HumanMessage(content="other session")
    )
    history.clear()
    assert history.messages == []
    remaining = Memory(store).list()
    assert [r["text"] for r in remaining if "cli note" in r["text"]]
    assert AgentMemoryChatMessageHistory("s2", store=store).messages
