"""Runs against a real memwell server when MEMWELL_URL is set; skipped otherwise."""

import os
import uuid

import pytest

from memwell_client import MemwellAPIError, MemwellClient

pytestmark = pytest.mark.skipif(not os.environ.get("MEMWELL_URL"), reason="MEMWELL_URL not set")


def test_round_trip():
    name = f"it-{uuid.uuid4().hex[:8]}"
    with MemwellClient() as c:
        assert c.health()["status"] == "ok"
        c.create_collection(name)
        try:
            added = c.add(
                name,
                [
                    {"text": "Priya is planning a trip to Lisbon in May", "document_id": "chat-1"},
                    {"text": "Priya prefers aisle seats", "metadata": {"kind": "preference"}},
                ],
            )
            assert len(added) == 2
            results = c.search(name, "trip to Lisbon", k=1)
            assert "Lisbon" in results[0]["text"]
            pref = c.search(name, "seats", mode="keyword", filter={"kind": "preference"})
            assert [r["text"] for r in pref] == ["Priya prefers aisle seats"]
            updated = c.update_metadata(name, added[1]["id"], {"pinned": True})
            assert updated["metadata"] == {"kind": "preference", "pinned": True}
            assert c.list_memories(name, document_id="chat-1")["total"] == 1
            assert c.delete_document(name, "chat-1") == 1
            assert c.get_collection(name)["count"] == 1
        finally:
            c.delete_collection(name)
        with pytest.raises(MemwellAPIError):
            c.get_collection(name)


def test_langchain_round_trip():
    pytest.importorskip("langchain_core")
    from memwell_client.langchain import MemwellVectorStore

    name = f"it-lc-{uuid.uuid4().hex[:8]}"
    with MemwellClient() as c:
        try:
            store = MemwellVectorStore(c, name, create=True)
            ids = store.add_texts(
                ["Priya is planning a trip to Lisbon in May", "Priya prefers aisle seats"],
                metadatas=[{"kind": "plan"}, {"kind": "preference"}],
                ids=["plan-1", "pref-1"],
            )
            assert ids == ["plan-1", "pref-1"]
            docs = store.as_retriever(
                search_kwargs={"k": 1, "filter": {"kind": "preference"}}
            ).invoke("seats")
            assert [d.metadata["lc_id"] for d in docs] == ["pref-1"]
            assert docs[0].id == str(docs[0].metadata["memwell_id"])
            with pytest.raises(ValueError, match="separately"):
                store.delete(ids=["1"], filter={"kind": "preference"})
            assert c.get_collection(name)["count"] == 2
            assert [d.id for d in store.get_by_ids(["plan-1"])] == ["plan-1"]
            assert store.delete(["plan-1", "pref-1"]) is True
            assert store.get_by_ids(["plan-1", "pref-1"]) == []
        finally:
            c.delete_collection(name)
