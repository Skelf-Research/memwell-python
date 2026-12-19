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
