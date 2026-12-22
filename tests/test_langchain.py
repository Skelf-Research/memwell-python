"""Offline unit and HTTPX MockTransport integration tests for MemwellVectorStore."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from memwell_client import AsyncMemwellClient, MemwellAPIError, MemwellClient

Document = pytest.importorskip("langchain_core.documents").Document
Embeddings = pytest.importorskip("langchain_core.embeddings").Embeddings


class _DummyEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("Memwell embeds on the server; client embeddings must not be called")

    def embed_query(self, text: str) -> list[float]:
        raise AssertionError("Memwell embeds on the server; client embeddings must not be called")


class FakeMemwellServer:
    """In-memory stateful fake of the memwell REST API for offline HTTPX tests."""

    def __init__(self, *, fail_add: bool = False, page_cap: int = 50) -> None:
        self.collections: dict[str, list[dict[str, Any]]] = {}
        self.next_id: dict[str, int] = {}
        self.requests: list[tuple[str, str, dict[str, str], Any]] = []
        self.fail_add = fail_add
        self.page_cap = page_cap

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        params = dict(request.url.params)
        self.requests.append((request.method, request.url.path, params, body))

        parts = request.url.path.strip("/").split("/")
        if len(parts) < 3 or parts[:2] != ["v1", "collections"]:
            return httpx.Response(404, json={"detail": "Not found"})
        col = parts[2]

        # POST /v1/collections/{col}/memories
        if len(parts) == 4 and parts[3] == "memories" and request.method == "POST":
            if self.fail_add:
                return httpx.Response(500, json={"detail": "Simulated server error"})
            if col not in self.collections:
                if params.get("create") == "true":
                    self.collections[col] = []
                    self.next_id[col] = 1
                else:
                    return httpx.Response(404, json={"detail": f"Collection '{col}' not found"})
            created: list[dict[str, Any]] = []
            for item in body["items"]:
                mem_id = self.next_id[col]
                self.next_id[col] += 1
                record = {
                    "id": mem_id,
                    "text": item["text"],
                    "metadata": dict(item.get("metadata") or {}),
                }
                if "document_id" in item:
                    record["document_id"] = item["document_id"]
                self.collections[col].append(record)
                created.append(dict(record))
            return httpx.Response(201, json={"memories": created})

        # GET /v1/collections/{col}/memories (paginated list)
        if len(parts) == 4 and parts[3] == "memories" and request.method == "GET":
            if col not in self.collections:
                return httpx.Response(404, json={"detail": f"Collection '{col}' not found"})
            limit = min(int(params.get("limit", 50)), self.page_cap)
            offset = int(params.get("offset", 0))
            items = self.collections[col]
            return httpx.Response(
                200,
                json={"memories": items[offset : offset + limit], "total": len(items)},
            )

        # GET /v1/collections/{col}/memories/{id}
        if len(parts) == 5 and parts[3] == "memories" and request.method == "GET":
            if col not in self.collections:
                return httpx.Response(404, json={"detail": f"Collection '{col}' not found"})
            mem_id = int(parts[4])
            for record in self.collections[col]:
                if record["id"] == mem_id:
                    return httpx.Response(200, json=dict(record))
            return httpx.Response(404, json={"detail": f"Memory {mem_id} not found"})

        # POST /v1/collections/{col}/search
        if len(parts) == 4 and parts[3] == "search" and request.method == "POST":
            if col not in self.collections:
                return httpx.Response(404, json={"detail": f"Collection '{col}' not found"})
            query = body["query"].lower()
            k = body["k"]
            mode = body["mode"]
            flt = body.get("filter") or {}
            matches: list[dict[str, Any]] = []
            for record in self.collections[col]:
                meta = record.get("metadata") or {}
                if any(meta.get(fk) != fv for fk, fv in flt.items()):
                    continue
                q_tokens = set(query.split())
                t_tokens = set(record["text"].lower().split())
                overlap = len(q_tokens & t_tokens)
                if mode == "vector":
                    score = round((overlap / max(len(q_tokens), 1)), 4)
                elif mode == "keyword":
                    score = float(overlap * 2.5)
                else:
                    # Hybrid RRF-style score (small positive value, not cosine similarity)
                    score = round(1.0 / (60 + max(1, 5 - overlap)), 6)
                matches.append(
                    {
                        "id": record["id"],
                        "text": record["text"],
                        "metadata": dict(meta),
                        "score": score,
                    }
                )
            matches.sort(key=lambda r: (-r["score"], r["id"]))
            return httpx.Response(200, json={"results": matches[:k]})

        # POST /v1/collections/{col}/delete
        if len(parts) == 4 and parts[3] == "delete" and request.method == "POST":
            if col not in self.collections:
                return httpx.Response(404, json={"detail": f"Collection '{col}' not found"})
            ids_to_del = set(body.get("ids") or [])
            flt = body.get("filter") or {}
            kept: list[dict[str, Any]] = []
            deleted = 0
            for record in self.collections[col]:
                meta = record.get("metadata") or {}
                id_match = record["id"] in ids_to_del
                flt_match = all(meta.get(fk) == fv for fk, fv in flt.items())
                if id_match or (flt and flt_match):
                    deleted += 1
                else:
                    kept.append(record)
            self.collections[col] = kept
            return httpx.Response(200, json={"deleted": deleted})

        return httpx.Response(404, json={"detail": "Unsupported endpoint"})


def test_sync_add_search_round_trip_and_server_ids():
    from memwell_client.langchain import MemwellVectorStore

    server = FakeMemwellServer()
    with MemwellClient("http://mw.test", transport=httpx.MockTransport(server.handler)) as client:
        store = MemwellVectorStore(client, "notes")
        assert store.embeddings is None
        assert store.add_texts([]) == []
        assert server.requests == []

        meta0 = {"kind": "preference"}
        meta1 = {"kind": "fact"}
        ids = store.add_texts(
            ["User prefers dark mode", "User is learning Rust"],
            metadatas=[meta0, meta1],
        )
        assert ids == ["1", "2"]
        # Caller metadata dicts must not be mutated.
        assert meta0 == {"kind": "preference"}
        assert meta1 == {"kind": "fact"}

        # Verify chunk=False and create=true sent to memwell.
        method, path, params, body = server.requests[0]
        assert (method, path, params) == (
            "POST",
            "/v1/collections/notes/memories",
            {"create": "true"},
        )
        assert body["chunk"] is False
        assert body["items"] == [
            {"text": "User prefers dark mode", "metadata": {"kind": "preference"}},
            {"text": "User is learning Rust", "metadata": {"kind": "fact"}},
        ]

        hits = store.similarity_search_with_score("learning Rust", k=1)
        assert len(hits) == 1
        doc, score = hits[0]
        assert isinstance(doc, Document)
        assert doc.page_content == "User is learning Rust"
        assert doc.id == "2"
        assert doc.metadata == {"kind": "fact", "memwell_id": 2}
        assert isinstance(score, float) and score > 0

        docs = store.similarity_search("dark mode", k=2)
        assert docs[0].page_content == "User prefers dark mode"
        assert docs[0].id == "1"


def test_custom_ids_partial_ids_and_conflicts():
    from memwell_client.langchain import MemwellVectorStore

    server = FakeMemwellServer()
    with MemwellClient("http://mw.test", transport=httpx.MockTransport(server.handler)) as client:
        store = MemwellVectorStore(client, "notes")

        # Custom ids stored in metadata["lc_id"] while server memwell_id stays authoritative.
        spoofed = {"tag": "v1", "memwell_id": 9999}
        returned = store.add_texts(
            ["Alpha text", "Beta text"], metadatas=[spoofed, {"tag": "v2"}], ids=["doc-a", "doc-b"]
        )
        assert returned == ["doc-a", "doc-b"]
        assert spoofed == {"tag": "v1", "memwell_id": 9999}

        # Server payload must strip spoofed memwell_id and include lc_id.
        sent_items = server.requests[0][3]["items"]
        assert sent_items[0]["metadata"] == {"tag": "v1", "lc_id": "doc-a"}
        assert sent_items[1]["metadata"] == {"tag": "v2", "lc_id": "doc-b"}

        found = store.similarity_search("Alpha text", k=1)
        assert found[0].id == "1"
        assert found[0].metadata == {"tag": "v1", "lc_id": "doc-a", "memwell_id": 1}

        # Partial ids (e.g. from add_documents where only some docs have ids) mix lc_id and server IDs.
        mixed = store.add_documents(
            [Document(page_content="Gamma", id="doc-c"), Document(page_content="Delta")]
        )
        assert mixed == ["doc-c", "4"]

        # Validation & conflict checks.
        with pytest.raises(ValueError, match="metadatas"):
            store.add_texts(["x", "y"], metadatas=[{"a": 1}])
        with pytest.raises(ValueError, match="ids"):
            store.add_texts(["x", "y"], ids=["only-one"])
        with pytest.raises(ValueError, match="[Dd]uplicate"):
            store.add_texts(["x", "y"], ids=["dup", "dup"])
        with pytest.raises(ValueError, match="non-empty"):
            store.add_texts(["x"], ids=[""])
        with pytest.raises(ValueError, match="lc_id"):
            store.add_texts(["x"], metadatas=[{"lc_id": "other"}], ids=["mine"])
        with pytest.raises(ValueError, match="lc_id"):
            store.add_texts(["x"], metadatas=[{"lc_id": "stray"}])
        with pytest.raises(ValueError, match="chunk"):
            store.add_texts(["x"], ids=["c1"], chunk=True)

        # create=False does not pass create=true and propagates 404 on missing collection.
        no_create = MemwellVectorStore(client, "nonexistent", create=False)
        with pytest.raises(MemwellAPIError) as err:
            no_create.add_texts(["should fail"])
        assert err.value.status_code == 404


def test_numeric_custom_id_vs_generated_server_id_conflicts():
    from memwell_client.langchain import MemwellVectorStore

    server = FakeMemwellServer(page_cap=1)  # Exercise multi-page pagination in get_by_ids.
    with MemwellClient("http://mw.test", transport=httpx.MockTransport(server.handler)) as client:
        store = MemwellVectorStore(client, "notes")
        # Server id=1 has custom lc_id="doc-a".
        assert store.add_texts(["First memory"], ids=["doc-a"]) == ["doc-a"]
        # Server id=2 has numeric custom lc_id="1" (collides with server id 1!).
        assert store.add_texts(["Second memory"], ids=["1"]) == ["1"]
        # Server id=3 has no custom id (server-generated ID "3").
        assert store.add_texts(["Third memory"]) == ["3"]

        # Both matches are on different pages. A collision must not remove either record.
        with pytest.raises(ValueError, match="Ambiguous"):
            store.get_by_ids(["1"])
        with pytest.raises(ValueError, match="Ambiguous"):
            store.delete(["3", "1"])
        assert len(server.collections["notes"]) == 3
        docs = store.get_by_ids(["2", "doc-a", "3", "missing", "3"])
        assert [d.page_content for d in docs] == ["Second memory", "First memory", "Third memory"]
        assert store.delete(filter={"lc_id": "1"})
        assert store.delete(["3", "doc-a"])
        assert not server.collections["notes"]


def test_exact_filters_retriever_and_delete_filters():
    from memwell_client.langchain import MemwellVectorStore

    server = FakeMemwellServer()
    with MemwellClient("http://mw.test", transport=httpx.MockTransport(server.handler)) as client:
        store = MemwellVectorStore(client, "notes")
        store.add_texts(
            ["Prefers aisle seats", "Prefers window seats", "Temporary note"],
            metadatas=[
                {"kind": "pref", "user": "alice"},
                {"kind": "pref", "user": "bob"},
                {"kind": "temp", "user": "alice"},
            ],
        )

        # Exact filter passthrough on similarity_search_with_score and as_retriever.
        flt = {"kind": "pref", "user": "alice"}
        hits = store.similarity_search_with_score("seats", k=4, filter=flt)
        assert [d.page_content for d, _ in hits] == ["Prefers aisle seats"]
        assert server.requests[-1][3]["filter"] == {"kind": "pref", "user": "alice"}

        retriever = store.as_retriever(
            search_kwargs={"k": 2, "filter": {"kind": "pref", "user": "bob"}}
        )
        docs = retriever.invoke("seats")
        assert [d.page_content for d in docs] == ["Prefers window seats"]
        assert server.requests[-1][3]["filter"] == {"kind": "pref", "user": "bob"}
        assert server.requests[-1][3]["k"] == 2

        # Filter-only delete passes filter exactly; empty ids returns True without HTTP request.
        count_before = len(server.requests)
        assert store.delete(ids=[]) is True
        assert len(server.requests) == count_before

        assert store.delete(filter={"kind": "temp"}) is True
        assert server.requests[-1][3] == {"ids": [], "filter": {"kind": "temp"}}
        assert store.get_by_ids(["3"]) == []

        with pytest.raises(ValueError, match="ids or"):
            store.delete()
        with pytest.raises(ValueError, match="separately"):
            store.delete(ids=["1"], filter={"kind": "pref"})
        assert len(server.collections["notes"]) == 2


def test_relevance_scores_only_in_vector_mode():
    from memwell_client.langchain import MemwellVectorStore

    server = FakeMemwellServer()
    with MemwellClient("http://mw.test", transport=httpx.MockTransport(server.handler)) as client:
        hybrid_store = MemwellVectorStore(client, "notes", mode="hybrid")
        hybrid_store.add_texts(["Rust systems programming", "Cooking pasta recipes"])

        with pytest.raises(NotImplementedError):
            hybrid_store.similarity_search_with_relevance_scores("Rust programming")

        keyword_store = MemwellVectorStore(client, "notes", mode="keyword")
        with pytest.raises(NotImplementedError):
            keyword_store.similarity_search_with_relevance_scores("Rust programming")

        vector_store = MemwellVectorStore(client, "notes", mode="vector")
        scored = vector_store.similarity_search_with_relevance_scores(
            "Rust programming", k=2, score_threshold=0.75
        )
        assert [d.page_content for d, _ in scored] == ["Rust systems programming"]
        assert scored[0][1] == 1.0
        normalize = vector_store._select_relevance_score_fn()
        assert [normalize(value) for value in (-1, 0, 1)] == [0.0, 0.5, 1.0]

        # Retriever with similarity_score_threshold works in vector mode.
        retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": 0.75, "k": 2},
        )
        assert [d.page_content for d in retriever.invoke("Rust programming")] == [
            "Rust systems programming"
        ]

        # Per-call mode override to hybrid still refuses relevance scores.
        with pytest.raises(NotImplementedError):
            vector_store.similarity_search_with_relevance_scores("Rust", mode="hybrid")

        with pytest.raises(ValueError, match="mode"):
            MemwellVectorStore(client, "notes", mode="invalid")  # type: ignore[arg-type]


def test_async_client_sync_fallback_and_dual_clients():
    from memwell_client.langchain import MemwellVectorStore

    server = FakeMemwellServer(page_cap=1)

    async def exercise():
        # 1. Pure AsyncMemwellClient passed as client.
        async with AsyncMemwellClient(
            "http://mw.test", transport=httpx.MockTransport(server.handler)
        ) as aclient:
            store = MemwellVectorStore(aclient, "anotes", mode="vector")
            with pytest.raises(TypeError, match="MemwellClient"):
                store.add_texts(["sync must fail on async-only store"])

            ids = await store.aadd_texts(
                ["Async Rust guide", "Async Python guide"],
                metadatas=[{"lang": "rust"}, {"lang": "python"}],
                ids=["r1", "p1"],
            )
            assert ids == ["r1", "p1"]

            hits = await store.asimilarity_search_with_score(
                "Rust guide", k=2, filter={"lang": "rust"}
            )
            assert len(hits) == 1
            assert hits[0][0].id == "1"
            assert hits[0][0].metadata == {"lang": "rust", "lc_id": "r1", "memwell_id": 1}

            rel = await store.asimilarity_search_with_relevance_scores(
                "Rust guide", k=2, score_threshold=0.8
            )
            assert [d.id for d, _ in rel] == ["1"]

            retriever_docs = await store.as_retriever(
                search_kwargs={"k": 1, "filter": {"lang": "python"}}
            ).ainvoke("Python guide")
            assert [d.id for d in retriever_docs] == ["2"]

            fetched = await store.aget_by_ids(["p1", "r1", "missing"])
            assert {d.id for d in fetched} == {"r1", "p1"}

            with pytest.raises(ValueError, match="separately"):
                await store.adelete(["r1"], filter={"lang": "python"})
            assert await store.adelete(["r1"]) is True
            assert [d.id for d in await store.aget_by_ids(["r1", "p1"])] == ["p1"]

            # Closing store must NOT close caller-owned async client.
            await store.aclose()
            assert not aclient._http.is_closed

        # 2. Sync-only client still supports async methods via executor without opening a new client.
        with MemwellClient(
            "http://mw.test", transport=httpx.MockTransport(server.handler)
        ) as sclient:
            sync_store = MemwellVectorStore(sclient, "snotes")
            s_ids = await sync_store.aadd_texts(["Sync fallback text"])
            assert s_ids == ["1"]
            s_docs = await sync_store.asimilarity_search("fallback", k=1)
            assert s_docs[0].page_content == "Sync fallback text"
            assert len(await sync_store.aget_by_ids(["1"])) == 1
            assert await sync_store.adelete(["1"]) is True

        # 3. Dual sync + async clients route cleanly and respect ownership.
        sclient = MemwellClient("http://mw.test", transport=httpx.MockTransport(server.handler))
        aclient = AsyncMemwellClient(
            "http://mw.test", transport=httpx.MockTransport(server.handler)
        )
        try:
            dual = MemwellVectorStore(sclient, "dual", async_client=aclient)
            assert dual.add_texts(["Dual sync item"]) == ["1"]
            assert [d.page_content for d in await dual.asimilarity_search("Dual", k=1)] == [
                "Dual sync item"
            ]
            await dual.aclose()
            assert not sclient._http.is_closed and not aclient._http.is_closed
        finally:
            sclient.close()
            await aclient.aclose()

    asyncio.run(exercise())


def test_from_texts_afrom_texts_and_ownership(monkeypatch):
    from memwell_client.langchain import MemwellVectorStore

    server = FakeMemwellServer()

    # 1. from_texts with caller-owned client ignores embedding and does not close caller client.
    with MemwellClient("http://mw.test", transport=httpx.MockTransport(server.handler)) as client:
        store = MemwellVectorStore.from_texts(
            ["From texts"],
            embedding=_DummyEmbeddings(),
            client=client,
            collection="c1",
        )
        assert store.similarity_search("From", k=1)[0].page_content == "From texts"
        store.close()
        assert not client._http.is_closed

        # from_documents works with or without embedding.
        doc_store = MemwellVectorStore.from_documents(
            [Document(page_content="From doc", metadata={"src": "test"}, id="d1")],
            client=client,
            collection="c2",
        )
        assert doc_store.get_by_ids(["d1"])[0].page_content == "From doc"

        with pytest.raises(ValueError, match="client"):
            MemwellVectorStore.from_texts(
                ["Bad combo"], client=client, collection="c1", base_url="http://other.test"
            )

    # 2. from_texts creating its own client owns and closes it on context exit.
    with MemwellVectorStore.from_texts(
        ["Owned sync"],
        collection="owned-sync",
        base_url="http://mw.test",
        transport=httpx.MockTransport(server.handler),
    ) as owned_store:
        assert owned_store._owns_client is True
        assert not owned_store._client._http.is_closed
    assert owned_store._client._http.is_closed

    # 3. from_texts closes its owned client when add_texts raises an API error.
    failing = FakeMemwellServer(fail_add=True)
    closed_sync = 0
    orig_close = MemwellClient.close

    def tracked_close(self):
        nonlocal closed_sync
        closed_sync += 1
        orig_close(self)

    monkeypatch.setattr(MemwellClient, "close", tracked_close)
    with pytest.raises(MemwellAPIError):
        MemwellVectorStore.from_texts(
            ["Boom"],
            collection="fail",
            base_url="http://mw.test",
            transport=httpx.MockTransport(failing.handler),
        )
    assert closed_sync == 1
    monkeypatch.setattr(MemwellClient, "close", orig_close)

    # Caller-owned client stays open even when from_texts fails.
    with MemwellClient("http://mw.test", transport=httpx.MockTransport(failing.handler)) as client:
        with pytest.raises(MemwellAPIError):
            MemwellVectorStore.from_texts(["Boom"], client=client, collection="fail")
        assert not client._http.is_closed

    # 4. afrom_texts / afrom_documents ownership and error cleanup.
    async def check_async():
        async with await MemwellVectorStore.afrom_texts(
            ["Owned async"],
            embedding=_DummyEmbeddings(),
            collection="owned-async",
            base_url="http://mw.test",
            transport=httpx.MockTransport(server.handler),
        ) as astore:
            assert astore._owns_async_client is True
            assert not astore._async_client._http.is_closed
            docs = await astore.asimilarity_search("Owned", k=1)
            assert docs[0].page_content == "Owned async"
        assert astore._async_client._http.is_closed

        # Passing AsyncMemwellClient to sync from_texts raises TypeError.
        async with AsyncMemwellClient(
            "http://mw.test", transport=httpx.MockTransport(server.handler)
        ) as aclient:
            with pytest.raises(TypeError, match="afrom_texts"):
                MemwellVectorStore.from_texts(["Nope"], client=aclient, collection="bad")  # type: ignore[arg-type]

            doc_astore = await MemwellVectorStore.afrom_documents(
                [Document(page_content="Async doc", id="ad1")],
                client=aclient,
                collection="owned-async-2",
            )
            assert (await doc_astore.aget_by_ids(["ad1"]))[0].page_content == "Async doc"
            await doc_astore.aclose()
            assert not aclient._http.is_closed

        # Owned async client closes on failure during afrom_texts.
        closed_async = 0
        orig_aclose = AsyncMemwellClient.aclose

        async def tracked_aclose(self):
            nonlocal closed_async
            closed_async += 1
            await orig_aclose(self)

        monkeypatch.setattr(AsyncMemwellClient, "aclose", tracked_aclose)
        with pytest.raises(MemwellAPIError):
            await MemwellVectorStore.afrom_texts(
                ["Boom"],
                collection="fail-async",
                base_url="http://mw.test",
                transport=httpx.MockTransport(failing.handler),
            )
        assert closed_async == 1
        monkeypatch.setattr(AsyncMemwellClient, "aclose", orig_aclose)

    asyncio.run(check_async())
