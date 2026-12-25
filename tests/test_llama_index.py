"""Offline tests against the real optional LlamaIndex retriever framework."""

import asyncio
import json
import threading

import httpx
import pytest

from memwell_client import AsyncMemwellClient, MemwellAPIError, MemwellClient

schema = pytest.importorskip("llama_index.core.schema")
from memwell_client.llama_index import MemwellRetriever  # noqa: E402

HIT = {
    "id": 7,
    "text": "A remembered fact",
    "metadata": {"kind": "fact"},
    "document_id": "doc-1",
    "score": 3.5,
}


def test_mapping_and_forwarding():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"results": [HIT]})

    with MemwellClient("http://sync.test", transport=httpx.MockTransport(handler)) as client:
        retriever = MemwellRetriever(client, "notes", k=2, mode="keyword", filter={"kind": "fact"})
        hits = retriever.retrieve(schema.QueryBundle(query_str="remember", embedding=[999.0]))
        assert isinstance(hits[0], schema.NodeWithScore)
        assert isinstance(hits[0].node, schema.TextNode)
        assert hits[0].node.id_ == "7"
        assert hits[0].node.text == HIT["text"]
        assert hits[0].score == 3.5
        assert hits[0].node.metadata == {
            "kind": "fact",
            "document_id": "doc-1",
            "collection": "notes",
        }
        assert requests[0].url.path == "/v1/collections/notes/search"
        assert json.loads(requests[0].content) == {
            "query": "remember",
            "k": 2,
            "mode": "keyword",
            "filter": {"kind": "fact"},
        }
        original = {**HIT, "metadata": {"collection": "spoof", "document_id": "spoof"}}
        converted = retriever._nodes([original])
        assert converted[0].node.metadata == {"collection": "notes", "document_id": "doc-1"}
        assert original["metadata"] == {"collection": "spoof", "document_id": "spoof"}
        assert not client._http.is_closed


def test_async_client_and_thread_fallback():
    async def exercise():
        loop_thread = threading.get_ident()
        sync_threads = []
        async_requests = []

        def sync_handler(request):
            sync_threads.append(threading.get_ident())
            assert request.url.host == "sync.test"
            assert request.headers["authorization"] == "Bearer sync-key"
            return httpx.Response(200, json={"results": [HIT]})

        async def async_handler(request):
            async_requests.append(request)
            return httpx.Response(200, json={"results": [HIT]})

        with MemwellClient(
            "http://sync.test", api_key="sync-key", transport=httpx.MockTransport(sync_handler)
        ) as client:
            async with AsyncMemwellClient(
                "http://async.test", transport=httpx.MockTransport(async_handler)
            ) as async_client:
                retriever = MemwellRetriever(
                    client,
                    "notes",
                    k=3,
                    mode="vector",
                    filter={"kind": "fact"},
                    async_client=async_client,
                )
                assert (await retriever.aretrieve("query"))[0].score == 3.5
                assert not sync_threads
                assert async_requests[0].url.host == "async.test"
                assert json.loads(async_requests[0].content) == {
                    "query": "query",
                    "k": 3,
                    "mode": "vector",
                    "filter": {"kind": "fact"},
                }
                fallback = MemwellRetriever(client, "notes")
                assert (await fallback.aretrieve("query"))[0].node.id_ == "7"
                assert len(sync_threads) == 1
                assert sync_threads[0] != loop_thread
                assert not async_client._http.is_closed

    asyncio.run(exercise())


@pytest.mark.parametrize("status", [200, 503])
def test_empty_and_errors(status):
    def handler(request):
        return httpx.Response(status, json={"results": [], "detail": "unavailable"})

    with MemwellClient("http://mw.test", transport=httpx.MockTransport(handler)) as client:
        retriever = MemwellRetriever(client, "notes")
        if status == 200:
            assert retriever.retrieve("query") == []
            assert asyncio.run(retriever.aretrieve("query")) == []
        else:
            with pytest.raises(MemwellAPIError):
                retriever.retrieve("query")
            with pytest.raises(MemwellAPIError):
                asyncio.run(retriever.aretrieve("query"))


def test_async_client_empty_and_errors():
    async def exercise():
        for status in (200, 503):

            async def handler(request):
                return httpx.Response(status, json={"results": [], "detail": "unavailable"})

            with MemwellClient("http://unused.test") as client:
                async with AsyncMemwellClient(
                    "http://mw.test", transport=httpx.MockTransport(handler)
                ) as async_client:
                    retriever = MemwellRetriever(client, "notes", async_client=async_client)
                    if status == 200:
                        assert await retriever.aretrieve("query") == []
                    else:
                        with pytest.raises(MemwellAPIError):
                            await retriever.aretrieve("query")

    asyncio.run(exercise())
