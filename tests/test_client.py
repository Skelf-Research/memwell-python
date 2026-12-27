import asyncio
import json
import subprocess
import sys

import httpx
import pytest

from memwell_client import AsyncMemwellClient, MemwellAPIError, MemwellClient


def make_handler(log):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        log.append(
            (
                request.method,
                request.url.path,
                dict(request.url.params),
                body,
                request.headers.get("authorization"),
            )
        )
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if path.endswith("/memories") and request.method == "POST":
            return httpx.Response(201, json={"memories": [{"id": 1, **body["items"][0]}]})
        if path.endswith("/search"):
            return httpx.Response(200, json={"results": [{"id": 1, "text": "hit", "score": 1.0}]})
        if path.endswith("/delete"):
            return httpx.Response(200, json={"deleted": 2})
        if "/memories/" in path and request.method == "DELETE":
            return httpx.Response(200, json={"deleted": 1})
        if path == "/v1/collections/missing":
            return httpx.Response(404, json={"detail": "Collection 'missing' not found"})
        return httpx.Response(200, json={"collections": []})

    return handler


def test_sync_requests_match_the_api():
    log = []
    with MemwellClient(
        "http://mw.test/", api_key="k", transport=httpx.MockTransport(make_handler(log))
    ) as c:
        assert c.health() == {"status": "ok"}
        assert c.add("notes", "hello", create=True)[0]["text"] == "hello"
        assert (
            c.search("notes", "hi", k=3, mode="keyword", filter={"user": "a"})[0]["text"] == "hit"
        )
        assert c.delete_document("notes", "doc-1") == 2
        assert c.list_collections() == []

    assert log[1][:4] == (
        "POST",
        "/v1/collections/notes/memories",
        {"create": "true"},
        {"items": [{"text": "hello"}], "chunk": True},
    )
    assert log[2][3] == {"query": "hi", "k": 3, "mode": "keyword", "filter": {"user": "a"}}
    assert log[3][3] == {"ids": [], "filter": {"document_id": "doc-1"}}
    assert all(entry[4] == "Bearer k" for entry in log)


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (
            lambda c: c.create_collection("notes"),
            ("POST", "/v1/collections", {}, {"name": "notes", "description": ""}),
        ),
        (
            lambda c: c.create_collection("notes", "Work notes"),
            ("POST", "/v1/collections", {}, {"name": "notes", "description": "Work notes"}),
        ),
        (
            lambda c: c.get_collection("notes"),
            ("GET", "/v1/collections/notes", {}, None),
        ),
        (
            lambda c: c.delete_collection("notes"),
            ("DELETE", "/v1/collections/notes", {}, None),
        ),
        (
            lambda c: c.list_memories("notes"),
            ("GET", "/v1/collections/notes/memories", {"limit": "50", "offset": "0"}, None),
        ),
        (
            lambda c: c.list_memories("notes", limit=10, offset=20, document_id="doc-1"),
            (
                "GET",
                "/v1/collections/notes/memories",
                {"limit": "10", "offset": "20", "document_id": "doc-1"},
                None,
            ),
        ),
        (
            lambda c: c.get_memory("notes", 42),
            ("GET", "/v1/collections/notes/memories/42", {}, None),
        ),
        (
            lambda c: c.delete_memory("notes", 42),
            ("DELETE", "/v1/collections/notes/memories/42", {}, None),
        ),
        (
            lambda c: c.update_metadata("notes", 42, {"tag": "v1"}),
            (
                "PATCH",
                "/v1/collections/notes/memories/42",
                {},
                {"metadata": {"tag": "v1"}, "replace": False},
            ),
        ),
        (
            lambda c: c.update_metadata("notes", 42, {"tag": "v2"}, replace=True),
            (
                "PATCH",
                "/v1/collections/notes/memories/42",
                {},
                {"metadata": {"tag": "v2"}, "replace": True},
            ),
        ),
        (
            lambda c: c.delete("notes", ids=[1, 2]),
            ("POST", "/v1/collections/notes/delete", {}, {"ids": [1, 2], "filter": {}}),
        ),
        (
            lambda c: c.delete("notes", filter={"source": "wiki"}),
            (
                "POST",
                "/v1/collections/notes/delete",
                {},
                {"ids": [], "filter": {"source": "wiki"}},
            ),
        ),
        (
            lambda c: c.delete("notes", ids=[3], filter={"source": "wiki"}),
            (
                "POST",
                "/v1/collections/notes/delete",
                {},
                {"ids": [3], "filter": {"source": "wiki"}},
            ),
        ),
    ],
    ids=[
        "create_collection_default",
        "create_collection_description",
        "get_collection",
        "delete_collection",
        "list_memories_default",
        "list_memories_filtered",
        "get_memory",
        "delete_memory",
        "update_metadata_merge",
        "update_metadata_replace",
        "delete_by_ids",
        "delete_by_filter",
        "delete_by_ids_and_filter",
    ],
)
def test_client_method_request_shapes(call, expected):
    log = []
    with MemwellClient(
        "http://mw.test/", api_key="k", transport=httpx.MockTransport(make_handler(log))
    ) as c:
        call(c)

    assert len(log) == 1
    assert log[0][:4] == expected
    assert log[0][4] == "Bearer k"


def test_empty_api_key_overrides_env(monkeypatch):
    monkeypatch.setenv("MEMWELL_API_KEY", "envkey")
    log = []
    with MemwellClient(
        "http://mw.test", api_key="", transport=httpx.MockTransport(make_handler(log))
    ) as c:
        assert "authorization" not in c._http.headers
        c.health()

    assert len(log) == 1
    assert log[0][4] is None


def test_errors_raise_with_detail():
    c = MemwellClient("http://mw.test", transport=httpx.MockTransport(make_handler([])))
    with pytest.raises(MemwellAPIError) as err:
        c.get_collection("missing")
    assert err.value.status_code == 404
    assert "not found" in str(err.value)


def test_base_url_and_key_from_env(monkeypatch):
    monkeypatch.setenv("MEMWELL_URL", "http://example.internal:9000/")
    monkeypatch.setenv("MEMWELL_API_KEY", "envkey")
    c = MemwellClient()
    assert c.base_url == "http://example.internal:9000"
    assert c._http.headers["authorization"] == "Bearer envkey"


def test_default_url_is_local(monkeypatch):
    monkeypatch.delenv("MEMWELL_URL", raising=False)
    monkeypatch.delenv("MEMWELL_API_KEY", raising=False)
    c = MemwellClient()
    assert c.base_url == "http://127.0.0.1:8000"
    assert "authorization" not in c._http.headers


def test_async_client():
    log = []

    async def run():
        async with AsyncMemwellClient(
            "http://mw.test", transport=httpx.MockTransport(make_handler(log))
        ) as c:
            added = await c.add("notes", [{"text": "a", "metadata": {"x": 1}}])
            results = await c.search("notes", "a")
            return added, results

    added, results = asyncio.run(run())
    assert added[0]["metadata"] == {"x": 1}
    assert results[0]["text"] == "hit"
    assert log[1][3] == {"query": "a", "k": 10, "mode": "hybrid", "filter": {}}


def test_langchain_is_optional():
    # A clean interpreter also works when another test has already imported LangChain.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.util
import sys

import memwell_client

assert "langchain_core" not in sys.modules
if importlib.util.find_spec("langchain_core") is None:
    try:
        import memwell_client.langchain
    except ImportError as exc:
        assert "memwell-client[langchain]" in str(exc)
    else:
        raise AssertionError("Expected the missing extra to be explained")
""",
        ],
        check=True,
    )


def delete_with_client(ids, log, use_async):
    transport = httpx.MockTransport(make_handler(log))
    if use_async:

        async def run():
            async with AsyncMemwellClient("http://mw.test", transport=transport) as client:
                return await client.delete("notes", ids=ids)

        return asyncio.run(run())
    with MemwellClient("http://mw.test", transport=transport) as client:
        return client.delete("notes", ids=ids)


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "ids", ["12", b"12", bytearray(b"12"), 12, None, ["1", "2"], [True], [1, 2.5]]
)
def test_delete_rejects_invalid_ids_without_sending_request(ids, use_async):
    log = []
    with pytest.raises(TypeError, match="ids must"):
        delete_with_client(ids, log, use_async)
    assert log == []


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("kind", ["list", "tuple", "generator"])
def test_delete_preserves_integer_iterables(kind, use_async):
    ids = {"list": [1, 2], "tuple": (1, 2), "generator": (value for value in (1, 2))}[kind]
    log = []
    assert delete_with_client(ids, log, use_async) == 2
    assert len(log) == 1
    assert log[0][3] == {"ids": [1, 2], "filter": {}}
