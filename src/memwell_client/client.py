"""Sync and async clients. Both expose the same methods; the async ones are awaitable."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import httpx

from memwell_client.errors import MemwellAPIError, MemwellConnectionError

DEFAULT_URL = "http://127.0.0.1:8000"
SearchMode = Literal["vector", "keyword", "hybrid"]
Item = str | Mapping[str, Any]


def _settings(base_url: str | None, api_key: str | None) -> tuple[str, dict[str, str]]:
    url = (base_url or os.environ.get("MEMWELL_URL") or DEFAULT_URL).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("MEMWELL_API_KEY")
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return url, headers


def _items(items: Iterable[Item] | Item) -> list[dict[str, Any]]:
    if isinstance(items, (str, Mapping)):
        items = [items]
    out = []
    for item in items:
        out.append({"text": item} if isinstance(item, str) else dict(item))
    return out


def _check(response: httpx.Response) -> Any:
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise MemwellAPIError(response.status_code, detail)
    return response.json()


class _Requests:
    """Builds (method, path, kwargs) for every endpoint so sync and async share one definition."""

    @staticmethod
    def health():
        return "GET", "/health", {}

    @staticmethod
    def list_collections():
        return "GET", "/v1/collections", {}

    @staticmethod
    def create_collection(name: str, description: str = ""):
        return "POST", "/v1/collections", {"json": {"name": name, "description": description}}

    @staticmethod
    def get_collection(name: str):
        return "GET", f"/v1/collections/{name}", {}

    @staticmethod
    def delete_collection(name: str):
        return "DELETE", f"/v1/collections/{name}", {}

    @staticmethod
    def add(collection: str, items, chunk: bool = True, create: bool = False):
        params = {"create": "true"} if create else {}
        body = {"items": _items(items), "chunk": chunk}
        return "POST", f"/v1/collections/{collection}/memories", {"json": body, "params": params}

    @staticmethod
    def search(
        collection: str,
        query: str,
        k: int = 10,
        mode: SearchMode = "hybrid",
        filter: Mapping[str, Any] | None = None,
    ):
        body = {"query": query, "k": k, "mode": mode, "filter": dict(filter or {})}
        return "POST", f"/v1/collections/{collection}/search", {"json": body}

    @staticmethod
    def list_memories(
        collection: str, limit: int = 50, offset: int = 0, document_id: str | None = None
    ):
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if document_id is not None:
            params["document_id"] = document_id
        return "GET", f"/v1/collections/{collection}/memories", {"params": params}

    @staticmethod
    def get_memory(collection: str, memory_id: int):
        return "GET", f"/v1/collections/{collection}/memories/{memory_id}", {}

    @staticmethod
    def update_metadata(
        collection: str, memory_id: int, metadata: Mapping[str, Any], replace: bool = False
    ):
        body = {"metadata": dict(metadata), "replace": replace}
        return "PATCH", f"/v1/collections/{collection}/memories/{memory_id}", {"json": body}

    @staticmethod
    def delete_memory(collection: str, memory_id: int):
        return "DELETE", f"/v1/collections/{collection}/memories/{memory_id}", {}

    @staticmethod
    def delete(collection: str, ids: Iterable[int] = (), filter: Mapping[str, Any] | None = None):
        if isinstance(ids, (str, bytes, bytearray)):
            raise TypeError("ids must be a list of integers, not a string")
        try:
            values = list(ids)
        except TypeError as exc:
            raise TypeError(
                "ids must be an iterable of integers; pass a single ID as [id]"
            ) from exc
        if any(not isinstance(value, int) or isinstance(value, bool) for value in values):
            raise TypeError("ids must contain only integers")
        body = {"ids": values, "filter": dict(filter or {})}
        return "POST", f"/v1/collections/{collection}/delete", {"json": body}

    @staticmethod
    def delete_document(collection: str, document_id: str):
        return _Requests.delete(collection, filter={"document_id": document_id})


class MemwellClient:
    """Blocking client.

    ``base_url`` defaults to ``$MEMWELL_URL`` or ``http://127.0.0.1:8000``; ``api_key``
    defaults to ``$MEMWELL_API_KEY`` (only needed if the server sets one).
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        url, headers = _settings(base_url, api_key)
        self.base_url = url
        self._http = httpx.Client(
            base_url=url, headers=headers, timeout=timeout, transport=transport
        )

    def _call(self, spec) -> Any:
        method, path, kwargs = spec
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise MemwellConnectionError(
                f"Could not reach memwell at {self.base_url} ({exc}). Is 'memwell serve' running?"
            ) from exc
        return _check(response)

    def health(self) -> dict[str, Any]:
        return self._call(_Requests.health())

    def list_collections(self) -> list[dict[str, Any]]:
        return self._call(_Requests.list_collections())["collections"]

    def create_collection(self, name: str, description: str = "") -> dict[str, Any]:
        return self._call(_Requests.create_collection(name, description))

    def get_collection(self, name: str) -> dict[str, Any]:
        return self._call(_Requests.get_collection(name))

    def delete_collection(self, name: str) -> None:
        self._call(_Requests.delete_collection(name))

    def add(
        self,
        collection: str,
        items: Iterable[Item] | Item,
        *,
        chunk: bool = True,
        create: bool = False,
    ) -> list[dict[str, Any]]:
        """Store memories. ``items`` is a string, a dict ``{text, metadata?, document_id?}``,
        or a list of either. Returns the stored memories (one per chunk)."""
        return self._call(_Requests.add(collection, items, chunk, create))["memories"]

    def search(
        self,
        collection: str,
        query: str,
        *,
        k: int = 10,
        mode: SearchMode = "hybrid",
        filter: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return self._call(_Requests.search(collection, query, k, mode, filter))["results"]

    def list_memories(
        self, collection: str, *, limit: int = 50, offset: int = 0, document_id: str | None = None
    ) -> dict[str, Any]:
        return self._call(_Requests.list_memories(collection, limit, offset, document_id))

    def get_memory(self, collection: str, memory_id: int) -> dict[str, Any]:
        return self._call(_Requests.get_memory(collection, memory_id))

    def update_metadata(
        self, collection: str, memory_id: int, metadata: Mapping[str, Any], *, replace: bool = False
    ) -> dict[str, Any]:
        return self._call(_Requests.update_metadata(collection, memory_id, metadata, replace))

    def delete_memory(self, collection: str, memory_id: int) -> int:
        return self._call(_Requests.delete_memory(collection, memory_id))["deleted"]

    def delete(
        self, collection: str, *, ids: Iterable[int] = (), filter: Mapping[str, Any] | None = None
    ) -> int:
        return self._call(_Requests.delete(collection, ids, filter))["deleted"]

    def delete_document(self, collection: str, document_id: str) -> int:
        return self._call(_Requests.delete_document(collection, document_id))["deleted"]

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> MemwellClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class AsyncMemwellClient:
    """Asyncio client with the same methods as :class:`MemwellClient`."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        url, headers = _settings(base_url, api_key)
        self.base_url = url
        self._http = httpx.AsyncClient(
            base_url=url, headers=headers, timeout=timeout, transport=transport
        )

    async def _call(self, spec) -> Any:
        method, path, kwargs = spec
        try:
            response = await self._http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise MemwellConnectionError(
                f"Could not reach memwell at {self.base_url} ({exc}). Is 'memwell serve' running?"
            ) from exc
        return _check(response)

    async def health(self) -> dict[str, Any]:
        return await self._call(_Requests.health())

    async def list_collections(self) -> list[dict[str, Any]]:
        return (await self._call(_Requests.list_collections()))["collections"]

    async def create_collection(self, name: str, description: str = "") -> dict[str, Any]:
        return await self._call(_Requests.create_collection(name, description))

    async def get_collection(self, name: str) -> dict[str, Any]:
        return await self._call(_Requests.get_collection(name))

    async def delete_collection(self, name: str) -> None:
        await self._call(_Requests.delete_collection(name))

    async def add(
        self,
        collection: str,
        items: Iterable[Item] | Item,
        *,
        chunk: bool = True,
        create: bool = False,
    ) -> list[dict[str, Any]]:
        return (await self._call(_Requests.add(collection, items, chunk, create)))["memories"]

    async def search(
        self,
        collection: str,
        query: str,
        *,
        k: int = 10,
        mode: SearchMode = "hybrid",
        filter: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return (await self._call(_Requests.search(collection, query, k, mode, filter)))["results"]

    async def list_memories(
        self, collection: str, *, limit: int = 50, offset: int = 0, document_id: str | None = None
    ) -> dict[str, Any]:
        return await self._call(_Requests.list_memories(collection, limit, offset, document_id))

    async def get_memory(self, collection: str, memory_id: int) -> dict[str, Any]:
        return await self._call(_Requests.get_memory(collection, memory_id))

    async def update_metadata(
        self, collection: str, memory_id: int, metadata: Mapping[str, Any], *, replace: bool = False
    ) -> dict[str, Any]:
        return await self._call(_Requests.update_metadata(collection, memory_id, metadata, replace))

    async def delete_memory(self, collection: str, memory_id: int) -> int:
        return (await self._call(_Requests.delete_memory(collection, memory_id)))["deleted"]

    async def delete(
        self, collection: str, *, ids: Iterable[int] = (), filter: Mapping[str, Any] | None = None
    ) -> int:
        return (await self._call(_Requests.delete(collection, ids, filter)))["deleted"]

    async def delete_document(self, collection: str, document_id: str) -> int:
        return (await self._call(_Requests.delete_document(collection, document_id)))["deleted"]

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncMemwellClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
