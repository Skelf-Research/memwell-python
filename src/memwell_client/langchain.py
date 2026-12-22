"""LangChain VectorStore adapter backed by a memwell server.

Requires the optional ``langchain`` extra::

    pip install "memwell-client[langchain]"
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import httpx

from memwell_client.client import AsyncMemwellClient, MemwellClient, SearchMode
from memwell_client.errors import MemwellAPIError

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.runnables.config import run_in_executor
    from langchain_core.vectorstores import VectorStore
except ImportError as exc:
    raise ImportError(
        "memwell_client.langchain requires langchain-core. "
        "Install the optional extra with: pip install 'memwell-client[langchain]'"
    ) from exc

__all__ = ["MemwellVectorStore"]

_VALID_MODES: frozenset[str] = frozenset({"hybrid", "vector", "keyword"})
_LC_ID_KEY = "lc_id"
_MEMWELL_ID_KEY = "memwell_id"
_LIST_PAGE_SIZE = 200


def _validate_mode(mode: str) -> SearchMode:
    if mode not in _VALID_MODES:
        raise ValueError(
            f"Unsupported search mode {mode!r}; expected one of 'hybrid', 'vector', or 'keyword'."
        )
    return mode  # type: ignore[return-value]


def _to_document(memory: Mapping[str, Any], *, requested_id: str | None = None) -> Document:
    metadata = dict(memory.get("metadata") or {})
    metadata[_MEMWELL_ID_KEY] = memory["id"]
    return Document(
        page_content=memory["text"], metadata=metadata, id=requested_id or str(memory["id"])
    )


def _relevance(score: float) -> float:
    # Memwell returns 1 - cosine distance. LangChain expects relevance in [0, 1].
    return min(1.0, max(0.0, (score + 1.0) / 2.0))


def _prepare_add_items(
    texts: Iterable[str],
    metadatas: list[dict[str, Any]] | None,
    ids: list[str] | None,
    *,
    chunk: bool,
) -> tuple[list[dict[str, Any]], list[str | None] | None]:
    texts_list = list(texts)
    if metadatas is not None and len(metadatas) != len(texts_list):
        raise ValueError(
            f"metadatas must have the same length as texts ({len(metadatas)} != {len(texts_list)})."
        )
    ids_list: list[str | None] | None = None
    if ids is not None:
        ids_list = list(ids)
        if len(ids_list) != len(texts_list):
            raise ValueError(
                f"ids must have the same length as texts ({len(ids_list)} != {len(texts_list)})."
            )
    if not texts_list:
        return [], None

    if ids_list is not None:
        if chunk and any(id_ is not None for id_ in ids_list):
            raise ValueError("Cannot combine custom ids with chunk=True.")
        seen: set[str] = set()
        for id_ in ids_list:
            if id_ is None:
                continue
            if not isinstance(id_, str) or not id_:
                raise ValueError("ids must contain non-empty strings or None.")
            if id_ in seen:
                raise ValueError(f"Duplicate id {id_!r} in add_texts.")
            seen.add(id_)

    items: list[dict[str, Any]] = []
    for index, text in enumerate(texts_list):
        raw_meta = metadatas[index] if metadatas is not None else None
        item_meta = dict(raw_meta) if raw_meta is not None else {}
        # Preserve server-generated memwell_id authority; never persist stale or spoofed values.
        item_meta.pop(_MEMWELL_ID_KEY, None)
        id_ = ids_list[index] if ids_list is not None else None
        existing_lc_id = item_meta.get(_LC_ID_KEY)
        if id_ is not None:
            if existing_lc_id is not None and existing_lc_id != id_:
                raise ValueError(
                    f"Conflicting metadata[{_LC_ID_KEY!r}] ({existing_lc_id!r}) for id {id_!r}."
                )
            item_meta[_LC_ID_KEY] = id_
        elif existing_lc_id is not None:
            raise ValueError(
                "Pass custom IDs via the 'ids' parameter instead of metadata['lc_id']."
            )
        items.append({"text": text, "metadata": item_meta})

    return items, ids_list


def _resolve_added_ids(
    memories: list[dict[str, Any]], ids_list: list[str | None] | None
) -> list[str]:
    if ids_list is None:
        return [str(mem["id"]) for mem in memories]
    if len(memories) != len(ids_list):
        raise ValueError(
            f"Server returned {len(memories)} memories for {len(ids_list)} input texts."
        )
    return [
        id_ if id_ is not None else str(mem["id"])
        for id_, mem in zip(ids_list, memories, strict=True)
    ]


def _validate_delete(ids: list[str] | None, filter: Mapping[str, Any] | None) -> None:
    if ids is None and not filter:
        raise ValueError("Provide ids or a non-empty filter to delete.")
    # The server takes a union, so passing both could remove unrelated memories.
    if ids is not None and filter:
        raise ValueError("Pass ids or a filter separately.")


class _Lookup:
    """Match both server IDs and caller aliases in one pass over a collection.

    list_memories has no metadata filter. Keep only requested matches and check all
    pages for collisions before allowing a delete.
    """

    def __init__(self, ids: Sequence[str]) -> None:
        if isinstance(ids, str) or any(not isinstance(value, str) or not value for value in ids):
            raise ValueError("ids must be a sequence of non-empty strings.")
        self.wanted = dict.fromkeys(ids)
        self.found: dict[str, Document] = {}
        self.offset = 0

    def consume(self, page: dict[str, Any]) -> bool:
        memories = page["memories"]
        for memory in memories:
            keys = {str(memory["id"])}
            alias = (memory.get("metadata") or {}).get(_LC_ID_KEY)
            if isinstance(alias, str):
                keys.add(alias)
            for key in keys:
                if key not in self.wanted:
                    continue
                if key in self.found and self.found[key].metadata[_MEMWELL_ID_KEY] != memory["id"]:
                    raise ValueError(f"Ambiguous ID {key!r} matches multiple memories.")
                self.found[key] = _to_document(memory, requested_id=key)
        self.offset += len(memories)
        return bool(memories) and self.offset < page["total"]

    def documents(self) -> list[Document]:
        return [self.found[key] for key in self.wanted if key in self.found]


class MemwellVectorStore(VectorStore):
    """LangChain :class:`~langchain_core.vectorstores.VectorStore` backed by a memwell collection.

    Embeddings are computed on the memwell server, so no client-side ``Embeddings`` model is
    required (``embeddings`` returns ``None``).

    Pass a :class:`~memwell_client.MemwellClient`, an :class:`~memwell_client.AsyncMemwellClient`,
    or both (via ``async_client``). Caller-supplied clients are never closed by the store; clients
    created internally by :meth:`from_texts` or :meth:`afrom_texts` are owned by the store and
    closed by :meth:`close` / :meth:`aclose` or context-manager exit.

    Note:
        ``similarity_search_with_relevance_scores`` and ``asimilarity_search_with_relevance_scores``
        are only supported when ``mode="vector"`` (cosine similarity). Memwell's default
        ``mode="hybrid"`` returns reciprocal-rank-fusion scores and ``mode="keyword"`` returns
        BM25 scores, neither of which lies on a ``[0, 1]`` cosine relevance scale.
    """

    def __init__(
        self,
        client: MemwellClient | AsyncMemwellClient | None,
        collection: str,
        *,
        async_client: AsyncMemwellClient | None = None,
        mode: SearchMode = "hybrid",
        create: bool = True,
    ) -> None:
        if not isinstance(collection, str) or not collection:
            raise ValueError("collection must be a non-empty string.")
        self.collection = collection
        self.mode: SearchMode = _validate_mode(mode)
        self.create = create

        self._client: MemwellClient | None = None
        self._async_client: AsyncMemwellClient | None = None
        self._owns_client = False
        self._owns_async_client = False

        if isinstance(client, AsyncMemwellClient):
            if async_client is not None:
                raise ValueError(
                    "Pass either client=AsyncMemwellClient or async_client=..., not both."
                )
            self._async_client = client
        elif isinstance(client, MemwellClient):
            self._client = client
            if async_client is not None:
                if not isinstance(async_client, AsyncMemwellClient):
                    raise TypeError("async_client must be an AsyncMemwellClient.")
                self._async_client = async_client
        elif client is None:
            if not isinstance(async_client, AsyncMemwellClient):
                raise TypeError("Provide a MemwellClient or AsyncMemwellClient.")
            self._async_client = async_client
        else:
            raise TypeError("client must be a MemwellClient or AsyncMemwellClient.")

    @property
    def embeddings(self) -> Embeddings | None:
        """Memwell computes embeddings on the server, so no client model is attached."""
        return None

    def _require_sync_client(self) -> MemwellClient:
        if self._client is None:
            raise TypeError(
                "Sync operations require a MemwellClient; use the async method or pass a MemwellClient."
            )
        return self._client

    def close(self) -> None:
        """Close the sync client only if this store created and owns it."""
        if self._owns_client and self._client is not None:
            self._client.close()

    async def aclose(self) -> None:
        """Close any client(s) created and owned by this store."""
        if self._owns_async_client and self._async_client is not None:
            await self._async_client.aclose()
        if self._owns_client and self._client is not None:
            self._client.close()

    def __enter__(self) -> MemwellVectorStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> MemwellVectorStore:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        if self.mode != "vector":
            raise NotImplementedError(
                f"Relevance scores are only defined for mode='vector', not mode={self.mode!r}. "
                "Use similarity_search_with_score() instead."
            )
        return _relevance

    def _similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        effective_mode = _validate_mode(kwargs["mode"]) if "mode" in kwargs else self.mode
        if effective_mode != "vector":
            raise NotImplementedError(
                f"Relevance scores are only defined for mode='vector', not mode={effective_mode!r}. "
                "Use similarity_search_with_score() instead."
            )
        docs_and_scores = self.similarity_search_with_score(query, k=k, **kwargs)
        return [(doc, _relevance(score)) for doc, score in docs_and_scores]

    async def _asimilarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        effective_mode = _validate_mode(kwargs["mode"]) if "mode" in kwargs else self.mode
        if effective_mode != "vector":
            raise NotImplementedError(
                f"Relevance scores are only defined for mode='vector', not mode={effective_mode!r}. "
                "Use asimilarity_search_with_score() instead."
            )
        docs_and_scores = await self.asimilarity_search_with_score(query, k=k, **kwargs)
        return [(doc, _relevance(score)) for doc, score in docs_and_scores]

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        chunk: bool = False,
        create: bool | None = None,
        **kwargs: Any,
    ) -> list[str]:
        client = self._require_sync_client()
        items, ids_list = _prepare_add_items(texts, metadatas, ids, chunk=chunk)
        if not items:
            return []
        memories = client.add(
            self.collection,
            items,
            chunk=chunk,
            create=self.create if create is None else create,
        )
        return _resolve_added_ids(memories, ids_list)

    async def aadd_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        chunk: bool = False,
        create: bool | None = None,
        **kwargs: Any,
    ) -> list[str]:
        if self._async_client is None:
            return await run_in_executor(
                None,
                lambda: self.add_texts(
                    texts, metadatas, ids=ids, chunk=chunk, create=create, **kwargs
                ),
            )
        items, ids_list = _prepare_add_items(texts, metadatas, ids, chunk=chunk)
        if not items:
            return []
        memories = await self._async_client.add(
            self.collection,
            items,
            chunk=chunk,
            create=self.create if create is None else create,
        )
        return _resolve_added_ids(memories, ids_list)

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Mapping[str, Any] | None = None,
        *,
        mode: SearchMode | None = None,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        client = self._require_sync_client()
        search_mode = _validate_mode(mode) if mode is not None else self.mode
        results = client.search(self.collection, query, k=k, mode=search_mode, filter=filter)
        return [(_to_document(hit), float(hit["score"])) for hit in results]

    async def asimilarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Mapping[str, Any] | None = None,
        *,
        mode: SearchMode | None = None,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        if self._async_client is None:
            return await run_in_executor(
                None,
                lambda: self.similarity_search_with_score(
                    query, k=k, filter=filter, mode=mode, **kwargs
                ),
            )
        search_mode = _validate_mode(mode) if mode is not None else self.mode
        results = await self._async_client.search(
            self.collection, query, k=k, mode=search_mode, filter=filter
        )
        return [(_to_document(hit), float(hit["score"])) for hit in results]

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Mapping[str, Any] | None = None,
        *,
        mode: SearchMode | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        return [
            doc
            for doc, _ in self.similarity_search_with_score(
                query, k=k, filter=filter, mode=mode, **kwargs
            )
        ]

    async def asimilarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Mapping[str, Any] | None = None,
        *,
        mode: SearchMode | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        return [
            doc
            for doc, _ in await self.asimilarity_search_with_score(
                query, k=k, filter=filter, mode=mode, **kwargs
            )
        ]

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        client = self._require_sync_client()
        lookup = _Lookup(ids)
        while lookup.wanted:
            try:
                page = client.list_memories(
                    self.collection, limit=_LIST_PAGE_SIZE, offset=lookup.offset
                )
            except MemwellAPIError as exc:
                if exc.status_code == 404:
                    return []
                raise
            if not lookup.consume(page):
                break
        return lookup.documents()

    async def aget_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        if self._async_client is None:
            return await run_in_executor(None, self.get_by_ids, ids)
        lookup = _Lookup(ids)
        while lookup.wanted:
            try:
                page = await self._async_client.list_memories(
                    self.collection, limit=_LIST_PAGE_SIZE, offset=lookup.offset
                )
            except MemwellAPIError as exc:
                if exc.status_code == 404:
                    return []
                raise
            if not lookup.consume(page):
                break
        return lookup.documents()

    def delete(
        self,
        ids: list[str] | None = None,
        *,
        filter: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> bool:
        client = self._require_sync_client()
        _validate_delete(ids, filter)
        if ids is None:
            client.delete(self.collection, filter=filter)
        else:
            targets = {doc.metadata[_MEMWELL_ID_KEY] for doc in self.get_by_ids(ids)}
            if targets:
                client.delete(self.collection, ids=sorted(targets))
        return True

    async def adelete(
        self,
        ids: list[str] | None = None,
        *,
        filter: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> bool:
        if self._async_client is None:
            return await run_in_executor(None, self.delete, ids=ids, filter=filter)
        _validate_delete(ids, filter)
        if ids is None:
            await self._async_client.delete(self.collection, filter=filter)
        else:
            targets = {doc.metadata[_MEMWELL_ID_KEY] for doc in await self.aget_by_ids(ids)}
            if targets:
                await self._async_client.delete(self.collection, ids=sorted(targets))
        return True

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings | None = None,
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        client: MemwellClient | None = None,
        collection: str,
        mode: SearchMode = "hybrid",
        create: bool = True,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        **kwargs: Any,
    ) -> MemwellVectorStore:
        """Create a sync store and add ``texts``. ``embedding`` is accepted and ignored."""
        del embedding  # Memwell embeds on the server.
        if client is not None:
            if isinstance(client, AsyncMemwellClient):
                raise TypeError(
                    "from_texts requires a sync MemwellClient; use afrom_texts for AsyncMemwellClient."
                )
            if base_url is not None or api_key is not None or transport is not None:
                raise ValueError(
                    "Do not pass base_url, api_key, or transport alongside an existing client."
                )
            store = cls(client, collection, mode=mode, create=create)
        else:
            if not isinstance(collection, str) or not collection:
                raise ValueError("collection must be a non-empty string.")
            _validate_mode(mode)
            owned = MemwellClient(
                base_url=base_url, api_key=api_key, timeout=timeout, transport=transport
            )
            store = cls(owned, collection, mode=mode, create=create)
            store._owns_client = True

        try:
            store.add_texts(texts, metadatas=metadatas, ids=ids, **kwargs)
        except BaseException:
            store.close()
            raise
        return store

    @classmethod
    async def afrom_texts(
        cls,
        texts: list[str],
        embedding: Embeddings | None = None,
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        client: AsyncMemwellClient | MemwellClient | None = None,
        async_client: AsyncMemwellClient | None = None,
        collection: str,
        mode: SearchMode = "hybrid",
        create: bool = True,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
        **kwargs: Any,
    ) -> MemwellVectorStore:
        """Create an async store and add ``texts``. ``embedding`` is accepted and ignored."""
        del embedding  # Memwell embeds on the server.
        if client is not None or async_client is not None:
            if base_url is not None or api_key is not None or transport is not None:
                raise ValueError(
                    "Do not pass base_url, api_key, or transport alongside an existing client."
                )
            store = cls(client, collection, async_client=async_client, mode=mode, create=create)
        else:
            if not isinstance(collection, str) or not collection:
                raise ValueError("collection must be a non-empty string.")
            _validate_mode(mode)
            owned = AsyncMemwellClient(
                base_url=base_url, api_key=api_key, timeout=timeout, transport=transport
            )
            store = cls(owned, collection, mode=mode, create=create)
            store._owns_async_client = True

        try:
            await store.aadd_texts(texts, metadatas=metadatas, ids=ids, **kwargs)
        except BaseException:
            await store.aclose()
            raise
        return store

    @classmethod
    def from_documents(
        cls,
        documents: list[Document],
        embedding: Embeddings | None = None,
        **kwargs: Any,
    ) -> MemwellVectorStore:
        return super().from_documents(documents, embedding, **kwargs)  # type: ignore[arg-type,return-value]

    @classmethod
    async def afrom_documents(
        cls,
        documents: list[Document],
        embedding: Embeddings | None = None,
        **kwargs: Any,
    ) -> MemwellVectorStore:
        return await super().afrom_documents(documents, embedding, **kwargs)  # type: ignore[arg-type,return-value]
