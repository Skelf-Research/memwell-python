"""Optional LlamaIndex retriever; install ``memwell-client[llama-index]``."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from memwell_client.client import AsyncMemwellClient, MemwellClient, SearchMode

try:
    from llama_index.core.base.base_retriever import BaseRetriever
    from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
except ImportError as exc:
    raise ImportError(
        "memwell_client.llama_index requires llama-index-core. "
        "Install with: pip install 'memwell-client[llama-index]'"
    ) from exc

__all__ = ["MemwellRetriever"]


class MemwellRetriever(BaseRetriever):
    """Retrieve from a memwell collection without a client embedding model.

    Only ``QueryBundle.query_str`` is sent; ``QueryBundle.embedding`` is ignored
    because memwell embeds server-side. Scores are returned without normalization.
    Clients remain owned by the caller. ``aretrieve`` uses ``async_client`` when
    supplied, otherwise it runs the supplied sync client in a worker thread.
    Metadata keys ``document_id`` and ``collection`` hold authoritative server
    provenance, replacing any same-named user metadata.
    """

    def __init__(
        self,
        client: MemwellClient,
        collection: str,
        *,
        k: int = 10,
        mode: SearchMode = "hybrid",
        filter: Mapping[str, Any] | None = None,
        async_client: AsyncMemwellClient | None = None,
    ) -> None:
        super().__init__()
        self.client = client
        self.collection = collection
        self.k = k
        self.mode = mode
        self.filter = dict(filter) if filter is not None else None
        self.async_client = async_client

    def _nodes(self, results: list[dict[str, Any]]) -> list[NodeWithScore]:
        nodes = []
        for hit in results:
            metadata = dict(hit.get("metadata") or {})
            metadata["document_id"] = hit.get("document_id")
            metadata["collection"] = self.collection
            nodes.append(
                NodeWithScore(
                    node=TextNode(id_=str(hit["id"]), text=hit["text"], metadata=metadata),
                    score=hit["score"],
                )
            )
        return nodes

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return self._nodes(
            self.client.search(
                self.collection,
                query_bundle.query_str,
                k=self.k,
                mode=self.mode,
                filter=self.filter,
            )
        )

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        if self.async_client is None:
            return await asyncio.to_thread(self._retrieve, query_bundle)
        return self._nodes(
            await self.async_client.search(
                self.collection,
                query_bundle.query_str,
                k=self.k,
                mode=self.mode,
                filter=self.filter,
            )
        )
