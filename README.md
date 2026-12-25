# memwell-python

[![CI](https://github.com/Skelf-Research/memwell-python/actions/workflows/ci.yml/badge.svg)](https://github.com/Skelf-Research/memwell-python/actions/workflows/ci.yml) [![License](https://img.shields.io/github/license/Skelf-Research/memwell-python)](LICENSE)

Python client for [memwell](https://github.com/Skelf-Research/memwell), a self-hosted memory
store for AI agents. It has a blocking client and an asyncio client with the same methods,
and depends only on `httpx`.

Docs: <https://skelf-research.github.io/memwell-docs/>.

Status: early (0.1), tracking the memwell 0.1 API. Not yet published to PyPI; install from
GitHub.

## Install

```bash
uv add "memwell-client @ git+https://github.com/Skelf-Research/memwell-python"
# or
pip install "git+https://github.com/Skelf-Research/memwell-python"
```

You also need a running memwell server. The quickest way:

```bash
git clone https://github.com/Skelf-Research/memwell && cd memwell
uv run memwell serve        # http://127.0.0.1:8000
```

## Quick start

```python
from memwell_client import MemwellClient

with MemwellClient() as mw:                      # uses $MEMWELL_URL or http://127.0.0.1:8000
    mw.add("assistant", [
        {"text": "The user prefers short answers", "metadata": {"kind": "preference"}},
        {"text": "The user is learning Rust and uses Neovim", "document_id": "chat-42"},
    ], create=True)                              # create the collection if it is missing

    for hit in mw.search("assistant", "what is the user learning?", k=3):
        print(round(hit["score"], 4), hit["text"])

    mw.delete_document("assistant", "chat-42")   # forget everything from one document
```

Async:

```python
import asyncio
from memwell_client import AsyncMemwellClient

async def main():
    async with AsyncMemwellClient() as mw:          # same defaults as MemwellClient
        await mw.add("assistant", "Meeting with Sam moved to Friday", create=True)
        print(await mw.search("assistant", "when is the meeting with Sam?"))

asyncio.run(main())
```

## Configuration

| Setting | Constructor argument | Environment variable | Default |
| --- | --- | --- | --- |
| Server URL | `base_url` | `MEMWELL_URL` | `http://127.0.0.1:8000` |
| API key | `api_key` | `MEMWELL_API_KEY` | none (only needed if the server sets one) |
| Timeout (s) | `timeout` | - | `30` |

## Methods

| Method | Server endpoint |
| --- | --- |
| `health()` | `GET /health` |
| `list_collections()` / `create_collection(name, description="")` | `GET`/`POST /v1/collections` |
| `get_collection(name)` / `delete_collection(name)` | `GET`/`DELETE /v1/collections/{name}` |
| `add(collection, items, chunk=True, create=False)` | `POST .../memories` |
| `search(collection, query, k=10, mode="hybrid", filter=None)` | `POST .../search` |
| `list_memories(collection, limit=50, offset=0, document_id=None)` | `GET .../memories` |
| `get_memory(collection, id)` / `delete_memory(collection, id)` | `GET`/`DELETE .../memories/{id}` |
| `update_metadata(collection, id, metadata, replace=False)` | `PATCH .../memories/{id}` |
| `delete(collection, ids=(), filter=None)` / `delete_document(collection, document_id)` | `POST .../delete` |

`items` for `add` can be a string, a dict `{"text", "metadata", "document_id"}`, or a list of
either. `mode` is `"vector"`, `"keyword"` or `"hybrid"`. Errors from the server raise
`MemwellAPIError` with `.status_code` and `.detail`.
Network and timeout failures raise `MemwellConnectionError`, naming the server URL
and preserving the original transport error as `__cause__`. Both error types inherit
from `MemwellError`.

`delete` takes an iterable of integer IDs, such as `ids=[12]` for one memory.
Strings, bytes, scalar integers and iterables containing non-integers raise `TypeError`
before a request is sent. This applies to both clients.

## Use with LangChain

Install the optional `langchain` extra (this pulls in `langchain-core` without adding it to the
base package):

```bash
uv add "memwell-client[langchain] @ git+https://github.com/Skelf-Research/memwell-python"
# or
pip install "memwell-client[langchain] @ git+https://github.com/Skelf-Research/memwell-python"
```

`MemwellVectorStore` wraps `MemwellClient` or `AsyncMemwellClient` as a LangChain `VectorStore`.
Embeddings stay on the memwell server (`store.embeddings` is `None`, and any `embedding` passed to
`from_texts` / `afrom_texts` is ignored).

```python
from memwell_client import MemwellClient
from memwell_client.langchain import MemwellVectorStore

with MemwellClient() as mw:
    store = MemwellVectorStore(mw, "assistant", mode="hybrid", create=True)
    ids = store.add_texts(
        ["The user prefers short answers", "The user is learning Rust"],
        metadatas=[{"kind": "preference"}, {"kind": "fact"}],
    )

    hits = store.similarity_search_with_score("what is the user learning?", k=2)
    retriever = store.as_retriever(search_kwargs={"k": 2, "filter": {"kind": "preference"}})
    docs = retriever.invoke("answer style")

    store.delete(ids)
```

Async usage accepts `AsyncMemwellClient` directly (or alongside a sync client via `async_client=`):

```python
import asyncio
from memwell_client import AsyncMemwellClient
from memwell_client.langchain import MemwellVectorStore

async def main():
    async with AsyncMemwellClient() as mw:
        store = MemwellVectorStore(mw, "assistant")
        await store.aadd_texts(["Meeting with Sam moved to Friday"], ids=["note-1"])
        docs = await store.as_retriever().ainvoke("when is the meeting with Sam?")
        print(docs)

asyncio.run(main())
```

Notes:

- Search results expose the server ID as a string in `Document.id` and as an integer in
  `metadata["memwell_id"]`. If you pass custom IDs, `add_texts` returns them and stores them
  in `metadata["lc_id"]`. Use distinct names like `note-1` to avoid numeric ID collisions.
- `get_by_ids` and `delete(ids=...)` accept server IDs or custom IDs. They page through the
  collection to check for ambiguous matches before deleting. For large collections with known
  numeric server IDs, the client's direct `get_memory` and `delete` methods avoid this scan.
  Use `delete(filter=...)` separately.
- **Chunking:** `add_texts` sends `chunk=False` by default because LangChain callers chunk text
  before storing.
- Hybrid and keyword scores are returned as supplied by the server. Use
  `similarity_search_with_score` for raw scores. Only vector mode supports
  `similarity_search_with_relevance_scores`, which maps cosine scores from
  [-1, 1] to the [0, 1] range LangChain expects.
- **Client ownership:** Clients passed into `MemwellVectorStore` or `from_texts` / `afrom_texts`
  remain owned by the caller and are not closed by `store.close()` / `store.aclose()`. Clients
  created internally by `from_texts` / `afrom_texts` (when `client` is omitted) are closed by
  `store.close()` / `await store.aclose()` or context-manager exit.

## Use with LlamaIndex

Install the optional framework extra:

```bash
pip install "memwell-client[llama-index] @ git+https://github.com/Skelf-Research/memwell-python"
```

```python
from memwell_client import MemwellClient
from memwell_client.llama_index import MemwellRetriever

with MemwellClient() as mw:
    retriever = MemwellRetriever(mw, "assistant", k=3, mode="hybrid",
                                 filter={"kind": "preference"})
    for hit in retriever.retrieve("what answer style does the user prefer?"):
        print(hit.score, hit.node.text, hit.node.metadata)
```

Memwell embeds on the server; `QueryBundle.embedding` is ignored. Results are
`NodeWithScore` objects with string server IDs and raw server scores. Metadata
includes authoritative `document_id` and `collection` keys, replacing same-named
user metadata without modifying the original mapping.

`await retriever.aretrieve("query")` uses an `AsyncMemwellClient` supplied as
`async_client=`. Without one, it runs the supplied sync client in a worker thread,
using that client's endpoint and credentials. Callers own and close both clients.
Retrieval itself needs no LLM or client embedding model.

A query engine can also use this retriever. The following illustrative example
requires a separately configured LlamaIndex LLM and its provider dependencies;
answer synthesis has independent model and credential requirements:

```python
from llama_index.core.query_engine import RetrieverQueryEngine

# Within the client context above, after configuring your LlamaIndex LLM:
query_engine = RetrieverQueryEngine.from_args(retriever)
response = query_engine.query("what answer style does the user prefer?")
```

## Development

```bash
uv sync
uv run pytest                 # unit tests; integration test is skipped
MEMWELL_URL=http://127.0.0.1:8000 uv run pytest   # also run against a live server
uv run ruff check . && uv run ruff format --check .
```

## Contributing

Pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues
privately as described in [SECURITY.md](SECURITY.md).

## History

This repository was previously the client for a hosted service called Ulroy. Version 0.1.0 of
`memwell-client` is a rewrite for the self-hosted memwell API; the old `ulroy` package API is
not compatible.

## License

MIT. See [LICENSE](LICENSE).
