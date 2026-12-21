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
