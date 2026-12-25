# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Validation errors (422) have a readable message while preserving the raw detail (#7).
- `delete(ids="12")` raises `TypeError` instead of deleting memories 1 and 2 (#8).

### Changed

- Rewritten as `memwell-client` for self-hosted memwell servers; the old `ulroy` package API is not compatible.

### Added

- Optional LlamaIndex `MemwellRetriever` with sync and async retrieval using server-side embeddings.

- `MemwellConnectionError` for network failures, so callers can catch network and API errors with `MemwellError` (#6).

- Blocking and asyncio clients with the same methods, depending only on `httpx`.
- Collection management, adding memories with optional chunking, vector/keyword/hybrid search, metadata updates and deletes by id, filter or document.
- `MemwellAPIError` with the server status code and detail.
- Integration test that runs against a real memwell server in CI.

[Unreleased]: https://github.com/Skelf-Research/memwell-python/commits/main
