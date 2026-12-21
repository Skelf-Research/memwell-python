# Contributing to memwell-python

Thanks for helping. Small, focused pull requests are easiest to review.

## Setup

```bash
git clone https://github.com/Skelf-Research/memwell-python
cd memwell-python
uv sync
uv run pytest
```

## Before you open a pull request

- `uv run ruff check .` and `uv run ruff format --check .` pass.
- `uv run pytest` passes, and new behaviour has a test. Unit tests
  run without a server (httpx MockTransport); add to `tests/test_integration.py` for
  behaviour that needs a live server.
- Keep the methods table in `README.md` in sync, and keep the sync and async clients matching.

## Issues

Bug reports should include what you ran, what you expected and what happened. Issues labelled
`good first issue` are a good place to start.

## Releasing

1. Move the `[Unreleased]` entries in `CHANGELOG.md` under a new `## [X.Y.Z] - YYYY-MM-DD` heading and set the same version in `pyproject.toml`.
2. Commit, then tag and push the tag: `git tag vX.Y.Z && git push origin vX.Y.Z`.
3. The Release workflow creates the GitHub Release with that changelog section as its notes. It fails if the section is missing.

By contributing you agree that your work is released under the MIT License.
