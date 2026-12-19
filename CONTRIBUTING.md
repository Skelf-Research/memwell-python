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

By contributing you agree that your work is released under the MIT License.
