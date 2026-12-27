"""Check that MemwellClient, AsyncMemwellClient, and README stay in sync."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from memwell_client import AsyncMemwellClient, MemwellClient

SYNC_ONLY_LIFECYCLE = {"close", "__enter__", "__exit__"}
ASYNC_ONLY_LIFECYCLE = {"aclose", "__aenter__", "__aexit__"}
README_PATH = Path(__file__).resolve().parent.parent / "README.md"


def _public_methods(cls: type, excluded: set[str]) -> set[str]:
    return {
        name
        for name, value in inspect.getmembers(cls)
        if not name.startswith("_") and name not in excluded and callable(value)
    }


def _signature_params(func: object) -> list[tuple[str, inspect._ParameterKind, object]]:
    sig = inspect.signature(func)
    return [(param.name, param.kind, param.default) for param in sig.parameters.values()]


def _readme_methods(readme_text: str) -> set[str]:
    match = re.search(
        r"^## Methods\s*\n(.*?)(?=^## |\Z)", readme_text, flags=re.MULTILINE | re.DOTALL
    )
    assert match is not None, "README.md is missing a '## Methods' section"

    table_lines = [
        line.strip() for line in match.group(1).splitlines() if line.strip().startswith("|")
    ]
    assert len(table_lines) >= 3, "README.md '## Methods' section is missing its Markdown table"

    names: set[str] = set()
    for line in table_lines[2:]:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if not cells:
            continue
        names.update(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)\s*\(", cells[0]))
    return names


def test_sync_and_async_public_methods_match() -> None:
    sync_methods = _public_methods(MemwellClient, SYNC_ONLY_LIFECYCLE)
    async_methods = _public_methods(AsyncMemwellClient, ASYNC_ONLY_LIFECYCLE)

    missing_async = sorted(sync_methods - async_methods)
    missing_sync = sorted(async_methods - sync_methods)
    assert not missing_async, f"AsyncMemwellClient is missing methods: {missing_async}"
    assert not missing_sync, f"MemwellClient is missing methods: {missing_sync}"

    for name in sorted(sync_methods):
        sync_method = getattr(MemwellClient, name)
        async_method = getattr(AsyncMemwellClient, name)
        assert inspect.iscoroutinefunction(async_method), (
            f"AsyncMemwellClient.{name} must be a coroutine function"
        )
        assert _signature_params(sync_method) == _signature_params(async_method), (
            f"Signature mismatch for {name}: "
            f"sync={inspect.signature(sync_method)} vs async={inspect.signature(async_method)}"
        )


def test_lifecycle_methods_match() -> None:
    for name in sorted(SYNC_ONLY_LIFECYCLE):
        assert callable(getattr(MemwellClient, name, None)), f"MemwellClient.{name} is missing"
    for name in sorted(ASYNC_ONLY_LIFECYCLE):
        method = getattr(AsyncMemwellClient, name, None)
        assert inspect.iscoroutinefunction(method), (
            f"AsyncMemwellClient.{name} must be a coroutine function"
        )


def test_readme_methods_table_lists_all_public_methods() -> None:
    public_methods = _public_methods(MemwellClient, SYNC_ONLY_LIFECYCLE)
    documented_methods = _readme_methods(README_PATH.read_text(encoding="utf-8"))

    missing_docs = sorted(public_methods - documented_methods)
    extra_docs = sorted(documented_methods - public_methods)
    assert not missing_docs, f"README.md methods table is missing: {missing_docs}"
    assert not extra_docs, f"README.md methods table lists unknown methods: {extra_docs}"
