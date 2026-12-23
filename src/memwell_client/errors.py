from __future__ import annotations


class MemwellError(Exception):
    """Base class for client errors."""


class MemwellConnectionError(MemwellError):
    """A network connection or transport operation failed."""


class MemwellAPIError(MemwellError):
    """The server answered with an error status."""

    def __init__(self, status_code: int, detail: object):
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"memwell API error {status_code}: {detail}")
