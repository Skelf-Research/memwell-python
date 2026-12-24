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
        message = str(detail)
        if isinstance(detail, list) and detail:
            parts = []
            for error in detail:
                if not isinstance(error, dict) or "msg" not in error:
                    parts.append(str(error))
                    continue
                location = error.get("loc", ())
                location = (
                    ".".join(map(str, location))
                    if isinstance(location, (list, tuple))
                    else str(location)
                )
                parts.append(f"{location}: {error['msg']}" if location else str(error["msg"]))
            message = "; ".join(parts)
        super().__init__(f"memwell API error {status_code}: {message}")
