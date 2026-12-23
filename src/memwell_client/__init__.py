"""Python client for a self-hosted memwell server."""

from memwell_client.client import AsyncMemwellClient, MemwellClient
from memwell_client.errors import MemwellAPIError, MemwellConnectionError, MemwellError

__version__ = "0.1.0"

__all__ = [
    "AsyncMemwellClient",
    "MemwellAPIError",
    "MemwellClient",
    "MemwellConnectionError",
    "MemwellError",
]
