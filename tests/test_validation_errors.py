import asyncio

import httpx
import pytest

from memwell_client import AsyncMemwellClient, MemwellAPIError, MemwellClient


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "detail, message",
    [
        (
            [{"loc": ["body", "k"], "msg": "Input should be greater than or equal to 1"}],
            "body.k: Input should be greater than or equal to 1",
        ),
        (
            [
                {"loc": ["body", "items", 0], "msg": "Required"},
                {"loc": ["query", "limit"], "msg": "Invalid"},
            ],
            "body.items.0: Required; query.limit: Invalid",
        ),
        ([{"msg": "Invalid request"}], "Invalid request"),
        ("Collection not found", "Collection not found"),
    ],
)
def test_validation_error_message_preserves_raw_detail(use_async, detail, message):
    transport = httpx.MockTransport(lambda request: httpx.Response(422, json={"detail": detail}))

    async def run():
        async with AsyncMemwellClient("http://mw.test", transport=transport) as client:
            await client.search("notes", "x", k=0)

    with pytest.raises(MemwellAPIError) as error:
        if use_async:
            asyncio.run(run())
        else:
            with MemwellClient("http://mw.test", transport=transport) as client:
                client.search("notes", "x", k=0)
    assert str(error.value) == f"memwell API error 422: {message}"
    assert error.value.status_code == 422
    assert error.value.detail == detail
