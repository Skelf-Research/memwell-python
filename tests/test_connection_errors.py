import asyncio

import httpx
import pytest

import memwell_client
from memwell_client import AsyncMemwellClient, MemwellAPIError, MemwellClient, MemwellError


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
def test_transport_errors_use_client_error_hierarchy(use_async, error_type):
    errors = []

    def handler(request):
        error = error_type("network unavailable", request=request)
        errors.append(error)
        raise error

    transport = httpx.MockTransport(handler)

    async def run():
        async with AsyncMemwellClient("http://mw.test:9000", transport=transport) as client:
            await client.health()

    with pytest.raises(MemwellError) as error:
        if use_async:
            asyncio.run(run())
        else:
            with MemwellClient("http://mw.test:9000", transport=transport) as client:
                client.health()
    assert isinstance(error.value, memwell_client.MemwellConnectionError)
    assert "MemwellConnectionError" in memwell_client.__all__
    assert error.value.__cause__ is errors[0]
    assert "http://mw.test:9000" in str(error.value)
    assert "network unavailable" in str(error.value)


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_http_errors_remain_api_errors(use_async):
    transport = httpx.MockTransport(lambda request: httpx.Response(503, json={"detail": "busy"}))

    async def run():
        async with AsyncMemwellClient("http://mw.test", transport=transport) as client:
            await client.health()

    with pytest.raises(MemwellAPIError) as error:
        if use_async:
            asyncio.run(run())
        else:
            with MemwellClient("http://mw.test", transport=transport) as client:
                client.health()
    assert error.value.status_code == 503
    assert error.value.detail == "busy"
