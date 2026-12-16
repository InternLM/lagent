"""Body-level "provider" hint handling for /v1/messages forwarding.

The Sage gateway needs ``"provider": "anthropic"`` in the body; the self-hosted
routed proxy treats it as a backend selector and then rejects the request with
"Missing required header: anthropic-version" even when the header is present.
"""

from contextlib import asynccontextmanager

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from lagent.adapters.proxy import SessionClient


@asynccontextmanager
async def proxy_for(handler, **kwargs):
    app = web.Application()
    app.router.add_post('/v1/messages', handler)
    upstream = TestServer(app)
    await upstream.start_server()
    proxy = SessionClient('unused', str(upstream.make_url('')), **kwargs)
    await proxy.start()
    try:
        yield proxy
    finally:
        await proxy.stop()
        await upstream.close()


async def _forwarded_body(proxy, payload):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
        async with client.post(
            proxy.anthropic_base_url + '/v1/messages',
            json=payload,
            headers={'anthropic-version': '2023-06-01'},
        ) as response:
            assert response.status == 200


def _capture(calls):
    async def handler(request):
        calls.append(await request.json())
        return web.json_response({'id': 'msg', 'type': 'message', 'content': []})

    return handler


@pytest.mark.asyncio
async def test_default_adds_anthropic_provider_hint():
    calls = []
    async with proxy_for(_capture(calls), session_id_mode='string') as proxy:
        await _forwarded_body(proxy, {'model': 'm', 'messages': [], 'max_tokens': 8})
    assert calls[0]['provider'] == 'anthropic'


@pytest.mark.asyncio
async def test_provider_hint_can_be_disabled_and_stale_key_is_stripped():
    calls = []
    async with proxy_for(_capture(calls), session_id_mode='int', anthropic_provider=None) as proxy:
        await _forwarded_body(proxy, {'model': 'm', 'messages': [], 'max_tokens': 8, 'provider': 'anthropic'})
    assert 'provider' not in calls[0]
    assert isinstance(calls[0]['session_id'], int)


@pytest.mark.asyncio
async def test_provider_none_string_is_treated_as_disabled():
    calls = []
    async with proxy_for(_capture(calls), anthropic_provider='none') as proxy:
        await _forwarded_body(proxy, {'model': 'm', 'messages': [], 'max_tokens': 8})
    assert 'provider' not in calls[0]
