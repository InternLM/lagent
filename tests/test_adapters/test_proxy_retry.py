"""Bounded retry for transient upstream failures in :class:`SessionClient`."""

import asyncio
from contextlib import asynccontextmanager
import json

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from lagent.adapters.proxy import SessionClient


@asynccontextmanager
async def proxy_for(handler, **kwargs):
    app = web.Application()
    app.router.add_post('/v1/chat/completions', handler)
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


def _retry_proxy(handler, **kwargs):
    params = dict(retry_max_attempts=3, retry_backoff_base=0.01, retry_backoff_max=0.02, retry_jitter=0.0)
    params.update(kwargs)
    return proxy_for(handler, **params)


@pytest.mark.asyncio
async def test_gateway_504_is_retried_then_succeeds():
    calls = []

    async def handler(request):
        calls.append(await request.json())
        if len(calls) < 3:
            return web.Response(status=504, text='stream timeout')
        return web.json_response({'id': 'ok', 'choices': [{'message': {'content': 'done'}}]})

    async with _retry_proxy(handler) as proxy:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
            async with client.post(proxy.openai_base_url + '/chat/completions', json={'model': 'm'}) as response:
                assert response.status == 200
                assert (await response.json())['id'] == 'ok'
    assert len(calls) == 3
    assert all(call['model'] == 'm' for call in calls)


@pytest.mark.asyncio
async def test_retry_exhaustion_returns_last_upstream_status():
    calls = []

    async def handler(request):
        calls.append(1)
        return web.Response(status=504, text='stream timeout')

    async with _retry_proxy(handler, retry_max_attempts=3) as proxy:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
            async with client.post(proxy.openai_base_url + '/chat/completions', json={'model': 'm'}) as response:
                assert response.status == 504
                assert await response.text() == 'stream timeout'
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_request_timeout_includes_retry_backoff():
    calls = []

    async def handler(request):
        calls.append(1)
        return web.Response(status=504, headers={'Retry-After': '2'})

    async with _retry_proxy(
        handler, request_timeout=0.5, retry_backoff_base=2, retry_backoff_max=2
    ) as proxy:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as client:
            async with client.post(proxy.openai_base_url + '/chat/completions', json={'model': 'm'}) as response:
                assert response.status == 504
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_request_timeout_closes_started_stream():
    release_upstream = asyncio.Event()

    async def handler(request):
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        await response.write(b'data: first\n\n')
        await release_upstream.wait()
        return response

    async with proxy_for(handler, request_timeout=0.5) as proxy:
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as client:
                async with client.post(proxy.url + '/v1/messages', json={'stream': True}) as response:
                    assert await response.content.readline() == b'data: first\n'
                    with pytest.raises(aiohttp.ClientPayloadError):
                        await response.read()
        finally:
            release_upstream.set()


@pytest.mark.asyncio
async def test_default_single_attempt_is_unchanged():
    calls = []

    async def handler(request):
        calls.append(1)
        return web.Response(status=504, text='stream timeout')

    async with proxy_for(handler) as proxy:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
            async with client.post(proxy.openai_base_url + '/chat/completions', json={'model': 'm'}) as response:
                assert response.status == 504
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_stream_body_is_not_duplicated_across_retries():
    calls = []

    async def handler(request):
        calls.append(1)
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        await response.write(b'data: {"delta": "x"}\n\n')
        await response.write_eof()
        return response

    async with _retry_proxy(handler) as proxy:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
            async with client.post(proxy.url + '/v1/messages', json={'stream': True}) as response:
                assert response.status == 200
                assert await response.read() == b'data: {"delta": "x"}\n\n'
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_retry_phase_is_captured_for_diagnostics(tmp_path):
    calls = []

    async def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return web.Response(status=504, text='stream timeout')
        return web.json_response({'id': 'ok', 'choices': [{'message': {'content': 'done'}}]})

    capture = tmp_path / 'http.jsonl'
    async with _retry_proxy(handler, request_capture_path=str(capture)) as proxy:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
            async with client.post(proxy.openai_base_url + '/chat/completions', json={'model': 'm'}) as response:
                assert response.status == 200
    phases = [json.loads(line)['phase'] for line in (tmp_path / 'http.progress.jsonl').read_text().splitlines()]
    assert phases.count('forward_retry') == 1
    assert phases.count('forward_complete') == 1


def test_retry_delay_is_exponential_and_capped():
    proxy = SessionClient('unused', 'http://127.0.0.1:1', retry_backoff_base=10, retry_backoff_max=25, retry_jitter=0)
    assert [proxy._retry_delay(attempt) for attempt in (1, 2, 3)] == [10.0, 20.0, 25.0]
    assert proxy._retry_delay(3, retry_after=60) == 25.0
    assert proxy._retry_delay(1, retry_after=40) == 25.0


@pytest.mark.asyncio
async def test_client_disconnect_mid_stream_is_not_retried():
    calls = []

    async def handler(request):
        calls.append(1)
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        await response.write(b'data: partial\n\n')
        await response.write_eof()
        return response

    async with _retry_proxy(handler) as proxy:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
            response = await client.post(proxy.url + '/v1/messages', json={'stream': True})
            response.close()
            await asyncio.sleep(0.05)
    assert len(calls) == 1
