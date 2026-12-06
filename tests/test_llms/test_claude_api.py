"""ClaudeAPI / AsyncClaudeAPI against a local fake Messages endpoint (no API key or network)."""
import asyncio
import json
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lagent.llms import AsyncClaudeAPI, ClaudeAPI

MESSAGE = {
    'id': 'msg_1',
    'type': 'message',
    'role': 'assistant',
    'model': 'claude-test',
    'content': [{'type': 'text', 'text': ' hello from the fake API '}],
    'stop_reason': 'end_turn',
    'stop_sequence': None,
    'usage': {'input_tokens': 3, 'output_tokens': 5},
}
BAD_REQUEST = {'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'something is wrong'}}
SAMPLING = {'temperature', 'top_p', 'top_k'}


@pytest.fixture
def fake_api(monkeypatch):
    """Serve /v1/messages locally; ``state['requests']`` records (path, body, anthropic-version).

    Like the real API, it rejects temperature, top_p and top_k on API version 2026-10-21.
    """
    state = {'requests': [], 'status': 200}

    class Handler(BaseHTTPRequestHandler):

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            version = self.headers.get('anthropic-version', '')
            state['requests'].append((self.path, body, version))
            status = 400 if version >= '2026-10-21' and SAMPLING & body.keys() else state['status']
            payload = json.dumps(MESSAGE if status == 200 else BAD_REQUEST).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('x-should-retry', 'false')  # no SDK-level retries
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state['url'] = f'http://127.0.0.1:{server.server_port}'
    monkeypatch.setenv('ANTHROPIC_BASE_URL', state['url'])
    yield state
    server.shutdown()
    server.server_close()


MESSAGES = [dict(role='system', content='be brief'), dict(role='user', content='hi')]


def test_claude_api_chat_returns_text(fake_api):
    llm = ClaudeAPI(model_type='claude-test', key='test-key')
    assert llm.chat(MESSAGES) == 'hello from the fake API'
    path, body, _ = fake_api['requests'][0]
    assert path == '/v1/messages'
    assert body['system'] == 'be brief'
    assert body['messages'] == [{'role': 'user', 'content': 'hi'}]
    assert not SAMPLING & body.keys()  # unset by default, so not sent


def test_async_claude_api_chat_returns_text(fake_api):
    llm = AsyncClaudeAPI(model_type='claude-test', key='test-key')
    assert asyncio.run(llm.chat(MESSAGES)) == 'hello from the fake API'


def test_sampling_params_are_sent_where_the_api_version_accepts_them(fake_api):
    # anthropic>=1.0 no longer takes temperature/top_p/top_k as keyword arguments of messages.create,
    # and anthropic>=2.0 sends API version 2026-10-21, which rejects them.
    llm = ClaudeAPI(model_type='claude-test', key='test-key', temperature=0.3, top_k=5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert llm.chat(MESSAGES) == 'hello from the fake API'
    _, body, version = fake_api['requests'][0]
    if version >= '2026-10-21':
        assert not SAMPLING & body.keys()
        assert any('temperature, top_k not sent' in str(w.message) for w in caught)
    else:
        assert body['temperature'] == 0.3
        assert body['top_k'] == 5
        assert 'top_p' not in body  # left unset, so not sent


def test_proxies_route_requests_through_the_proxy(fake_api, monkeypatch):
    # anthropic>=0.41 removed the ``proxies`` argument of the client.
    monkeypatch.setenv('ANTHROPIC_BASE_URL', 'http://claude.invalid')
    llm = AsyncClaudeAPI(model_type='claude-test', key='test-key', proxies={'http': fake_api['url']})
    assert asyncio.run(llm.chat(MESSAGES)) == 'hello from the fake API'
    path, _, _ = fake_api['requests'][0]
    assert path == 'http://claude.invalid/v1/messages'  # absolute URL: the request went to the proxy


def test_api_errors_reach_the_retry_handling(fake_api):
    fake_api['status'] = 400
    with pytest.raises(RuntimeError, match='Calling Claude failed after retrying for 1 times'):
        ClaudeAPI(model_type='claude-test', key='test-key', retry=1).chat(MESSAGES)

    import anthropic
    with pytest.raises(anthropic.BadRequestError):
        asyncio.run(AsyncClaudeAPI(model_type='claude-test', key='test-key', retry=1).chat(MESSAGES))
