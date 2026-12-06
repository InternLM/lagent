"""ClaudeAPI / AsyncClaudeAPI against a local fake Messages endpoint (no API key or network)."""
import asyncio
import json
import threading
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


@pytest.fixture
def fake_api(monkeypatch):
    """Serve /v1/messages locally; ``state['requests']`` records (path, body) of each request."""
    state = {'requests': [], 'status': 200}

    class Handler(BaseHTTPRequestHandler):

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            state['requests'].append((self.path, body))
            payload = json.dumps(MESSAGE if state['status'] == 200 else BAD_REQUEST).encode()
            self.send_response(state['status'])
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('x-should-retry', 'false')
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
    path, body = fake_api['requests'][0]
    assert path == '/v1/messages'
    assert body['system'] == 'be brief'
    assert body['messages'] == [{'role': 'user', 'content': 'hi'}]


def test_async_claude_api_chat_returns_text(fake_api):
    llm = AsyncClaudeAPI(model_type='claude-test', key='test-key')
    assert asyncio.run(llm.chat(MESSAGES)) == 'hello from the fake API'


def test_sampling_params_reach_the_request_body(fake_api):
    # anthropic>=1.0 no longer takes temperature/top_p/top_k as keyword arguments of messages.create.
    llm = ClaudeAPI(model_type='claude-test', key='test-key', temperature=0.3, top_k=5)
    llm.chat(MESSAGES)
    _, body = fake_api['requests'][0]
    assert body['temperature'] == 0.3
    assert body['top_k'] == 5
    assert 'top_p' not in body  # left unset, so not sent


def test_proxies_route_requests_through_the_proxy(fake_api, monkeypatch):
    # anthropic>=0.41 removed the ``proxies`` argument of the client.
    monkeypatch.setenv('ANTHROPIC_BASE_URL', 'http://claude.invalid')
    llm = AsyncClaudeAPI(model_type='claude-test', key='test-key', proxies={'http': fake_api['url']})
    assert asyncio.run(llm.chat(MESSAGES)) == 'hello from the fake API'
    path, _ = fake_api['requests'][0]
    assert path == 'http://claude.invalid/v1/messages'  # absolute URL: the request went to the proxy


def test_api_errors_reach_the_retry_handling(fake_api):
    fake_api['status'] = 400
    with pytest.raises(RuntimeError, match='Calling Claude failed after retrying for 1 times'):
        ClaudeAPI(model_type='claude-test', key='test-key', retry=1).chat(MESSAGES)

    import anthropic
    with pytest.raises(anthropic.BadRequestError):
        asyncio.run(AsyncClaudeAPI(model_type='claude-test', key='test-key', retry=1).chat(MESSAGES))
