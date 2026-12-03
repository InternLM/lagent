import asyncio
import json
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import IsolatedAsyncioTestCase, TestCase, mock

from lagent.actions import ActionExecutor, AsyncActionExecutor, AsyncWebBrowser, WebBrowser
from lagent.actions.web_browser import ContextSearch
from lagent.schema import ActionStatusCode, AgentMessage

SECRET = 'synthetic-"quote\\secret'
RESULT = {
    'title': 'Documentation',
    'url': 'https://example.com/docs',
    'description': 'Search snippet',
    'highlights': {'code': 'SUCCESS', 'highlights': ['Relevant passage']},
}


class SearchHandler(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.requests.append((dict(self.headers), body))
        query = body['query']
        status = int(query[5:]) if query.startswith('http-') else 200
        row = dict(RESULT)
        data = {'results': [row]}
        if query == 'empty':
            data = {'results': []}
        elif query.startswith('summary-'):
            row['highlights'] = {
                'summary-null': None,
                'summary-failed': {'code': 'FETCH_FAILED'},
                'summary-future': {'code': 'FUTURE_STATUS'},
                'summary-empty': {'code': 'SUCCESS', 'highlights': ['', ' ']},
            }[query]
        elif query == 'multiple':
            data['results'] = [
                row,
                {**row, 'url': 'https://example.com:8443/second'},
                {**row, 'url': 'https://third.test'},
            ]
        elif query == 'blocked':
            data['results'] = [{**row, 'url': 'https://excluded.example/a'}, row]
        elif query == 'partial':
            data['partial'] = True
        elif query == 'partial-type':
            data['partial'] = 'false'
        elif query == 'missing-results':
            data = {}
        elif query == 'null-results':
            data['results'] = None
        elif query == 'object-results':
            data['results'] = {}
        elif query == 'scalar-result':
            data['results'] = [SECRET]
        elif query == 'bad-title':
            row['title'] = [SECRET]
        elif query == 'bad-description':
            row['description'] = [SECRET]
        elif query.startswith('url-'):
            row['url'] = {
                'url-scheme': 'javascript:alert(1)',
                'url-user': 'https://user:password@example.com',
                'url-backslash': 'https://example.com\\evil',
                'url-control': 'https://example.com/\npath',
                'url-port': 'https://example.com:0/path',
                'url-host': 'https://exam%20ple.com/path',
            }[query]
        elif query.startswith('bad-highlights-'):
            row['highlights'] = {
                'bad-highlights-object': [],
                'bad-highlights-code': {'code': 1},
                'bad-highlights-missing-code': {},
                'bad-highlights-list': {'code': 'SUCCESS', 'highlights': SECRET},
                'bad-highlights-member': {'code': 'SUCCESS', 'highlights': [None]},
            }[query]
        if status != 200:
            data = {'error': SECRET}
        encoded = json.dumps(data).encode()
        if query == 'malformed':
            encoded = ('not-json' + SECRET).encode()
        elif query == 'oversized':
            encoded += b' ' * (2 * 1024 * 1024) + b'invalid-tail'
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(encoded)))
        if status == 301:
            self.send_header('Location', '/redirect-target')
        self.end_headers()
        try:
            if query.startswith('slow'):
                self.wfile.flush()
                time.sleep(1)
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError):
            pass


class NativeFixture:
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), SearchHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.endpoint = mock.patch(
            'lagent.actions.web_browser._CONTEXT_SEARCH_URL',
            f'http://127.0.0.1:{cls.server.server_port}/search',
            create=True,
        )
        cls.endpoint.start()

    @classmethod
    def tearDownClass(cls):
        cls.endpoint.stop()
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def call_sync(self, query, **kwargs):
        browser = WebBrowser('ContextSearch', api_key=SECRET, topk=2, **kwargs)
        executor = ActionExecutor(browser)
        result = executor(AgentMessage(content={'name': 'WebBrowser.search', 'parameters': {'query': query}})).content
        return browser, executor, result


class TestContextSearch(NativeFixture, TestCase):
    def test_native_schema_request_and_highlights(self):
        browser, executor, result = self.call_sync('success')
        self.assertIsInstance(browser.searcher, ContextSearch)
        self.assertEqual(result.state, ActionStatusCode.SUCCESS)
        self.assertEqual(browser.search_results[0]['summ'], 'Relevant passage')
        self.assertEqual(browser.search_results[0]['url'], RESULT['url'])
        self.assertNotIn(SECRET, json.dumps(executor.description()))
        headers, body = SearchHandler.requests[-1]
        self.assertEqual(headers['Authorization'], 'Bearer ' + SECRET)
        self.assertEqual(body, {'query': 'success', 'numResults': 2, 'highlightsOptions': {'enabled': True}})

    def test_empty_results_and_labelled_summary(self):
        browser, _, result = self.call_sync('empty')
        self.assertEqual(result.state, ActionStatusCode.SUCCESS)
        self.assertEqual(browser.search_results, {})
        for query in ['summary-null', 'summary-failed', 'summary-future', 'summary-empty']:
            with self.subTest(query=query):
                browser, _, result = self.call_sync(query)
                self.assertEqual(result.state, ActionStatusCode.SUCCESS)
                self.assertEqual(browser.search_results[0]['summ'], 'Search description: Search snippet')

    def test_count_and_existing_blacklist(self):
        browser, _, result = self.call_sync('multiple')
        self.assertEqual(result.state, ActionStatusCode.SUCCESS)
        self.assertEqual(len(browser.search_results), 2)
        self.assertTrue(':8443/' in browser.search_results[1]['url'])
        browser, _, result = self.call_sync('blocked', black_list=['excluded.example'])
        self.assertEqual(result.state, ActionStatusCode.SUCCESS)
        self.assertEqual(len(browser.search_results), 1)
        self.assertEqual(browser.search_results[0]['url'], RESULT['url'])

    def test_provider_failures_are_native_errors_without_secret_or_stale_results(self):
        browser, executor, _ = self.call_sync('success')
        queries = [
            'http-301',
            'http-401',
            'http-402',
            'http-403',
            'http-429',
            'http-500',
            'malformed',
            'oversized',
            'partial',
            'partial-type',
            'missing-results',
            'null-results',
            'object-results',
            'scalar-result',
            'bad-title',
            'bad-description',
            'url-scheme',
            'url-user',
            'url-backslash',
            'url-control',
            'url-port',
            'url-host',
            'bad-highlights-object',
            'bad-highlights-code',
            'bad-highlights-missing-code',
            'bad-highlights-list',
            'bad-highlights-member',
        ]
        for query in queries:
            with self.subTest(query=query):
                result = executor(
                    AgentMessage(content={'name': 'WebBrowser.search', 'parameters': {'query': query}})
                ).content
                self.assertEqual(result.state, ActionStatusCode.API_ERROR)
                self.assertIsNone(browser.search_results)
                text = repr(result) + json.dumps(result.__dict__, default=str)
                for secret in [SECRET, json.dumps(SECRET)[1:-1], repr(SECRET)[1:-1]]:
                    self.assertNotIn(secret, text)

    def test_invalid_key_query_and_count_prevent_network(self):
        before = len(SearchHandler.requests)
        for key in ['', ' ', 'line\r\nkey']:
            browser = WebBrowser('ContextSearch', api_key=key)
            self.assertEqual(browser({'query': 'success'}, 'search').state, ActionStatusCode.API_ERROR)
        for query in ['', ' ', 'x' * 501, None, 1]:
            browser = WebBrowser('ContextSearch', api_key=SECRET)
            self.assertEqual(browser({'query': query}, 'search').state, ActionStatusCode.API_ERROR)
        for count in [0, 101, True]:
            browser = WebBrowser('ContextSearch', api_key=SECRET, topk=count)
            self.assertEqual(browser({'query': 'success'}, 'search').state, ActionStatusCode.API_ERROR)
        self.assertEqual(len(SearchHandler.requests), before)

    def test_existing_provider_error_behavior_is_preserved(self):
        browser = WebBrowser()
        with mock.patch.object(browser.searcher, 'search', side_effect=ValueError('existing-provider-error')):
            with warnings.catch_warnings(record=True) as caught:
                result = browser({'query': 'unrelated'}, 'search')
        self.assertEqual(result.state, ActionStatusCode.SUCCESS)
        self.assertEqual(browser.search_results, {})
        self.assertTrue(caught)


class TestAsyncContextSearch(NativeFixture, IsolatedAsyncioTestCase):
    async def test_native_async_and_sync_browser_inside_running_loop(self):
        browser = AsyncWebBrowser('ContextSearch', api_key=SECRET, topk=2)
        executor = AsyncActionExecutor(browser)
        result = (
            await executor(
                AgentMessage(content={'name': 'AsyncWebBrowser.search', 'parameters': {'query': 'success'}})
            )
        ).content
        self.assertEqual(result.state, ActionStatusCode.SUCCESS)
        self.assertEqual(browser.search_results[0]['summ'], 'Relevant passage')
        _, _, sync_result = self.call_sync('success')
        self.assertEqual(sync_result.state, ActionStatusCode.SUCCESS)

    async def test_async_failure_clears_previous_success(self):
        browser = AsyncWebBrowser('ContextSearch', api_key=SECRET)
        await browser({'query': 'success'}, 'search')
        result = await browser({'query': ['http-401', 'slow-cancel']}, 'search')
        self.assertEqual(result.state, ActionStatusCode.API_ERROR)
        self.assertIsNone(browser.search_results)
        self.assertNotIn(SECRET, repr(result))

    async def test_async_cancellation_closes_child_searches(self):
        browser = AsyncWebBrowser('ContextSearch', api_key=SECRET)
        task = asyncio.create_task(browser.search(['slow-one', 'slow-two']))
        await asyncio.sleep(0.05)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        self.assertFalse(any('ContextSearch.asearch' in repr(t.get_coro()) for t in asyncio.all_tasks()))
