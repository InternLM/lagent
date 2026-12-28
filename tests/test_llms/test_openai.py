from unittest import IsolatedAsyncioTestCase, TestCase, mock

import aiohttp
import requests

from lagent.llms.openai import GPTAPI, AsyncGPTAPI

MESSAGES = [{'role': 'user', 'content': 'hello'}]
RATE_LIMIT = {'error': {'code': 'rate_limit_exceeded'}}
SUCCESS = {'choices': [{'message': {'content': 'ok'}}]}


class UnexpectedRequest(BaseException):
    """Stop a runaway retry loop even if the client catches Exception."""


class TestGPTAPIRetries(TestCase):
    @mock.patch('requests.post')
    def test_connection_error(self, post):
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                post.reset_mock()
                post.side_effect = [requests.ConnectionError, requests.ConnectionError, UnexpectedRequest]
                client = GPTAPI(key='offline', retry=2)
                with self.assertRaisesRegex(RuntimeError, '2 times'):
                    if streaming:
                        list(client.stream_chat(MESSAGES))
                    else:
                        client.chat(MESSAGES)
                self.assertEqual(post.call_count, 2)

    @mock.patch('time.sleep')
    @mock.patch('requests.post')
    def test_rate_limit(self, post, sleep):
        limited = mock.Mock()
        limited.json.return_value = RATE_LIMIT
        post.side_effect = [limited, limited, UnexpectedRequest]
        with self.assertRaisesRegex(RuntimeError, 'rate_limit_exceeded'):
            GPTAPI(key='offline', retry=2).chat(MESSAGES)
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(1)


class TestAsyncGPTAPIRetries(IsolatedAsyncioTestCase):
    @mock.patch('aiohttp.ClientSession')
    async def test_connection_error(self, session):
        post = session.return_value.__aenter__.return_value.post = mock.MagicMock()
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                post.reset_mock()
                post.side_effect = [aiohttp.ClientConnectionError, aiohttp.ClientConnectionError, UnexpectedRequest]
                client = AsyncGPTAPI(key='offline', retry=2)
                with self.assertRaisesRegex(RuntimeError, '2 times'):
                    if streaming:
                        await anext(client.stream_chat(MESSAGES))
                    else:
                        await client.chat(MESSAGES)
                self.assertEqual(post.call_count, 2)

    @mock.patch('asyncio.sleep')
    @mock.patch('time.sleep')
    @mock.patch('aiohttp.ClientSession')
    async def test_rate_limit(self, session, blocking_sleep, sleep):
        post = session.return_value.__aenter__.return_value.post = mock.MagicMock()
        response = post.return_value.__aenter__.return_value
        response.json = mock.AsyncMock(side_effect=[RATE_LIMIT, RATE_LIMIT, UnexpectedRequest])
        with self.assertRaisesRegex(RuntimeError, 'rate_limit_exceeded'):
            await AsyncGPTAPI(key='offline', retry=2).chat(MESSAGES)
        self.assertEqual(post.call_count, 2)
        sleep.assert_awaited_once_with(1)
        blocking_sleep.assert_not_called()

    @mock.patch('aiohttp.ClientSession')
    async def test_transient_error(self, session):
        post = session.return_value.__aenter__.return_value.post = mock.MagicMock()
        response = post.return_value.__aenter__.return_value
        response.json = mock.AsyncMock(side_effect=[aiohttp.ClientConnectionError, SUCCESS, UnexpectedRequest])
        self.assertEqual(await AsyncGPTAPI(key='offline', retry=2).chat(MESSAGES), 'ok')
        self.assertEqual(post.call_count, 2)
