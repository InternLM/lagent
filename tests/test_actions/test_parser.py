from unittest import TestCase

from lagent.actions import BaseAction, TupleParser
from lagent.schema import ActionStatusCode


class JoinAction(BaseAction):

    def run(self, first: str, second: str = '') -> str:
        """Join two strings."""
        return first + second


class TestTupleParser(TestCase):

    def setUp(self):
        self.action = JoinAction(parser=TupleParser)

    def test_reject_non_tuple_literals(self):
        for inputs in ("('ab')", '(42)', "['a', 'b']", "{'a': 'b'}"):
            with self.subTest(inputs=inputs):
                self.assertEqual(self.action(inputs).state,
                                 ActionStatusCode.ARGS_ERROR)

    def test_tuple_arguments(self):
        for inputs in ("('ab',)", ('a', 'b')):
            with self.subTest(inputs=inputs):
                result = self.action(inputs)
                self.assertEqual(result.state, ActionStatusCode.SUCCESS)
                self.assertEqual(result.result[0]['content'], 'ab')
