import pytest

from lagent.actions.parser import JsonParser, ParseError, TupleParser


class FakeAction:
    name = 'tool'
    is_toolkit = False
    description = {
        'name': 'run',
        'required': ['a', 'b'],
        'parameters': [{'name': 'a'}, {'name': 'b'}],
    }


@pytest.mark.parametrize('text', [
    '{"a": 1, "b": 2}',
    '```json\n{"a": 1, "b": 2}\n```',
    '```json\n{"a": 1, "b": 2}```',
    '```JSON\n{"a": 1, "b": 2}\n```',
    '```\n{"a": 1, "b": 2}\n```',
])
def test_json_parser_accepts_common_fence_styles(text):
    assert JsonParser(FakeAction()).parse_inputs(text) == {'a': 1, 'b': 2}


def test_tuple_parser_accepts_tuple():
    assert TupleParser(FakeAction()).parse_inputs('(1, 2)') == {'a': 1, 'b': 2}
    assert TupleParser(FakeAction()).parse_inputs((1, 2)) == {'a': 1, 'b': 2}


@pytest.mark.parametrize('text', ["'ab'", '123', "{'a': 1, 'b': 2}", '[1, 2]'])
def test_tuple_parser_rejects_non_tuple(text):
    with pytest.raises(ParseError):
        TupleParser(FakeAction()).parse_inputs(text)
