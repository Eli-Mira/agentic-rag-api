from __future__ import annotations

import pytest

from domain.parsing import extract_json_object


def test_plain_json_object() -> None:
    assert extract_json_object('{"a": 1}') == '{"a": 1}'


def test_fenced_json_with_preamble() -> None:
    text = 'Sure! Here you go:\n```json\n{"grades": [{"chunk_id": "c1"}]}\n```\nHope that helps.'
    assert extract_json_object(text) == '{"grades": [{"chunk_id": "c1"}]}'


def test_fenced_json_at_start_and_end() -> None:
    assert extract_json_object('```json\n{"a": 1}\n```') == '{"a": 1}'


def test_surrounding_prose_without_fence() -> None:
    assert extract_json_object('answer: {"answer": "x"} done') == '{"answer": "x"}'


def test_missing_object_raises() -> None:
    with pytest.raises(ValueError):
        extract_json_object("no braces here")


def test_unbalanced_braces_raise() -> None:
    with pytest.raises(ValueError):
        extract_json_object('{"a": 1')
