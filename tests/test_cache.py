"""Unit tests for the SQLite response cache."""
import os
import tempfile
from pathlib import Path

import pytest

from src import cache


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    return tmp_path / "cache.sqlite"


def test_miss_then_hit(tmp_db):
    key = cache.cache_key("Who is Einstein?", "llama3.2:3b", 5)
    assert cache.get_cached(key, path=tmp_db) is None
    cache.set_cached(key, "He was a physicist.", [{"name": "Albert Einstein"}],
                     path=tmp_db)
    hit = cache.get_cached(key, path=tmp_db)
    assert hit is not None
    assert hit["answer"] == "He was a physicist."
    assert hit["sources"] == [{"name": "Albert Einstein"}]


def test_key_normalization_whitespace_and_case():
    a = cache.cache_key("  who   is Einstein? ", "llama3.2:3b", 5)
    b = cache.cache_key("Who is Einstein?", "llama3.2:3b", 5)
    assert a == b


def test_different_models_yield_different_keys():
    a = cache.cache_key("hello", "llama3.2:3b", 5)
    b = cache.cache_key("hello", "qwen2.5:7b", 5)
    assert a != b


def test_different_topk_yield_different_keys():
    a = cache.cache_key("hello", "llama3.2:3b", 5)
    b = cache.cache_key("hello", "llama3.2:3b", 10)
    assert a != b


def test_clear_removes_entries(tmp_db):
    key = cache.cache_key("hi", "m", 1)
    cache.set_cached(key, "answer", [], path=tmp_db)
    assert cache.get_cached(key, path=tmp_db) is not None
    cache.clear(path=tmp_db)
    assert cache.get_cached(key, path=tmp_db) is None
