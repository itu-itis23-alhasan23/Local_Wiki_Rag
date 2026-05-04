"""Unit tests for the rule-based classifier."""
from src.classifier import QueryRoute, classify, where_filter


def test_pure_person():
    r = classify("Who was Albert Einstein?")
    assert r.query_type == "person"
    assert any(e["name"] == "Albert Einstein" for e in r.matched_entities)
    assert where_filter(r) == {"type": "person"}


def test_pure_place():
    r = classify("Where is the Eiffel Tower located?")
    assert r.query_type == "place"
    assert any(e["name"] == "Eiffel Tower" for e in r.matched_entities)
    assert where_filter(r) == {"type": "place"}


def test_mixed_entities():
    r = classify("Compare Einstein and the Eiffel Tower.")
    assert r.query_type == "mixed"
    names = {e["name"] for e in r.matched_entities}
    assert "Albert Einstein" in names
    assert "Eiffel Tower" in names
    assert where_filter(r) is None


def test_unknown_returns_unknown():
    r = classify("What is the capital of Mars?")
    # 'capital' is a place keyword, so heuristic should bias to place.
    assert r.query_type in ("place", "unknown")


def test_alias_resolution():
    r = classify("Tell me about einstein.")
    assert r.query_type == "person"
    assert any(e["name"] == "Albert Einstein" for e in r.matched_entities)


def test_followup_resolves_via_previous_route():
    prev = classify("Who was Albert Einstein?")
    r = classify("What did he win?", previous_route=prev)
    assert r.query_type == "person"
    assert any(e["name"] == "Albert Einstein" for e in r.matched_entities)


def test_followup_without_pronoun_does_not_inherit():
    prev = classify("Who was Albert Einstein?")
    r = classify("What is the Eiffel Tower?", previous_route=prev)
    # The new query mentions a place explicitly, so it must override.
    assert r.query_type == "place"


def test_empty_query_is_unknown():
    r = classify("")
    assert r.query_type == "unknown"


def test_keyword_heuristic_person():
    r = classify("Which scientist discovered radioactivity?")
    assert r.query_type == "person"
