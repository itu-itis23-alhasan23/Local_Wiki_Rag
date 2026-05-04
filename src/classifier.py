"""Hand-written rule-based query classifier.

Pure functions, no LLM call. The classifier returns whether a query is asking
about a person, a place, both, or neither, based on:

1. Direct match against canonical entity names + curated alias lists.
2. Keyword heuristics (place vs person vocabulary) when nothing matches.
3. Carry-over from the previous user turn ("he" / "it" follow-ups).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from .entities import PEOPLE, PLACES


PLACE_KEYWORDS = {
    "where", "located", "location", "country", "city", "tower", "mountain",
    "wonder", "landmark", "building", "wall", "pyramid", "canyon", "bridge",
    "river", "ocean", "monument", "temple", "cathedral", "ruins", "falls",
    "valley", "island", "capital",
}

PERSON_KEYWORDS = {
    "born", "died", "death", "birth", "discovered", "invented", "wrote",
    "painted", "composed", "scientist", "physicist", "singer", "painter",
    "writer", "player", "footballer", "actor", "actress", "philosopher",
    "engineer", "mathematician", "chemist", "biologist", "artist",
    "leader", "president", "king", "queen", "musician",
}


@dataclass
class QueryRoute:
    query_type: str  # "person" | "place" | "mixed" | "unknown"
    matched_entities: List[dict] = field(default_factory=list)
    confidence: float = 0.0


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-ZÀ-ɏ]+", text.lower())


def _match_entities(q_lower: str, entities: List[dict]) -> List[dict]:
    """Return any entities whose canonical name or alias appears in ``q_lower``."""
    hits: List[dict] = []
    for ent in entities:
        keys = [ent["name"].lower()] + [a.lower() for a in ent.get("aliases", [])]
        for key in keys:
            # word-boundary match for safety: \b doesn't work for unicode well,
            # but our names are mostly ASCII; fall back to substring for the rest.
            if re.search(r"\b" + re.escape(key) + r"\b", q_lower):
                hits.append(ent)
                break
            if any(ord(c) > 127 for c in key) and key in q_lower:
                hits.append(ent)
                break
    return hits


def classify(query: str, previous_route: Optional[QueryRoute] = None) -> QueryRoute:
    """Classify ``query`` into person / place / mixed / unknown.

    ``previous_route`` lets follow-ups like "What did he win?" inherit the
    matched entities from the prior turn.
    """
    q = query.strip()
    if not q:
        return QueryRoute(query_type="unknown", matched_entities=[], confidence=0.0)
    q_lower = q.lower()

    people_hits = _match_entities(q_lower, PEOPLE)
    place_hits = _match_entities(q_lower, PLACES)

    if people_hits and place_hits:
        return QueryRoute("mixed", people_hits + place_hits, 1.0)
    if people_hits:
        return QueryRoute("person", people_hits, 1.0)
    if place_hits:
        return QueryRoute("place", place_hits, 1.0)

    # Nothing matched directly — try follow-up resolution via prior turn.
    pronoun_tokens = {"he", "she", "him", "her", "his", "hers", "they", "them",
                      "their", "it", "its"}
    tokens = set(_tokenize(q_lower))
    if previous_route and previous_route.matched_entities and (tokens & pronoun_tokens):
        # Inherit type and entities from the previous turn.
        return QueryRoute(
            query_type=previous_route.query_type,
            matched_entities=list(previous_route.matched_entities),
            confidence=0.6,
        )

    # Keyword heuristics.
    place_score = len(tokens & PLACE_KEYWORDS)
    person_score = len(tokens & PERSON_KEYWORDS)
    if place_score and place_score > person_score:
        return QueryRoute("place", [], 0.4)
    if person_score and person_score > place_score:
        return QueryRoute("person", [], 0.4)
    if place_score == person_score and place_score > 0:
        return QueryRoute("mixed", [], 0.3)

    return QueryRoute("unknown", [], 0.0)


def where_filter(route: QueryRoute) -> Optional[dict]:
    """Translate a route into a Chroma ``where`` clause."""
    if route.query_type == "person":
        return {"type": "person"}
    if route.query_type == "place":
        return {"type": "place"}
    # mixed / unknown → no filter
    return None
