"""Canonical lists of people and places ingested into the RAG corpus.

Each entity provides the display name, the exact Wikipedia article title used
to query the API, and a short list of lowercase aliases used by the rule-based
classifier for quick name matching.
"""

PEOPLE = [
    {"name": "Albert Einstein",          "wikipedia_title": "Albert Einstein",          "aliases": ["einstein"]},
    {"name": "Marie Curie",              "wikipedia_title": "Marie Curie",              "aliases": ["curie", "madame curie"]},
    {"name": "Leonardo da Vinci",        "wikipedia_title": "Leonardo da Vinci",        "aliases": ["da vinci", "leonardo"]},
    {"name": "William Shakespeare",      "wikipedia_title": "William Shakespeare",      "aliases": ["shakespeare"]},
    {"name": "Ada Lovelace",             "wikipedia_title": "Ada Lovelace",             "aliases": ["lovelace"]},
    {"name": "Nikola Tesla",             "wikipedia_title": "Nikola Tesla",             "aliases": ["tesla"]},
    {"name": "Lionel Messi",             "wikipedia_title": "Lionel Messi",             "aliases": ["messi"]},
    {"name": "Cristiano Ronaldo",        "wikipedia_title": "Cristiano Ronaldo",        "aliases": ["ronaldo", "cr7"]},
    {"name": "Taylor Swift",             "wikipedia_title": "Taylor Swift",             "aliases": ["swift"]},
    {"name": "Frida Kahlo",              "wikipedia_title": "Frida Kahlo",              "aliases": ["kahlo"]},
    {"name": "Isaac Newton",             "wikipedia_title": "Isaac Newton",             "aliases": ["newton"]},
    {"name": "Mahatma Gandhi",           "wikipedia_title": "Mahatma Gandhi",           "aliases": ["gandhi"]},
    {"name": "Pablo Picasso",            "wikipedia_title": "Pablo Picasso",            "aliases": ["picasso"]},
    {"name": "Wolfgang Amadeus Mozart",  "wikipedia_title": "Wolfgang Amadeus Mozart",  "aliases": ["mozart"]},
    {"name": "Cleopatra",                "wikipedia_title": "Cleopatra",                "aliases": []},
    {"name": "Galileo Galilei",          "wikipedia_title": "Galileo Galilei",          "aliases": ["galileo"]},
    {"name": "Charles Darwin",           "wikipedia_title": "Charles Darwin",           "aliases": ["darwin"]},
    {"name": "Stephen Hawking",          "wikipedia_title": "Stephen Hawking",          "aliases": ["hawking"]},
    {"name": "Vincent van Gogh",         "wikipedia_title": "Vincent van Gogh",         "aliases": ["van gogh"]},
    {"name": "Mustafa Kemal Atatürk",    "wikipedia_title": "Mustafa Kemal Atatürk",    "aliases": ["ataturk", "atatürk", "mustafa kemal"]},
]

PLACES = [
    {"name": "Eiffel Tower",             "wikipedia_title": "Eiffel Tower",             "aliases": []},
    {"name": "Great Wall of China",      "wikipedia_title": "Great Wall of China",      "aliases": ["great wall"]},
    {"name": "Taj Mahal",                "wikipedia_title": "Taj Mahal",                "aliases": []},
    {"name": "Grand Canyon",             "wikipedia_title": "Grand Canyon",             "aliases": []},
    {"name": "Machu Picchu",             "wikipedia_title": "Machu Picchu",             "aliases": []},
    {"name": "Colosseum",                "wikipedia_title": "Colosseum",                "aliases": ["coliseum"]},
    {"name": "Hagia Sophia",             "wikipedia_title": "Hagia Sophia",             "aliases": []},
    {"name": "Statue of Liberty",        "wikipedia_title": "Statue of Liberty",        "aliases": []},
    {"name": "Pyramids of Giza",         "wikipedia_title": "Giza pyramid complex",     "aliases": ["giza", "great pyramid"]},
    {"name": "Mount Everest",            "wikipedia_title": "Mount Everest",            "aliases": ["everest"]},
    {"name": "Sagrada Família",          "wikipedia_title": "Sagrada Família",          "aliases": ["sagrada familia"]},
    {"name": "Petra",                    "wikipedia_title": "Petra",                    "aliases": []},
    {"name": "Stonehenge",               "wikipedia_title": "Stonehenge",               "aliases": []},
    {"name": "Acropolis of Athens",      "wikipedia_title": "Acropolis of Athens",      "aliases": ["acropolis"]},
    {"name": "Christ the Redeemer",      "wikipedia_title": "Christ the Redeemer (statue)", "aliases": []},
    {"name": "Angkor Wat",               "wikipedia_title": "Angkor Wat",               "aliases": []},
    {"name": "Sydney Opera House",       "wikipedia_title": "Sydney Opera House",       "aliases": []},
    {"name": "Niagara Falls",            "wikipedia_title": "Niagara Falls",            "aliases": []},
    {"name": "Cappadocia",               "wikipedia_title": "Cappadocia",               "aliases": []},
    {"name": "Mount Fuji",               "wikipedia_title": "Mount Fuji",               "aliases": ["fuji"]},
]


def slugify(name: str) -> str:
    """Stable filesystem-safe slug used for raw cache files and chunk IDs."""
    out = []
    for ch in name.lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in (" ", "-", "_"):
            out.append("-")
    slug = "".join(out)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-")


def wikipedia_url(title: str) -> str:
    from urllib.parse import quote
    return f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
