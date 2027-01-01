"""Interim controlled, topic-specific related-term expansion (for interface tests)."""
from preprocessing import tokenize

EXPAND_TERMS = {
    "tourism": ["visitors", "travel"],
    "geography": ["island", "location"],
    "architecture": ["building", "structure"],
    "translation": ["linguistic", "text"],
    "ipod": ["audio", "device"],
}

def expand_query(query):
    existing = set(tokenize(query))
    added = []
    for term in tokenize(query):
        for candidate in EXPAND_TERMS.get(term, []):
            if candidate not in existing:
                existing.add(candidate)
                added.append(candidate)
    return " ".join([query] + added), added
