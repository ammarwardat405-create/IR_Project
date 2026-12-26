"""Interim positional index for web integration; replace with the team's Step 5 module."""
from collections import defaultdict
from preprocessing import tokenize

def build_positional_index(documents):
    index = defaultdict(dict)
    for doc_id, document in documents.items():
        for position, token in enumerate(tokenize(document["text"])):
            index[token].setdefault(doc_id, []).append(position)
    return dict(index)

def phrase_search(query, index):
    terms = tokenize(query)
    if not terms:
        raise ValueError("Enter a phrase containing at least one word.")
    candidates = set(index.get(terms[0], {}))
    for term in terms[1:]:
        candidates.intersection_update(index.get(term, {}))
    result = []
    for doc_id in sorted(candidates):
        position_sets = [set(index[t][doc_id]) for t in terms]
        if any(all(start+i in positions for i, positions in enumerate(position_sets))
               for start in position_sets[0]):
            result.append(doc_id)
    return result
