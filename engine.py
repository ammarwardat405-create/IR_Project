"""Web adapter: uses Team 15's Phase 1 Boolean and TF-IDF engines."""
import csv
import re
from pathlib import Path
from collections import defaultdict
from preprocessing import tokenize
from inverted_index import load_processed_corpus, build_inverted_index
from boolean_search import search_text_query
from ranked_search import RankedSearch
from positional_preview import build_positional_index, phrase_search
from reformulation_preview import expand_query

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "dataset/documents.csv"
DEMO = False  # actual Phase 1 documents
EVALUATION_DRAFT = True  # provisional AI-assisted judgments, not team-approved
with CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
    DOCUMENTS = {row["doc_id"]: row for row in csv.DictReader(f)}
CORPUS = load_processed_corpus(CSV_PATH)
assert set(CORPUS) == set(DOCUMENTS), "Document IDs must be identical."
INDEX = build_inverted_index(CORPUS)
ALL_DOCS = set(CORPUS)
RANKER = RankedSearch(CSV_PATH)
POSITIONAL = build_positional_index(DOCUMENTS)

def result(doc_id, score=None):
    doc = DOCUMENTS[doc_id]
    title = doc["title"].replace("_", " ")
    return {"doc_id": doc_id, "title": title,
            "snippet": doc["text"][:260] + ("…" if len(doc["text"]) > 260 else ""),
            "score": score}

def boolean_query(query):
    # Validate the simple, same-operator syntax supported by Phase 1.
    parts = query.split()
    if not parts:
        raise ValueError("Enter a search query.")
    is_term = lambda t: bool(re.fullmatch(r"[a-zA-Z0-9]+", t)) and t.upper() not in {"AND","OR","NOT"}
    if len(parts) == 1 and is_term(parts[0]):
        normalized = parts[0].lower()
    elif len(parts) == 2 and parts[0].upper() == "NOT" and is_term(parts[1]):
        normalized = "NOT " + parts[1].lower()
    elif len(parts) >= 3 and len(parts)%2==1 and all(is_term(t) for t in parts[0::2]) and len({t.upper() for t in parts[1::2]})==1 and parts[1].upper() in {"AND","OR"}:
        normalized = (" "+parts[1].upper()+" ").join(t.lower() for t in parts[0::2])
    else:
        raise ValueError("Use a single word, NOT word, or terms joined by the same AND or OR operator.")
    return search_text_query(normalized, INDEX, ALL_DOCS)

def search(query, mode, top_k, expand):
    query = query.strip()
    if not query:
        raise ValueError("Enter a search query.")
    if query.count('"') % 2:
        raise ValueError("Unmatched quotation mark. Close the quoted phrase.")
    revised = query
    added = []
    if mode == "ranked":
        if '"' in query:
            if query.startswith('"') and query.endswith('"') and query.count('"') == 2:
                mode = "phrase"
            else:
                raise ValueError("Select Exact phrase for a quoted phrase.")
        else:
            if expand:
                revised, added = expand_query(query)
            ranked = RANKER.search(revised, top_k)
            results = [result(r["doc_id"], float(r["score"])) for r in ranked]
    if mode == "boolean":
        results = [result(d) for d in sorted(boolean_query(query))]
    elif mode == "phrase":
        phrase = query[1:-1] if query.startswith('"') and query.endswith('"') else query
        if '"' in phrase:
            raise ValueError("Use only one quoted phrase.")
        results = [result(d) for d in phrase_search(phrase, POSITIONAL)]
    elif mode == "wildcard":
        if not re.fullmatch(r"[a-zA-Z0-9]+\*", query):
            raise ValueError("Use a word prefix followed by *, e.g. archit*.")
        prefix = query[:-1].lower()
        ids = {d for term, postings in POSITIONAL.items() if term.startswith(prefix) for d in postings}
        results = [result(d) for d in sorted(ids)]
    elif mode != "ranked":
        raise ValueError("Unknown search mode.")
    return {"results": results, "original_query": query, "revised_query": revised,
            "added_terms": added, "mode": mode}

def metrics(results, relevant):
    hits = len({r["doc_id"] for r in results[:5]} & relevant)
    p = hits/5
    r = hits/len(relevant)
    return {"precision":p, "recall":r, "f1":2*p*r/(p+r) if p+r else 0}

def evaluate():
    with (ROOT/"evaluation/queries.csv").open(encoding="utf-8-sig",newline="") as f:
        queries=list(csv.DictReader(f))
    judgments=defaultdict(dict)
    with (ROOT/"evaluation/judgments.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            judgments[row["query_id"]][row["doc_id"]]=int(row["relevant"])
    rows=[]
    for q in queries:
        judged=judgments[q["query_id"]]
        relevant={d for d,v in judged.items() if v==1}
        if not relevant:
            raise ValueError("Each query must have one judged relevant document.")
        runs={}
        for name, expansion in (("baseline",False),("reformulated",True)):
            run=search(q["query"],"ranked",5,expansion)
            if not {r["doc_id"] for r in run["results"]} <= set(judged):
                raise ValueError("Unjudged document in top 5. Update the relevance pool before computing metrics.")
            runs[name]={"query":run["revised_query"],"results":run["results"],"metrics":metrics(run["results"],relevant)}
        rows.append({**q,"relevant":sorted(relevant),**runs})
    averages={run:{m:sum(q[run]["metrics"][m] for q in rows)/len(rows)
                   for m in ("precision","recall","f1")}
              for run in ("baseline","reformulated")}
    return {"queries":rows,"averages":averages,"pool_based":True,"draft":EVALUATION_DRAFT}
