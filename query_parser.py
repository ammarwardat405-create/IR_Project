import csv
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ParsedQuery:
    mode: str                 # error | phrase | field | boolean | keyword
    raw: str
    terms: list[str]
    field: str | None = None
    error: str | None = None


def parse_query(raw_query: str) -> ParsedQuery:
    q = (raw_query or "").strip()
    if not q:
        return ParsedQuery("error", raw_query, [], error="Empty query: please enter a search query.")

    if q.count('"') % 2 != 0:
        return ParsedQuery("error", raw_query, [], error="Invalid syntax: unmatched quote.")

    if match := re.fullmatch(r'"([^"]+)"', q):
        terms = re.findall(r"[a-z0-9]+", match.group(1).lower())
        if not terms:
            return ParsedQuery("error", raw_query, [], error="Invalid phrase: no valid terms inside quotes.")
        return ParsedQuery("phrase", q, terms)

    if match := re.fullmatch(r"(title|text):([a-z0-9]+)", q, flags=re.IGNORECASE):
        return ParsedQuery(
            "field",
            q,
            [match.group(2).lower()],
            field=match.group(1).lower(),
        )

    if re.search(r"\b(AND|OR|NOT)\b", q):
        terms = re.findall(r"[a-z0-9]+", q.lower())
        return ParsedQuery("boolean", q, terms)

    terms = re.findall(r"[a-z0-9]+", q.lower())
    return ParsedQuery("keyword", q, terms)


def build_positional_index(csv_path: str | Path) -> dict[str, dict[str, list[int]]]:
    pos_index: dict[str, dict[str, list[int]]] = {}
    path = Path(csv_path)

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            doc_id = str(row.get("doc_id") or row.get("id") or idx)
            text = str(row.get("text") or row.get("processed_text") or "").lower()
            tokens = re.findall(r"[a-z0-9]+", text)
            for pos, term in enumerate(tokens):
                pos_index.setdefault(term, {}).setdefault(doc_id, []).append(pos)

    return pos_index


def search_phrase(pos_index: dict[str, dict[str, list[int]]], terms: list[str]) -> list[str]:
    if not terms:
        return []

    candidates = set(pos_index.get(terms[0], {}).keys())
    for term in terms[1:]:
        candidates &= set(pos_index.get(term, {}).keys())

    matches = []
    for doc_id in candidates:
        pos_lists = [pos_index[term][doc_id] for term in terms]
        if any(
            all((p0 + offset) in pos_lists[offset] for offset in range(1, len(terms)))
            for p0 in pos_lists[0]
        ):
            matches.append(doc_id)

    return sorted(matches, key=lambda x: int(x[1:]) if x[1:].isdigit() else x)


def search_field(csv_path: str | Path, field: str, term: str) -> list[str]:
    path = Path(csv_path)
    matches = []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            doc_id = str(row.get("doc_id") or row.get("id") or idx)
            content = str(row.get(field) or "").lower()
            if term in re.findall(r"[a-z0-9]+", content):
                matches.append(doc_id)

    return sorted(matches, key=lambda x: int(x[1:]) if x[1:].isdigit() else x)


def run_advanced_query(
    raw_query: str,
    csv_path: str | Path,
    pos_index: dict[str, dict[str, list[int]]] | None = None,
) -> dict:
    parsed = parse_query(raw_query)
    if parsed.error:
        return {"mode": parsed.mode, "error": parsed.error, "results": []}

    if parsed.mode == "phrase":
        index = pos_index if pos_index is not None else build_positional_index(csv_path)
        return {"mode": "phrase", "error": None, "results": search_phrase(index, parsed.terms)}

    if parsed.mode == "field":
        return {
            "mode": "field",
            "error": None,
            "results": search_field(csv_path, parsed.field or "title", parsed.terms[0]),
        }

    return {"mode": parsed.mode, "error": None, "results": []}


if __name__ == "__main__":
    csv_file = Path("dataset/documents.csv")
    if not csv_file.exists():
        csv_file = Path("documents.csv")

    pos_idx = build_positional_index(csv_file) if csv_file.exists() else {}

    samples = [
        '"coalition governments"',
        '"xyznonexistent phrase"',
        "title:antarctica",
        "title:xyznonexistent",
        "",
        '"unclosed quote',
    ]
    for q in samples:
        print(q, "->", run_advanced_query(q, csv_file, pos_idx))