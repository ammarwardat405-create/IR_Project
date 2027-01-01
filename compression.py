# Contributor: Yanal (yanal04)
# Team 15 - Phase 2
# Contribution: Step 4 - Index Compression using GZIP
"""Step 4: controlled preprocessing comparison and lossless positional-index compression."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from preprocessing import preprocess_text, tokenize
from positional_preview import build_positional_index

ROOT=Path(__file__).resolve().parent
def compress_index(index_path, compressed_path):
    source=index_path.read_bytes()
    original=json.loads(source)
    with compressed_path.open("wb") as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as out:
            out.write(source)
    restored=gzip.decompress(compressed_path.read_bytes())
    verified=restored==source and json.loads(restored)==original
    if not verified:
        raise ValueError("Lossless restoration failed.")
    s=len(source); c=compressed_path.stat().st_size
    return {"original_bytes":s,"compressed_bytes":c,"compression_ratio":s/c,
            "space_saving_percent":(1-c/s)*100,"lossless_verified":verified}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,help="Use the final Step 5 positional index JSON instead of the interim index.")
    args=parser.parse_args()
    with (ROOT/"dataset/documents.csv").open(encoding="utf-8-sig",newline="") as f:
        docs={r["doc_id"]:r for r in csv.DictReader(f)}
    out=ROOT/"step4_outputs"
    out.mkdir(exist_ok=True)
    doc=docs["D5"]; query="the island of Guam"
    # Compare the same normalization/stemming with and without stopword removal.
    # Use an excerpt for compact demonstration; positions remain in the original token stream.
    text=" ".join(doc["text"].split()[:38])
    _, kept_doc=preprocess_text(text,stopwords=set())
    _, removed_doc=preprocess_text(text)
    _, kept_query=preprocess_text(query,stopwords=set())
    _, removed_query=preprocess_text(query)
    index_path=args.index if args.index else out/"positional_index.json"
    if not args.index:
        index=build_positional_index(docs)
        index_path.write_text(json.dumps(index,ensure_ascii=False,separators=(",",":"),sort_keys=True),encoding="utf-8")
    report={"document_id":"D5","document_excerpt":text,"query":query,
            "retain_stopwords":{"document":kept_doc,"query":kept_query},
            "remove_stopwords":{"document":removed_doc,"query":removed_query},
            "matching_terms":{"retain_stopwords":sorted(set(kept_doc)&set(kept_query)),
                              "remove_stopwords":sorted(set(removed_doc)&set(removed_query))},
            "explanation":"Removing frequent function words reduces vocabulary noise for ranked matching. Both document and query use identical stemming. For exact phrases, retain all normalized surface tokens and their zero-based original positions; do not renumber filtered tokens.",
            "index_source":"team Step 5 index" if args.index else "interim positional index from actual Phase 1 documents",
            "compression":compress_index(index_path,out/"positional_index.json.gz")}
    (out/"compression_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
