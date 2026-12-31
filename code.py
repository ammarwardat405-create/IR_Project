"""Query reformulation (PRF) and before/after ranking comparison for Step 3."""

from pathlib import Path
import numpy as np
import pandas as pd

from preprocessing import preprocess_text
from ranked_search import RankedSearch


class QueryReformulator:
    def __init__(self, ranked_engine: RankedSearch):
        self.engine = ranked_engine
        self.feature_names = np.array(self.engine.vectorizer.get_feature_names_out())

    def reformulate_prf(
        self,
        query: str,
        top_docs: int = 3,
        num_expansion_terms: int = 3,
    ) -> dict:
        if not query or not query.strip():
            return {
                "original_query": query,
                "original_terms": [],
                "added_terms": [],
                "revised_query": "",
                "feedback_doc_ids": [],
            }

        _, original_terms = preprocess_text(query)
        original_term_set = set(original_terms)

        initial_results = self.engine.search(query, top_k=top_docs)
        if not initial_results:
            return {
                "original_query": query,
                "original_terms": original_terms,
                "added_terms": [],
                "revised_query": query.strip(),
                "feedback_doc_ids": [],
            }

        feedback_doc_ids = [r["doc_id"] for r in initial_results]
        doc_indices = self.engine.documents.index[
            self.engine.documents["doc_id"].isin(feedback_doc_ids)
        ].tolist()

        mean_tfidf = np.asarray(
            self.engine.document_vectors[doc_indices].mean(axis=0)
        ).ravel()

        ranked_term_indices = mean_tfidf.argsort()[::-1]
        added_terms = []
        for idx in ranked_term_indices:
            if mean_tfidf[idx] <= 0:
                break
            term = str(self.feature_names[idx])
            if term not in original_term_set and len(term) > 2:
                added_terms.append(term)
            if len(added_terms) >= num_expansion_terms:
                break

        revised_query = " ".join([query.strip()] + added_terms)
        return {
            "original_query": query.strip(),
            "original_terms": original_terms,
            "added_terms": added_terms,
            "revised_query": revised_query,
            "feedback_doc_ids": feedback_doc_ids,
        }

    @staticmethod
    def compute_metrics_at_5(retrieved_ids: list[str], relevant_ids: set[str]) -> dict:
        top5 = retrieved_ids[:5]
        hits = sum(1 for doc_id in top5 if doc_id in relevant_ids)
        precision_at_5 = hits / 5.0
        recall_at_5 = (hits / len(relevant_ids)) if relevant_ids else 0.0
        f1_at_5 = (
            (2 * precision_at_5 * recall_at_5) / (precision_at_5 + recall_at_5)
            if (precision_at_5 + recall_at_5) > 0
            else 0.0
        )
        return {
            "hits_at_5": hits,
            "precision_at_5": round(precision_at_5, 4),
            "recall_at_5": round(recall_at_5, 4),
            "f1_at_5": round(f1_at_5, 4),
        }


def main():
    base_dir = Path(__file__).resolve().parent
    docs_csv = base_dir / "dataset" / "documents.csv"
    if not docs_csv.exists():
        docs_csv = base_dir / "documents.csv"

    queries_csv = base_dir / "evaluation" / "queries.csv"
    if not queries_csv.exists():
        queries_csv = base_dir / "myraad_queries (1).csv"

    judgments_csv = base_dir / "evaluation" / "judgments.csv"
    if not judgments_csv.exists():
        judgments_csv = base_dir / "myraad_judgments (1).csv"

    queries_df = pd.read_csv(queries_csv)
    judgments_df = pd.read_csv(judgments_csv)
    relevant_map = (
        judgments_df[judgments_df["relevance"] == 1]
        .groupby("query_id")["doc_id"]
        .apply(set)
        .to_dict()
    )

    engine = RankedSearch(docs_csv)
    
    reformulator = QueryReformulator(engine)

    rows = []
    for _, row in queries_df.iterrows():
        qid = str(row["query_id"]).strip()
        q = str(row["query"]).strip()
        rel_docs = relevant_map.get(qid, set())

        info = reformulator.reformulate_prf(q, top_docs=3, num_expansion_terms=3)
        base_res = engine.search(info["original_query"], top_k=5)
        ref_res = engine.search(info["revised_query"], top_k=5)

        base_ids = [r["doc_id"] for r in base_res]
        ref_ids = [r["doc_id"] for r in ref_res]

        base_m = reformulator.compute_metrics_at_5(base_ids, rel_docs)
        ref_m = reformulator.compute_metrics_at_5(ref_ids, rel_docs)

        rows.append({
            "query_id": qid,
            "original_query": info["original_query"],
            "added_terms": ", ".join(info["added_terms"]),
            "revised_query": info["revised_query"],
            "relevant_docs": ", ".join(sorted(rel_docs)),
            "baseline_top5": ", ".join(base_ids),
            "reformulated_top5": ", ".join(ref_ids),
            "base_P@5": base_m["precision_at_5"],
            "ref_P@5": ref_m["precision_at_5"],
            "base_R@5": base_m["recall_at_5"],
            "ref_R@5": ref_m["recall_at_5"],
            "base_F1@5": base_m["f1_at_5"],
            "ref_F1@5": ref_m["f1_at_5"],
        })

    out_df = pd.DataFrame(rows)
    out_path = base_dir / "reformulation_comparison.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(out_df.to_string(index=False))
    print(f"\nSaved comparison to: {out_path}")


if __name__ == "__main__":
    main()
