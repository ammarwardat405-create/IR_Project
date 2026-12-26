# Team 15 — Phase 2 integration starter (Steps 4 and 6)

This local web application uses the **existing 500-document Phase 1 SQuAD collection and original RankedSearch / Boolean Search functions**. Original document IDs are preserved. Original CLI and preprocessing files are retained. A local standard-library Python HTTP server connects the browser to the actual engine.

## Run
1. Extract this ZIP on a computer and open the folder in VS Code.
2. Install Python 3.10+ and run:
   ```
   python -m pip install -r requirements.txt
   python app.py
   ```
3. Open http://127.0.0.1:8000 in your browser.
4. Stop the server with Ctrl+C.

## Search examples
- Ranked: guam geography (with or without query reformulation).
- Boolean: guam AND island.
- Phrase: "island chain".
- Wildcard: archit*.
- Empty or invalid: submit an empty query, or an unmatched quote.
- Evaluation tab: five test queries, per-query top five and mean metrics. Relevance is provisional and pool-based.

## Step 4
Run `python compression.py`. The outputs contain a controlled comparison of the original Phase 1 preprocessing pipeline (same document and query, retain vs remove stopwords), an interim real-corpus positional index JSON, gzip file and measured verification report. Once the teammate's final positional index is ready, run `python compression.py --index path/to/final_index.json` to calculate final compression results.

## Integration remaining
The Phase 1 code and data were copied, not changed on GitHub. The original ranked module filename contained " (1)"; renamed here to satisfy the existing import; the CSV loader now handles UTF-8 BOM to preserve the original IDs. Dependencies updated to match actual imports.
- Steps 2/5: interim phrase/wildcard positional implementation lives in positional_preview.py. Replace with the teammate's final parser/index and persistence method.
- Step 3: interim related-term expansion lives in reformulation_preview.py. Replace with the team's final expansion technique.
- Step 1: the preliminary AI-assisted judgments must be independently reviewed and approved by the team. If the final ranker or expansion changes, update the pooled judgments before calculating metrics.
- Step 4: recompute compression with the final Step 5 index.
- Step 6: verify actual web rendering at desktop and mobile widths on the submission computer.
- Step 7: prepare final team PDF and narrated demonstration. Cite AI assistance and the original SQuAD dataset.

This is a working integration starter, not a claim that all 14 marks are complete.
