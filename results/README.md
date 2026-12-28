# Evaluation results

Run `uv run python scripts/evaluate.py` to generate `eval_latest.json` locally.
Record actual runs below; do not report unexecuted/estimated metrics as measured.

| Version | Corpus | Chunk size | Overlap | Retriever | k | Golden questions | Recall@5 | Notes |
|---|---|---:|---:|---|---:|---:|---|
| v1 final (fill after run) | bundled 10 Markdown/TXT + assignment PDF | 800 chars | 150 chars | normalized MiniLM cosine similarity | 5 | 20 | pending execution |

## Cost tracking

`cost_log.jsonl` is populated by successful Gemini generation calls. Each line includes provider-reported input/output token counts and an estimated USD cost using Gemini 3.5 Flash-Lite standard global rates ($0.30/M input; $2.50/M output; price reference linked in the project README). Run 10 representative prompts and calculate the mean of the logged `estimated_cost_usd` values before claiming an average. The token/cost record is actual usage metadata; the USD figure is a list-price estimate.
