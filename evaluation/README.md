# evaluation/ (Implemented: Milestone 8)

Empirical held-out evaluation and probing in pure C++20:
- `evaluator.{hpp,cpp}`: `Evaluator` computing held-out `.mvt` shard perplexity, domain-separated `val_ppl_en`, `val_ppl_sw`, and `val_ppl_code`, tokenizer bytes/token fertility, deterministic KV-cached greedy generation probes, and structured `eval_report.json` export.
