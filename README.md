# Corporate Silence: Can Deep Learning Detect What Executives Are Not Saying?
APAN5910 | Phase 1–3 starter

Research question: Does question context improve classification of management-response directness? Can a context-aware classifier avoid flagging relevant uncertainty?

## Run
Python 3.11–3.13 and uv required. From the repository root:

```
uv sync
uv run python src/prepare_data.py
uv run python src/baseline.py
```
If automatic download fails, download the parquet from https://huggingface.co/datasets/FutureMa/EvasionBench/tree/main and save as `data/evasion.parquet`.

Data: Ma, Lin & Yang (2026), EvasionBench, https://arxiv.org/abs/2601.09142. Dataset card declares Apache 2.0. Labels are AI-generated. Do not interpret predictions as proof of dishonesty. Supplementary source: https://github.com/gtfintechlab/SubjECTive-QA (not yet integrated).

The pipeline removes missing/blank texts, conflicting duplicate pairs and repeated pairs, then groups identical normalized answers before a reproducible approximate 70/15/15 split. Question overlap and company-level leakage remain possible. Validation is for model selection; hold test data until final evaluation. Baselines use balanced logistic regression; later phases will implement PyTorch BiLSTM and attention. No real-data results are claimed yet.

Record actual coding-agent assistance, tests, user review and changes in DEVELOPMENT.md. Commit each real stage separately. Do not fabricate Git history or personal reflections.
