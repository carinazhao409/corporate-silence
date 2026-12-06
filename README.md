# Corporate Silence
### Can Deep Learning Detect What Executives Are Not Saying?

**Reading between the lines of earnings calls using deep learning**  
APAN5910 · Applied Analytics · Financial NLP research project

![Python](https://img.shields.io/badge/Python-3.11–3.13-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-CPU-orange) ![Tests](https://img.shields.io/badge/local_tests-13_passed-green)

## Research overview

Earnings calls provide analysts with information that financial statements alone cannot capture. However, an executive can deliver a lengthy, polished response without addressing the central question. This project investigates whether sequence models can identify such responses and whether the analyst's question provides useful context beyond the answer itself.

The intended application is **analyst review prioritization**, not automated judgments about management integrity. A relevant explanation of uncertainty should not automatically be treated as evasive. The system predicts linguistic response categories, not intent, dishonesty or investment outcomes.

| Cleaned Q&A pairs | Experiments | Best neural validation Macro-F1 | Local tests |
|---:|---:|---:|---:|
| 16,658 | 8 | 54.83% | 13/13 |

## Research questions

1. Does adding question context improve response classification relative to answer-only models?
2. Can question-conditioned attention and class weighting improve minority-class detection?
3. How do screening thresholds change the trade-off between missed evasive responses and analyst review workload?

The results are mixed: attention and regularization improve the neural models, but a simple lexical baseline remains competitive on held-out data. Context sensitivity is investigated rather than assumed.

## Dataset and preprocessing

The project uses [EvasionBench](https://huggingface.co/datasets/FutureMa/EvasionBench), a collection of earnings-call question–answer pairs. The source field `eva4b_label` contains AI-generated reference labels. The dataset card declares Apache 2.0; consult the source for its current terms. These labels are weak supervision, not independently established human ground truth.

| Reference class | Meaning | Cleaned count | Share |
|---|---|---:|---:|
| `direct` | Addresses the question | 8,721 | 52.35% |
| `intermediate` | Partial or less direct response | 7,327 | 43.99% |
| `fully_evasive` | Avoids the central question | 610 | 3.66% |

![Cleaned class distribution](experiments/class_distribution.png)

From 16,726 original rows, 16,658 remain after removing missing or blank records, conflicting duplicate pairs (8 rows), and repeated normalized pairs. Text keys use case folding and whitespace normalization. Identical normalized answers are grouped before stratified splitting, using each group's modal label and seed 42. This prevents exact normalized answer overlap, but not company-level, call-level or near-duplicate leakage.

| Split | Direct | Intermediate | Fully evasive | Total |
|---|---:|---:|---:|---:|
| Train | 6,095 | 5,136 | 428 | 11,659 |
| Validation | 1,322 | 1,098 | 90 | 2,510 |
| Test | 1,304 | 1,093 | 92 | 2,489 |

Median question and answer lengths are 57 and 133 whitespace-delimited words, respectively. Neural inputs are truncated to 128 question tokens and 320 answer tokens; word counts and tokenizer lengths are not interchangeable.

## Architecture and methodology

The lexical baseline uses unigram/bigram TF-IDF (maximum 30,000 features, minimum document frequency 2, sublinear term frequency) and balanced logistic regression. The context baseline concatenates question and answer with a `QUESTION_END` separator.

The neural models are trained from scratch in PyTorch using a training-only vocabulary of up to 20,000 entries, 128-dimensional embeddings, a shared bidirectional LSTM with 64 hidden units per direction, packed sequences and a three-class classification head. The answer-only model uses the final answer representation; context models fuse question and answer representations.

```mermaid
flowchart TD
    Q[Analyst question] --> QT[Tokenize and truncate to 128]
    A[Executive answer] --> AT[Tokenize and truncate to 320]
    QT --> QE[Shared embedding and BiLSTM]
    AT --> AE[Shared embedding and BiLSTM]
    QE --> QV[Question vector: 128]
    AE --> AS[Answer token states: 128 each]
    QV --> ATT[Masked scaled dot-product attention]
    AS --> ATT
    ATT --> AV[Weighted answer vector: 128]
    QV --> F[Concatenate q, a, absolute difference, product]
    AV --> F
    F --> H[Dropout and linear head: 512 to 3]
    H --> S[Three class scores via softmax]
```

*Diagram: E06–E08 attention architecture. E04–E05 use the final answer vector instead of attention; E03 uses only the answer vector and a 128-to-3 head. The two encoder branches share parameters.*

Attention uses a learned linear projection of the question vector, scaled dot products with answer token states and a padding mask. It is a modeling mechanism, not proof of faithful explanation.

Training uses AdamW, cross-entropy, gradient clipping at 1.0, seed 42 and early stopping with patience 2. The default batch size is 32 and CPU thread count is 4. Best checkpoints are selected by validation Macro-F1. Inverse-frequency weights are `N / (3 × class_count)`; E08 uses their square roots to moderate the minority-class penalty.

## Experimental results

Macro-F1 gives each class equal weight, making it more informative than accuracy alone for this imbalanced dataset. All eight configurations were compared on validation data.

| ID | Configuration | Accuracy | Macro-F1 | Evasive precision | Evasive recall | Evasive F1 |
|---|---|---:|---:|---:|---:|---:|
| E01 | TF-IDF + logistic regression, answer only | 62.99% | 54.65% | 35.42% | 37.78% | 36.56% |
| E02 | TF-IDF + logistic regression, question + answer | 64.54% | 55.51% | 37.35% | 34.44% | 35.84% |
| E03 | Answer-only BiLSTM | 57.85% | 49.04% | 37.10% | 25.56% | 30.26% |
| E04 | Question-aware BiLSTM | 57.17% | 45.12% | 28.85% | 16.67% | 21.13% |
| E05 | Weighted question-aware BiLSTM | 57.25% | 49.94% | 37.78% | 37.78% | 37.78% |
| E06 | Question-conditioned attention BiLSTM | 58.57% | 52.52% | 32.33% | 47.78% | 38.57% |
| E07 | Regularized attention BiLSTM | 61.20% | 53.69% | 34.58% | 41.11% | 37.56% |
| E08 | Attention with moderated class weights | 61.63% | 54.83% | 47.69% | 34.44% | 40.00% |

E03–E06 use dropout 0.3 and learning rate 0.001; E07–E08 use dropout 0.5 and learning rate 0.0005. E03–E04 are unweighted; E05–E07 use inverse-frequency weights; E08 uses square-root weights.

```mermaid
xychart-beta
    title "Neural validation Macro-F1 (%)"
    x-axis [E03, E04, E05, E06, E07, E08]
    y-axis "Macro-F1 (%)" 0 --> 65
    bar [49.04, 45.12, 49.94, 52.52, 53.69, 54.83]
```

E02 leads validation Macro-F1. E08 improves on E04 by 9.71 percentage points, while E06 has the highest validation fully evasive recall (47.78%). These are combined configuration comparisons, not isolated causal estimates for each hyperparameter.

### Held-out test results

Five selected configurations were evaluated on 2,489 test pairs using three-class argmax predictions.

| Model | Macro-F1 | Fully evasive F1 | Fully evasive precision | Fully evasive recall |
|---|---:|---:|---:|---:|
| E01 | 55.76% | 42.16% | 38.39% | 46.74% |
| E02 | 55.00% | 35.42% | 34.00% | 36.96% |
| E04 | 48.55% | 28.17% | 40.00% | 21.74% |
| E06 | 52.28% | 40.87% | 34.06% | 51.09% |
| E08 | 55.31% | 42.24% | 49.28% | 36.96% |

E01 leads test Macro-F1 (55.76%). E08 has the highest evasive F1 among these five models (42.24%), only 0.08 percentage points above E01. This difference does not establish a meaningful advantage. E08 identifies 34 of 92 fully evasive reference cases under argmax classification, missing 58.

### Context sensitivity

For 300 validation pairs labeled direct, replace the original question with a randomly selected different validation question while retaining the answer. Compare the original and replacement evasive scores.

| Model | Mean signed evasive score change (pp) |
|---|---:|
| E01 | +0.000 |
| E02 | -0.250 |
| E04 | +0.050 |
| E06 | -0.267 |
| E08 | +0.277 |

Average signed changes are below 0.3 percentage points in magnitude. Opposing individual changes may cancel, and random replacements are not guaranteed to be semantically incompatible. This is a diagnostic, not proof that context is ignored or that the modified answers are evasive.

### Analyst screening and decision costs

A separate binary screening policy flags responses when the fully evasive score exceeds or equals a threshold. Thresholds minimize the illustrative cost `FP + 5 × FN` on validation data and are reused unchanged on the test split. These are hypothetical cost units, not monetary losses or calibrated probabilities.

| Model | Threshold | Validation reviews | Validation cost | Test reviews | Test misses | Test cost |
|---|---:|---:|---:|---:|---:|---:|
| E01 | 0.3184 | 141 | 309 | 152 | 44 | 324 |
| E02 | 0.4502 | 60 | 318 | 61 | 66 | 365 |
| E04 | 0.2681 | 86 | 368 | 93 | 62 | 373 |
| E06 | 0.3844 | 136 | 328 | 138 | 46 | 322 |
| E08 | 0.3395 | 76 | 322 | 77 | 57 | 327 |

On validation, E08 reduces review volume from 141 to 76 relative to E01 (46.1%), but misses 56 rather than 43 evasive cases. On test, E06 has the lowest illustrative cost (322), narrowly ahead of E01 (324). No single model dominates all objectives. The dashboard supports analyst-controlled thresholds rather than automatic escalation.

## Interactive research dashboard

| Workspace | Function |
|---|---|
| Research overview | Dataset distribution and held-out model comparison |
| Response analyzer | Enter a question and answer; inspect class scores and screening decision |
| Batch screening | Upload CSV with `question` and `answer`; inspect and export results |
| Model laboratory | Validation metrics, training histories and confusion matrices |
| Context sensitivity | Compare original and replacement questions and aggregate robustness results |
| Decision analysis | Examine screening costs and validation precision–recall curves |

The following screenshots are development-stage captures of the actual application; subsequent chart formatting changes are included in the code.

![Research overview](screenshots/research-overview.png)

![Response analyzer](screenshots/response-analyzer.png)

![Decision analysis](screenshots/decision-analysis.png)

## Quick start

Requirements: Git, [uv](https://docs.astral.sh/uv/), Python 3.11–3.13, internet access for dependency and dataset downloads. The original environment was Windows with Python 3.13.15 and CPU PyTorch. GPU hardware is not required.

```bash
git clone https://github.com/carinazhao409/corporate-silence.git
cd corporate-silence
uv sync --locked
uv run python src/prepare_data.py
uv run streamlit run app.py
```

Open `http://localhost:8501`. Data preparation downloads the source parquet automatically. If downloading fails, obtain the [parquet file](https://huggingface.co/datasets/FutureMa/EvasionBench/resolve/main/evasionbench_17k_eva4b_labels_dedup.parquet) manually, save it as `data/evasion.parquet`, and rerun preparation.

Six neural checkpoints (E03–E08, about 66.5 MB total) are tracked in Git. No neural retraining is needed for inference. E01/E02 are fitted from `data/train.csv` when loaded. The application uses saved experiment summaries in `experiments/`.

For batch screening, save a CSV such as the following (synthetic example, not a dataset observation):

```csv
question,answer
"Why did margins decline?","Raw material costs increased by 8%."
"What was revenue growth?","Revenue increased by 12% year over year."
```

### Re-run evaluation and training (optional)

From the repository root, after preparing data:

```bash
uv run python src/baseline.py
uv run python src/evaluate.py
uv run python src/evaluate.py --test
```

The evaluation commands overwrite saved evaluation summaries; the second command selects thresholds on validation and the third reuses them on test. Preserve original results before rerunning. Do not use test outcomes to retune models.

To train an individual neural configuration:

```bash
uv run python src/train_neural.py --experiment E08 --epochs 8 --batch-size 32 --threads 4
```

E03–E06 used up to six epochs; E07–E08 histories contain eight epochs. To rebuild the eight-model comparison, run E03–E08 and the baseline script, then `uv run python src/compare_models.py`. Training overwrites the selected checkpoint and writes logs under `outputs/`; archived histories remain under `experiments/`. CPU runtime and numerical results may vary across environments.

### Automated tests

```bash
uv run pytest tests/test_models.py -v
```

Recorded local result: **13 passed in 12.03 seconds**. Tests cover tokenization, unknown tokens, truncation, three architecture configurations, attention backpropagation and inference for all six neural checkpoints. Checkpoint tests skip missing files; the recorded run had no skips. This is not a full browser integration test. Fresh-checkout verification was not performed.

## Repository structure

```text
corporate-silence/
├── app.py
├── src/                  # Preparation, baseline, training, inference, evaluation
├── experiments/          # Archived metrics, histories and evaluation artifacts
├── checkpoints/          # Six trained neural checkpoints
├── tests/test_models.py
├── .streamlit/config.toml
├── pyproject.toml
├── uv.lock
├── README.md
└── DEVELOPMENT.md
```

`data/` and `outputs/` are generated locally and ignored by Git. The optional `src/human_audit.py` creates a blinded 45-pair audit and a separate reference key; the audit was not completed and no human agreement result is claimed.

## Limitations and future work

- AI-generated labels may reflect annotation-model biases rather than human judgments; the minority class has only 92 test examples.
- Exact-answer grouping does not guarantee independence across companies, calls or time periods.
- Truncation may remove substantive details, and training uses one random seed without uncertainty intervals.
- Context replacement uses signed averages and does not independently verify semantic mismatch. Future work should examine absolute changes and human-validated contrast pairs.
- The models are not calibrated, and the hypothetical screening cost is not a validated financial loss function.
- Future research could add independent annotations, company/time-grouped splits, repeated seeds and pretrained financial-language encoders. These were not part of the completed experiments.

## References

- [EvasionBench dataset card and files](https://huggingface.co/datasets/FutureMa/EvasionBench) — actual dataset used.
- [EvasionBench paper](https://arxiv.org/abs/2601.09142) — reference retained from the original project README.
- Hochreiter & Schmidhuber (1997), [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735).
- [PyTorch LSTM documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html).
- [SubjECTive-QA](https://github.com/gtfintechlab/SubjECTive-QA) — related dataset considered, not used in the experiments.

See [DEVELOPMENT.md](DEVELOPMENT.md) for the development record, verification scope and AI-assisted workflow.
