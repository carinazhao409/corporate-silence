# Development record — Corporate Silence

APAN5910 | Companion to [README.md](README.md)

This record documents actual implementation stages and reported local execution. It is reconstructed from the project source, archived metrics, Git history and terminal outputs, rather than presented as a contemporaneous personal diary.

## 1. Development objectives and decisions

The project began with a financial NLP question: can executive response directness be classified from answer text, and does adding analyst question context help? EvasionBench was selected because it supplies paired unstructured text and three reference classes. SubjECTive-QA was considered but not integrated. A lexical baseline was retained throughout to test whether more complex sequence models actually add value.

## 2. Incremental Git history

| Commit | Actual commit message | Development purpose |
|---|---|---|
| `0a474ca` | Initialize Corporate Silence research project | Starter structure and research design |
| `d6f7377` | Complete dataset audit and TF-IDF baseline experiments | Establish data and lexical benchmarks |
| `6be7450` | Implement BiLSTM and question-conditioned attention classifiers | Implement sequence architectures |
| `63795af` | Complete four neural network experiments and compare validation performance | Evaluate E03–E06 |
| `e86c280` | Add regularization and alternative class weighting experiments | Implement E07–E08 |
| `e0968e9` | Evaluate regularized attention models and alternative class weights | Record tuned results |
| `d616724` | Implement model inference, contextual evaluation and Streamlit application | Connect models to application |
| `e364fef` | Complete contextual robustness and screening threshold analysis | Evaluate context and review trade-offs |
| `50be341` | Evaluate selected models on the held-out test dataset | Record held-out metrics |
| `0700014` | Redesign Corporate Silence as an interactive financial research dashboard | Improve analyst workflow |
| `1b45f55` | Finalize financial research dashboard and improve analytical visualizations | Refine chart encodings |
| `20af47e` | Add automated tests for tokenization, neural architectures and checkpoint inference | Verify model functionality |
| `90f64b8` | Include trained neural checkpoints for reproducible inference | Preserve trained weights |

The repository was pushed successfully to `origin/main` at `90f64b8`; the reported working tree was clean. The push transferred 58.04 MiB. This record covers the 13 commits preceding final documentation.

## 3. Experimental iteration

| Stage | Observation | Response and interpretation |
|---|---|---|
| Data audit | Fully evasive class represents 3.66% of cleaned data | Use stratified answer-group splitting, Macro-F1 and minority-class metrics |
| E01–E02 | Adding question text improves validation Macro-F1 from 54.65% to 55.51% | Keep both lexical baselines; do not assume context improves all metrics |
| E03–E04 | Context BiLSTM falls from 49.04% to 45.12% validation Macro-F1 | Investigate imbalance and representation rather than declaring success |
| E05 | Inverse-frequency weighting raises validation Macro-F1 to 49.94% and evasive recall to 37.78% | Retain class weighting for attention experiment |
| E06 | Attention reaches 52.52% Macro-F1 and 47.78% evasive recall | Explore regularization and minority precision trade-offs |
| E07 | Dropout 0.5 and learning rate 0.0005 raise Macro-F1 to 53.69% | Keep tuned settings and moderate weighting |
| E08 | Square-root weighting reaches 54.83% Macro-F1 and 47.69% evasive precision | Preserve as strongest neural validation configuration, not universal winner |
| Held-out evaluation | E01 leads Macro-F1; E08 narrowly leads evasive F1 | Report both results and avoid unsupported superiority claims |

The architecture uses a shared BiLSTM, training-only vocabulary, packed sequences and masked question-conditioned attention. Validation Macro-F1 selects checkpoints. Training histories and reports are retained in `experiments/E03` through `experiments/E08`. E08's best validation epoch is 7; training loss continued to decrease at epoch 8 while validation Macro-F1 declined, illustrating why training loss alone is insufficient for checkpoint selection.

## 4. Evaluation beyond classification

The evaluation script selects five models (E01, E02, E04, E06, E08), records three-class metrics, and performs a separate binary screening analysis. Validation-selected thresholds minimize `FP + 5 × FN`; test evaluation reuses the saved thresholds. The five-to-one ratio is an illustrative assumption rather than a measured business cost.

The context experiment holds answers fixed and randomly replaces questions for 300 direct-labeled validation pairs. Small signed average changes motivated a cautious interpretation of context learning. The experiment does not establish semantic mismatch or independent human labels. The optional blinded audit was generated with 15 examples per reference class; annotations were not completed, so no agreement statistic is reported.

## 5. Engineering and debugging record

| Issue or constraint | Action | Verification or remaining limitation |
|---|---|---|
| Initial assistant-side dataset download failed | Run preparation locally; retain automatic download and manual fallback | Archived audit records 16,726 raw and 16,658 clean rows |
| CPU-only Windows development and disk-space concerns | Use uv, CPU PyTorch, compact sequence models and E-drive caches | Local training histories and checkpoints produced |
| Imbalanced classes | Compare unweighted, inverse-frequency and square-root weighting | Actual validation metrics retained; no claim of statistical significance |
| Dashboard comparisons initially used stacked bars | Change comparison charts to grouped or non-stacked displays; improve batch count chart | Dashboard changes committed in `1b45f55`; screenshots from earlier development may differ |
| Incorrect active virtual environment warning | uv ignored the mismatched `E:\APAN\.venv`; subsequent tests used the project interpreter | E08 loaded successfully; pytest reported project `.venv` executable |
| Checkpoints excluded by ignore rules | Explicitly stage only E03–E08 with `git add -f` | Six tracked files verified; smoke checkpoint excluded |
| Windows LF/CRLF warnings | Continue normal Git commits | Commits succeeded; warnings did not indicate test failure |

## 6. Automated verification

Command: `uv run pytest tests/test_models.py -v`

Recorded result: `13 passed in 12.03s` on Windows, Python 3.13.15, pytest 9.2.0.

| Test group | Passed |
|---|---:|
| Tokenization, unknown tokens and truncation | 3 |
| Output shape and finite outputs for three architecture configurations | 3 |
| Attention backward pass | 1 |
| Checkpoint inference E03–E08, score bounds and normalization | 6 |
| Total | 13 |

All six checkpoint tests ran without skips. The suite does not establish prediction accuracy, test browser interactions or cover E01/E02 inference. The existing local environment was tested; a separate fresh clone was deliberately skipped. Installation instructions are provided, but clean-environment reproducibility remains unverified.

## 7. AI-assisted development and student verification

ChatGPT was used as a coding and research assistant to discuss dataset selection, draft preprocessing and model code, propose experiment configurations, interpret results, develop the Streamlit interface, troubleshoot PowerShell commands and draft tests and documentation. The student executed commands locally, supplied actual outputs, trained the models, implemented dashboard corrections, ran the tests and committed and pushed the project. This distinction matters: assistant-generated code or suggestions alone are not evidence that an experiment ran.

The review process compared source implementation with saved metrics and terminal evidence. For example, the final interpretation retains the stronger lexical baseline instead of claiming that the attention model wins every metric. The documentation also distinguishes weak reference labels from human judgments and reports the unfinished audit transparently.

### Student reflection — complete in your own words before submission

The following prompts are intentionally left for the student rather than inventing personal learning experiences:

- Which part of the BiLSTM or attention implementation did I review most closely, and how would I explain it?
- Which AI-generated suggestion did I change or reject, and why?
- What did the baseline comparison or class-weighting experiments teach me about model selection?
- How would I improve the evaluation if I had more time or independent human labels?

## 8. Reproduction and maintenance notes

Use the locked dependencies and commands in the README. Keep archived experiment summaries separate from generated `outputs/`. Re-running training may overwrite tracked checkpoint files; review `git diff` before committing. Do not tune thresholds or hyperparameters using held-out test outcomes. Keep virtual environments, caches, raw data and the blinded audit key out of the repository. Any later audit should be described as exploratory and should distinguish independent human annotations from AI assistance.

Remaining limitations: no completed human audit, no fresh-checkout test, single-seed experiments, weak reference labels, no company-level split and no calibration study. No additional model training is required for the documented submission.
