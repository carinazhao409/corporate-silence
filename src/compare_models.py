import json
from pathlib import Path

import pandas as pd

rows = []

# Traditional baseline models
with open("outputs/baseline_validation.json") as f:
    baseline = json.load(f)

for experiment, key in [
    ("E01", "answer_only"),
    ("E02", "question_answer")
]:
    report = baseline[key]["report"]

    rows.append({
        "experiment": experiment,
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "direct_f1": report["direct"]["f1-score"],
        "intermediate_f1": report["intermediate"]["f1-score"],
        "evasive_precision": report["fully_evasive"]["precision"],
        "evasive_recall": report["fully_evasive"]["recall"],
        "evasive_f1": report["fully_evasive"]["f1-score"]
    })

# Deep learning models
for experiment in ["E03", "E04", "E05", "E06", "E07", "E08"]:
    path = Path("outputs") / experiment / "validation.json"

    with open(path) as f:
        result = json.load(f)

    report = result["report"]

    rows.append({
        "experiment": experiment,
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "direct_f1": report["direct"]["f1-score"],
        "intermediate_f1": report["intermediate"]["f1-score"],
        "evasive_precision": report["fully_evasive"]["precision"],
        "evasive_recall": report["fully_evasive"]["recall"],
        "evasive_f1": report["fully_evasive"]["f1-score"]
    })

comparison = pd.DataFrame(rows)

Path("experiments").mkdir(exist_ok=True)

comparison.to_csv(
    "experiments/model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(comparison.round(4).to_string(index=False))

print("\nRANKING BY MACRO-F1")
print(
    comparison[["experiment", "macro_f1"]]
    .sort_values("macro_f1", ascending=False)
    .to_string(index=False)
)

print("\nRANKING BY EVASIVE RECALL")
print(
    comparison[["experiment", "evasive_recall"]]
    .sort_values("evasive_recall", ascending=False)
    .to_string(index=False)
)