"""Summarize the 50-task, three-model results into paired Python-vs-SDK comparisons.

Reads each model's offline reevaluation (per_task.csv) and emits the unified
paired-comparison tables used in the paper. No model calls.

Usage:  python scripts/summarize.py
Requires each model's reevaluation output at runs/<model>50-reeval-v1/per_task.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # opensource/

# (model label, model id, reevaluation directory relative to opensource/)
MODELS = [
    ("qwen", "qwen3.8-flash-next-iq3_s", "runs/qwen50-reeval-v1"),
    ("deepseek", "deepseek-ai/DeepSeek-V4.1-Flash", "runs/deepseek50-reeval-v1"),
    ("kimi", "moonshotai/Kimi-K2.7-Code", "runs/kimi50-reeval-v1"),
]

TASK_IDS = [f"{i:02d}" for i in range(1, 51)]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_reeval(reeval: str) -> dict:
    path = ROOT / reeval / "per_task.csv"
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        out[(r["task_id"], r["arm"])] = int(r["reevaluated_correct"])
    return out


def main() -> None:
    data = {}
    for label, model_id, reeval in MODELS:
        d = load_reeval(reeval)
        for tid in TASK_IDS:
            for arm in ("python", "sdk"):
                if (tid, arm) not in d:
                    raise ValueError(f"missing {label}/{tid}/{arm} in {reeval}/per_task.csv")
        data[label] = d

    pairs = []
    for label, model_id, _ in MODELS:
        for tid in TASK_IDS:
            py = data[label][(tid, "python")]
            sd = data[label][(tid, "sdk")]
            pairs.append({
                "model": label, "task_id": tid,
                "python_correct": py, "sdk_correct": sd,
                "paired_difference": sd - py,
            })

    strata = []
    for label, model_id, _ in MODELS:
        subset = [p for p in pairs if p["model"] == label]
        strata.append({
            "model": label,
            "tasks": 50,
            "python_correct": sum(p["python_correct"] for p in subset),
            "sdk_correct": sum(p["sdk_correct"] for p in subset),
            "sdk_minus_python": sum(p["paired_difference"] for p in subset),
            "sdk_only": sum(p["paired_difference"] == 1 for p in subset),
            "python_only": sum(p["paired_difference"] == -1 for p in subset),
            "both_correct": sum(p["python_correct"] and p["sdk_correct"] for p in subset),
            "both_wrong": sum(not p["python_correct"] and not p["sdk_correct"] for p in subset),
        })

    per_task = []
    for tid in TASK_IDS:
        item = {"task_id": tid}
        for label, _, _ in MODELS:
            item[f"{label}_python"] = data[label][(tid, "python")]
            item[f"{label}_sdk"] = data[label][(tid, "sdk")]
        per_task.append(item)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    write_csv(out / "pairs.csv", pairs)
    write_csv(out / "strata.csv", strata)
    write_csv(out / "per_task.csv", per_task)
    summary = {
        "schema": "geosdk.summary/1",
        "tasks": 50,
        "models": 3,
        "arms": 2,
        "primary_episodes": 300,
        "paired_model_task_units": 150,
        "interpretation": ("Descriptive 50-task first-generation comparison; three models, "
                           "Python vs restricted-SDK arms, no repair, one generation per unit."),
        "strata": strata,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(strata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
