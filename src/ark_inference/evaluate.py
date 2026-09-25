import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .config import load_config

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def auc(y: np.ndarray, score: np.ndarray) -> float:
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    start = 0
    for end in np.flatnonzero(np.diff(sorted_score, append=np.inf)) + 1:
        ranks[order[start:end]] = (start + end + 1) / 2
        start = end
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def f1_scores(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def read_truth(lists_dir: Path, names: list[str], n_labels: int) -> dict[str, list[int]]:
    truth = {}
    for name in names:
        for line in (lists_dir / name).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            truth[parts[0]] = [int(v) for v in parts[1:1 + n_labels]]
    return truth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Per-label AUC and F1 of Ark+ predictions on ChestX-ray14")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--lists-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--head", default="chestxray14")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    labels = cfg.heads[args.head].labels
    with args.predictions.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    truth = read_truth(args.lists_dir, ["Xray14_test_official.txt"], len(labels))
    y = np.array([truth[f"{row['image']}.png"] for row in rows], dtype=np.int64)
    score = np.array([[float(row[label]) for label in labels] for row in rows], dtype=np.float64)
    pred = (score >= cfg.threshold).astype(np.int64)

    per_label = {}
    for i, label in enumerate(labels):
        precision, recall, f1 = f1_scores(y[:, i], pred[:, i])
        per_label[label] = {"positives": int(y[:, i].sum()), "auc": auc(y[:, i], score[:, i]),
                            "precision": precision, "recall": recall, "f1": f1}
    report = {
        "predictions": str(args.predictions),
        "head": args.head,
        "images": len(rows),
        "threshold": cfg.threshold,
        "mean_auc": float(np.mean([m["auc"] for m in per_label.values()])),
        "macro_f1": float(np.mean([m["f1"] for m in per_label.values()])),
        "per_label": per_label,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{'label':<20}{'pos':>6}{'auc':>8}{'prec':>8}{'rec':>8}{'f1':>8}")
    for label, m in per_label.items():
        print(f"{label:<20}{m['positives']:>6}{m['auc']:>8.4f}{m['precision']:>8.4f}{m['recall']:>8.4f}{m['f1']:>8.4f}")
    print(f"mean AUC {report['mean_auc']:.4f}, macro F1 {report['macro_f1']:.4f} at threshold {cfg.threshold}, {len(rows)} images")


if __name__ == "__main__":
    main()
