"""Evaluate the RGB severity classifier on the held-out crop split."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from utils import ROOT, SEV_LEVEL, SEV_NAMES, device_arg

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _rankdata_avg_ties(values: np.ndarray) -> np.ndarray:
    """Compute average-tie ranks (1-based) without requiring scipy."""
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    """Compute Spearman rank correlation rho in [-1, 1] cleanly in pure NumPy."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if len(xa) != len(ya):
        raise ValueError("Input vectors must have identical length.")
    if len(xa) < 2:
        raise ValueError("Need at least 2 samples to compute Spearman correlation.")
    rx = _rankdata_avg_ties(xa)
    ry = _rankdata_avg_ties(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(rx * ry) / denom)


def compute_metrics(y_true: list[str], y_pred: list[str]):
    if len(y_true) != len(y_pred):
        raise ValueError("Ground-truth and prediction counts do not match.")
    if not y_true:
        raise ValueError("No severity predictions were provided.")

    class_index = {name: index for index, name in enumerate(SEV_NAMES)}
    matrix = np.zeros((len(SEV_NAMES), len(SEV_NAMES)), dtype=np.int64)
    for actual, predicted in zip(y_true, y_pred):
        actual, predicted = actual.lower(), predicted.lower()
        if actual not in class_index or predicted not in class_index:
            raise ValueError(f"Unknown severity class: {actual!r} or {predicted!r}.")
        matrix[class_index[actual], class_index[predicted]] += 1

    per_class = {}
    f1_scores = []
    for index, name in enumerate(SEV_NAMES):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        f1_scores.append(f1)

    total = int(matrix.sum())
    within_one = total - int(matrix[0, 2] + matrix[2, 0])
    severe_miss = int(matrix[2, 0])  # high predicted as low (safety critical miss)
    return {
        "samples": len(y_true),
        "accuracy": round(float(np.trace(matrix) / total), 4),
        "macro_f1": round(float(np.mean(f1_scores)), 4),
        "within_one_accuracy": round(float(within_one / total), 4),
        "high_as_low_rate": round(float(severe_miss / max(int(matrix[2].sum()), 1)), 4),
        "classes": per_class,
    }, matrix


def _load_depth_lookup(data_dir: Path, split: str) -> dict[str, float]:
    meta_path = data_dir / "metadata.csv"
    if not meta_path.is_file():
        return {}
    lookup = {}
    with meta_path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("split") == split and row.get("depth_p95_mm"):
                lookup[row["filename"]] = float(row["depth_p95_mm"])
    return lookup


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default=str(ROOT / "weights" / "severity_best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data" / "severity"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="severity_eval")
    args = ap.parse_args()

    data_dir = Path(args.data)
    split_dir = data_dir / args.split
    if not Path(args.weights).is_file():
        raise SystemExit(f"Classifier weights not found: {args.weights}")
    if not split_dir.is_dir():
        raise SystemExit(f"Severity split not found: {split_dir}. Run src/make_severity_dataset.py first.")
    if args.batch < 1 or args.imgsz < 1:
        raise SystemExit("--batch and --imgsz must be positive integers.")

    images = sorted(
        p for p in split_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit(f"No images found in severity split: {split_dir}")

    from ultralytics import YOLO

    model = YOLO(args.weights)
    predictions = model.predict(
        source=[str(path) for path in images],
        stream=True,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device_arg(args.device),
        verbose=False,
    )
    depth_lookup = _load_depth_lookup(data_dir, args.split)
    y_true, y_pred = [], []
    expected_scores, measured_depths = [], []
    for result in predictions:
        path = Path(result.path)
        actual = path.parent.name.lower()
        if result.probs is None:
            raise RuntimeError(f"Classifier returned no class probabilities for {result.path}")
        predicted = str(result.names[int(result.probs.top1)]).lower()
        y_true.append(actual)
        y_pred.append(predicted)
        if path.name in depth_lookup:
            probs = result.probs.data.detach().cpu().numpy()
            exp_score = sum(
                float(probs[idx]) * SEV_LEVEL[str(name).lower()]
                for idx, name in result.names.items()
                if str(name).lower() in SEV_LEVEL
            )
            expected_scores.append(exp_score)
            measured_depths.append(depth_lookup[path.name])

    metrics, matrix = compute_metrics(y_true, y_pred)
    metrics["split"] = args.split
    metrics["weights"] = str(Path(args.weights))
    if len(measured_depths) >= 2:
        metrics["spearman_vs_depth"] = round(spearman_rank_corr(expected_scores, measured_depths), 4)
        metrics["spearman_samples"] = len(measured_depths)

    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out / "confusion_matrix.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *SEV_NAMES])
        for name, row in zip(SEV_NAMES, matrix):
            writer.writerow([name, *row.tolist()])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=range(len(SEV_NAMES)), yticks=range(len(SEV_NAMES)),
        xticklabels=SEV_NAMES, yticklabels=SEV_NAMES,
        xlabel="Predicted severity", ylabel="Actual severity",
    )
    subtitle = f", Spearman={metrics['spearman_vs_depth']:.2f}" if "spearman_vs_depth" in metrics else ""
    ax.set_title(f"Severity confusion ({args.split}, acc={metrics['accuracy']:.1%}{subtitle})")
    thresh = matrix.max() / 2.0
    for row in range(len(SEV_NAMES)):
        for col in range(len(SEV_NAMES)):
            color = "white" if matrix[row, col] > thresh else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, label="Crop count")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved metrics and confusion matrix to {out}")


if __name__ == "__main__":
    main()
