"""Compares a TF-IDF baseline, the zero-shot LLM and the fine-tuned LLM on the test split.
Usage: python -m complaints.evaluate --adapter adapter
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from .data import LABELS, load_split
from .modeling import load_adapter, load_base, predict

INVALID = "(invalid answer)"


def scores(y_true: list[str], y_pred: list[str | None]) -> dict[str, float]:
    filled = [p if p is not None else INVALID for p in y_pred]
    return {
        "accuracy": float(accuracy_score(y_true, filled)),
        "macro_f1": float(f1_score(y_true, filled, labels=LABELS, average="macro", zero_division=0)),
        "valid_json_rate": float(np.mean([p is not None for p in y_pred])),
    }


def tfidf_baseline(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=5.0),
    )
    model.fit(train["text"], train["label"])
    return model.predict(test["text"]).tolist()


def plot_confusion(y_true: list[str], y_pred: list[str | None], path: Path, title: str) -> None:
    filled = [p if p is not None else INVALID for p in y_pred]
    labels = LABELS + ([INVALID] if INVALID in filled else [])
    cm = confusion_matrix(y_true, filled, labels=labels)[: len(LABELS)]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xlabel="Predicted product", ylabel="True product", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--adapter", default="adapter")
    parser.add_argument("--out", default="results")
    parser.add_argument("--skip-zero-shot", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    train = load_split(Path(args.data_dir) / "train.jsonl")
    test = load_split(Path(args.data_dir) / "test.jsonl")
    y_true = test["label"].tolist()
    predictions = pd.DataFrame({"complaint_id": test["complaint_id"], "label": y_true})

    predictions["tfidf_logreg"] = tfidf_baseline(train, test)

    if not args.skip_zero_shot:
        tokenizer, base = load_base()
        zero_shot = predict(base, tokenizer, test["text"].tolist())
        predictions["zero_shot_raw"] = [raw for raw, _ in zero_shot]
        predictions["zero_shot"] = [p for _, p in zero_shot]

    tokenizer, tuned = load_adapter(args.adapter)
    fine_tuned = predict(tuned, tokenizer, test["text"].tolist())
    predictions["fine_tuned_raw"] = [raw for raw, _ in fine_tuned]
    predictions["fine_tuned"] = [p for _, p in fine_tuned]
    predictions.to_csv(out / "test_predictions.csv", index=False)

    models = [m for m in ("tfidf_logreg", "zero_shot", "fine_tuned") if m in predictions]
    report = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "labels": LABELS,
        "models": {m: scores(y_true, predictions[m].where(predictions[m].notna(), None).tolist()) for m in models},
        "per_class_f1_fine_tuned": dict(zip(LABELS, f1_score(
            y_true, predictions["fine_tuned"].fillna(INVALID), labels=LABELS, average=None, zero_division=0
        ).round(3).tolist())),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["models"], indent=2))

    plot_confusion(y_true, predictions["fine_tuned"].where(predictions["fine_tuned"].notna(), None).tolist(),
                   out / "figures" / "confusion_fine_tuned.png", "Fine-tuned Qwen2.5-0.5B (LoRA) — test set")
    if "zero_shot" in predictions:
        plot_confusion(y_true, predictions["zero_shot"].where(predictions["zero_shot"].notna(), None).tolist(),
                       out / "figures" / "confusion_zero_shot.png", "Zero-shot Qwen2.5-0.5B — test set")


if __name__ == "__main__":
    main()
