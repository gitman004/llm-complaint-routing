"""Builds balanced train / validation / test splits from CFPB complaint narratives.

The raw product taxonomy changed over time (for example, two names exist for
credit reporting); variants are merged into nine stable product categories.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

PRODUCT_MAP = {
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit reporting",
    "Debt collection": "Debt collection",
    "Checking or savings account": "Checking or savings account",
    "Credit card": "Credit or prepaid card",
    "Credit card or prepaid card": "Credit or prepaid card",
    "Prepaid card": "Credit or prepaid card",
    "Mortgage": "Mortgage",
    "Money transfer, virtual currency, or money service": "Money transfer or virtual currency",
    "Vehicle loan or lease": "Vehicle loan or lease",
    "Student loan": "Student loan",
    "Payday loan, title loan, personal loan, or advance loan": "Payday or personal loan",
    "Payday loan, title loan, or personal loan": "Payday or personal loan",
}
LABELS = sorted(set(PRODUCT_MAP.values()))
MAX_CHARS = 700


def clean_narrative(text: str, max_chars: int = MAX_CHARS) -> str:
    """Collapses CFPB redaction marks (XXXX) and whitespace, then truncates on a word boundary."""
    text = re.sub(r"X{2,}(/X{2,})*", "[redacted]", text)
    text = re.sub(r"(\[redacted\][\s,]*){2,}", "[redacted] ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " ..."


def build_splits(raw: pd.DataFrame, per_class: dict[str, int], seed: int = 42) -> dict[str, pd.DataFrame]:
    """Samples the same number of complaints per product for each split, without overlap."""
    df = raw.dropna(subset=["consumer_complaint_narrative", "product"]).copy()
    df["label"] = df["product"].map(PRODUCT_MAP)
    df = df.dropna(subset=["label"]).drop_duplicates(subset="consumer_complaint_narrative")
    df["text"] = df["consumer_complaint_narrative"].map(clean_narrative)
    df = df[df["text"].str.len() >= 80]

    splits: dict[str, list[pd.DataFrame]] = {name: [] for name in per_class}
    total = sum(per_class.values())
    for label in LABELS:
        group = df[df["label"] == label].sample(frac=1, random_state=seed).head(total)
        start = 0
        for name, n in per_class.items():
            splits[name].append(group.iloc[start : start + n])
            start += n
    splits = {
        name: pd.concat(parts).sample(frac=1, random_state=seed)[["complaint_id", "text", "label"]].reset_index(drop=True)
        for name, parts in splits.items()
    }
    return splits


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_json(out / f"{name}.jsonl", orient="records", lines=True)


def load_split(path: str | Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


if __name__ == "__main__":
    raw = pd.read_parquet("raw/narratives.parquet")
    splits = build_splits(raw, {"train": 70, "validation": 10, "test": 30})
    save_splits(splits, "data")
    print({k: len(v) for k, v in splits.items()})
    print(json.dumps(splits["test"]["label"].value_counts().to_dict(), indent=1))
