"""Fine-tunes the LoRA adapter on the training split and saves it.
Usage: python -m complaints.train --out adapter
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data import load_split
from .modeling import fine_tune, load_base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="adapter")
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    train = load_split(Path(args.data_dir) / "train.jsonl")
    tokenizer, model = load_base()
    model, history = fine_tune(model, tokenizer, train["text"].tolist(), train["label"].tolist(), epochs=args.epochs)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    Path("results").mkdir(exist_ok=True)
    Path("results/training_loss.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
