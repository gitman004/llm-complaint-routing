"""Prompt format shared by zero-shot inference, fine-tuning and evaluation."""
from __future__ import annotations

import json
import re

from .data import LABELS

SYSTEM_PROMPT = (
    "You route consumer finance complaints to the team in charge of the product concerned.\n"
    "Allowed products:\n" + "\n".join(f"- {label}" for label in LABELS) + "\n"
    'Answer only with JSON of the form {"product": "<one allowed product>"}.'
)


def build_messages(text: str, label: str | None = None) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Complaint:\n{text}"},
    ]
    if label is not None:
        messages.append({"role": "assistant", "content": json.dumps({"product": label})})
    return messages


def parse_product(raw: str) -> str | None:
    """Returns the product if the answer is valid JSON naming an allowed product, else None."""
    match = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0)).get("product")
    except (json.JSONDecodeError, AttributeError):
        return None
    return value if value in LABELS else None
