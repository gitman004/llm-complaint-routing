import json

import pandas as pd

from complaints.data import LABELS, PRODUCT_MAP, build_splits, clean_narrative
from complaints.prompts import SYSTEM_PROMPT, build_messages, parse_product


def test_clean_narrative_collapses_redactions_and_truncates():
    text = "I paid XXXX XXXX on XX/XX/XXXX   and   nothing happened. " + "word " * 300
    cleaned = clean_narrative(text, max_chars=100)
    assert "XXXX" not in cleaned
    assert "  " not in cleaned
    assert cleaned.endswith(" ...")
    assert len(cleaned) <= 104


def test_all_raw_products_map_to_known_labels():
    assert set(PRODUCT_MAP.values()) == set(LABELS)
    assert len(LABELS) == 9


def make_raw(n_per_product: int = 12) -> pd.DataFrame:
    rows = []
    for i, product in enumerate(PRODUCT_MAP):
        for j in range(n_per_product):
            rows.append({
                "product": product,
                "consumer_complaint_narrative": f"Complaint {i}-{j} about {product}. " + "details " * 15,
                "complaint_id": f"{i}-{j}",
            })
    return pd.DataFrame(rows)


def test_splits_are_balanced_and_disjoint():
    splits = build_splits(make_raw(), {"train": 4, "validation": 2, "test": 3})
    for name, n in {"train": 4, "validation": 2, "test": 3}.items():
        assert splits[name]["label"].value_counts().eq(n).all()
        assert set(splits[name]["label"]) == set(LABELS)
    ids = [set(frame["complaint_id"]) for frame in splits.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_prompt_lists_every_label_and_training_answer_is_json():
    for label in LABELS:
        assert f"- {label}" in SYSTEM_PROMPT
    answer = build_messages("text", "Mortgage")[-1]
    assert answer["role"] == "assistant"
    assert json.loads(answer["content"]) == {"product": "Mortgage"}


def test_parse_product_accepts_only_valid_allowed_answers():
    assert parse_product('{"product": "Mortgage"}') == "Mortgage"
    assert parse_product('Sure! {"product": "Student loan"} hope it helps') == "Student loan"
    assert parse_product('{"product": "Insurance"}') is None
    assert parse_product("Mortgage") is None
    assert parse_product('{"product": ') is None
