import pytest

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tokenizer():
    from complaints.modeling import BASE_MODEL
    try:
        return transformers.AutoTokenizer.from_pretrained(BASE_MODEL)
    except OSError:
        pytest.skip("Tokenizer not available offline")


def test_loss_is_computed_on_the_answer_only(tokenizer):
    from complaints.modeling import encode_example, encode_prompt

    ids, labels = encode_example(tokenizer, "My mortgage payment was misapplied.", "Mortgage")
    prompt = encode_prompt(tokenizer, "My mortgage payment was misapplied.")
    assert len(ids) == len(labels)
    assert all(l == -100 for l in labels[: len(prompt)])
    answer = tokenizer.decode([t for t in labels if t != -100])
    assert '{"product": "Mortgage"}' in answer
