# Routing consumer finance complaints with a fine-tuned small LLM

A customer writes a complaint in free text; the bank has to send it to the right product team.
This project fine-tunes **Qwen2.5-0.5B-Instruct** with **LoRA** so that it reads a complaint and answers
with a structured JSON object, `{"product": "<one of 9 products>"}`, then compares it with the same model
used zero-shot and with a classical TF-IDF + logistic regression baseline.

The fine-tuned adapter is published on the Hugging Face Hub: `Kayen04/qwen2.5-0.5b-complaint-router`.

## Data

Public complaints from the US Consumer Financial Protection Bureau (CFPB), loaded from the Hugging Face dataset
[`Mouwiya/cfpb-consumer-complaints`](https://huggingface.co/datasets/Mouwiya/cfpb-consumer-complaints).
Only complaints with a written narrative are kept (about 597,000 in the shards used).

- The 18 historical CFPB product names are merged into **9 product teams** (`src/complaints/data.py`).
- Redaction markers (`XXXX`) are collapsed and narratives are truncated to 700 characters.
- Balanced, disjoint samples (seed 42): **630 training** complaints (70 per product), 90 for validation,
  **270 for the test** (30 per product).

## Method

| Step | Details |
|---|---|
| Prompt | System prompt listing the 9 allowed products and the expected JSON format (`prompts.py`) |
| Fine-tuning | LoRA rank 8 on the attention projections (q, k, v, o), 1 epoch, AdamW, learning rate 2e-4 with linear decay, gradient accumulation 8 |
| Loss | Computed **on the answer tokens only**: the prompt tokens are masked (`encode_example`) |
| Decoding | Greedy, 20 new tokens; the answer is parsed and rejected if it is not valid JSON or not an allowed product |
| Baseline | TF-IDF on word unigrams and bigrams + logistic regression, trained on the same 630 complaints |

Training ran on a CPU (about 30 minutes); 1.1 million parameters are trained, 0.2 % of the model.

## Results (test set, 270 complaints, 9 balanced classes)

| Model | Accuracy | Macro-F1 | Valid JSON answers |
|---|---|---|---|
| Qwen2.5-0.5B zero-shot | 27.0 % | 27.2 % | 100 % |
| **Qwen2.5-0.5B + LoRA (this project)** | **58.5 %** | **57.9 %** | **100 %** |
| TF-IDF + logistic regression | 64.1 % | 63.9 % | — |

Chance level is 11.1 %.

- Fine-tuning **more than doubles** the accuracy of the zero-shot model. Zero-shot, the model sends 43 % of the
  complaints to "Checking or savings account"; after fine-tuning the predictions are spread over the 9 classes.
- With only 70 examples per class, the fine-tuned 0.5B model **does not beat the TF-IDF baseline**. On short,
  keyword-rich texts a linear model remains a strong reference, and it is cheaper. The LLM's advantage is elsewhere:
  it already produces a structured answer, and the same approach extends to extracting several fields at once.
- Best classes: Mortgage (F1 0.88) and Vehicle loan or lease (0.76). Hardest: Payday or personal loan (0.19),
  which is confused with Student loan and Vehicle loan, and Debt collection, confused with Credit reporting — two
  topics that genuinely overlap in the narratives.

![Confusion matrix](results/figures/confusion_fine_tuned.png)

Next steps: more training examples and epochs on a GPU, a larger base model (1.5B), and adding the CFPB
"issue" field to the JSON answer.

## Usage

```bash
pip install -r requirements.txt
python scripts/prepare_data.py              # downloads the complaints that have a narrative
PYTHONPATH=src python -m complaints.data     # builds the balanced splits
PYTHONPATH=src python -m complaints.train    # LoRA fine-tuning, saves ./adapter
PYTHONPATH=src python -m complaints.evaluate # metrics, predictions and figures in ./results
pytest -q
```

Inference with the published adapter:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from complaints.modeling import predict

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base, "Kayen04/qwen2.5-0.5b-complaint-router")
print(predict(model, tokenizer, ["My car loan servicer charged me a late fee although I paid on time."]))
```

## Repository layout

```
src/complaints/
  data.py       product mapping, cleaning, balanced splits
  prompts.py    system prompt, chat messages, answer parsing
  modeling.py   loss masking, LoRA fine-tuning, generation
  train.py      training entry point
  evaluate.py   baseline, zero-shot and fine-tuned evaluation
scripts/        data download, loss plot, publication to the Hub
tests/          splits, prompt format, answer parsing, loss masking
results/        metrics.json, test predictions, figures
```
