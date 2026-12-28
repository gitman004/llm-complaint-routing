---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
license: apache-2.0
language: en
pipeline_tag: text-generation
tags: [lora, text-classification, finance, structured-output]
datasets: [Mouwiya/cfpb-consumer-complaints]
---

# Qwen2.5-0.5B complaint router (LoRA)

LoRA adapter for **Qwen2.5-0.5B-Instruct** that reads a consumer finance complaint and answers with
`{"product": "<product>"}`, one of 9 product teams: Checking or savings account, Credit or prepaid card,
Credit reporting, Debt collection, Money transfer or virtual currency, Mortgage, Payday or personal loan,
Student loan, Vehicle loan or lease.

Code, data preparation and full evaluation: https://github.com/gitman004/llm-complaint-routing

## Training

- Data: 630 public CFPB complaints with narratives (70 per product), truncated to 700 characters.
- LoRA rank 8, alpha 16, dropout 0.05 on q/k/v/o projections; 1 epoch; learning rate 2e-4; loss on answer tokens only.

## Evaluation (270 held-out complaints, balanced)

| Model | Accuracy | Macro-F1 | Valid JSON |
|---|---|---|---|
| Base model, zero-shot | 27.0 % | 27.2 % | 100 % |
| This adapter | 58.5 % | 57.9 % | 100 % |
| TF-IDF + logistic regression | 64.1 % | 63.9 % | — |

![Confusion matrix](figures/confusion_fine_tuned.png)

## Limitations

Small training set and small base model: the adapter does not beat a TF-IDF baseline trained on the same data.
US complaints in English only. Payday or personal loan complaints are often confused with other loan types.
Not intended for automated decisions about customers.

## Usage

The system prompt must be the one in `src/complaints/prompts.py` of the GitHub repository.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base, "Kayen04/qwen2.5-0.5b-complaint-router")
```
