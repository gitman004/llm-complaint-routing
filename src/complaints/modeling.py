"""Tokenisation, LoRA fine-tuning and generation with a small instruction-tuned LLM."""
from __future__ import annotations

import math
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import build_messages, parse_product

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def load_base(model_name: str = BASE_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    return tokenizer, model


def encode_prompt(tokenizer, text: str) -> list[int]:
    prompt = tokenizer.apply_chat_template(build_messages(text), tokenize=False, add_generation_prompt=True)
    return tokenizer(prompt)["input_ids"]


def encode_example(tokenizer, text: str, label: str) -> tuple[list[int], list[int]]:
    """Input ids and labels where only the assistant answer contributes to the loss."""
    prompt_ids = encode_prompt(tokenizer, text)
    full = tokenizer.apply_chat_template(build_messages(text, label), tokenize=False)
    full_ids = tokenizer(full)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("The prompt is not a prefix of the full conversation")
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return full_ids, labels


def fine_tune(
    model,
    tokenizer,
    texts: list[str],
    labels: list[str],
    epochs: int = 1,
    lr: float = 2e-4,
    grad_accumulation: int = 8,
    rank: int = 8,
    seed: int = 0,
    log_every: int = 40,
):
    """LoRA fine-tuning on attention projections; returns the PEFT model and the loss history."""
    torch.manual_seed(seed)
    random.seed(seed)
    config = LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    examples = [encode_example(tokenizer, t, y) for t, y in zip(texts, labels)]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    total_steps = math.ceil(epochs * len(examples) / grad_accumulation)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / total_steps))

    history, running, start = [], 0.0, time.time()
    model.train()
    for epoch in range(epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        for i, idx in enumerate(order, start=1):
            ids, lab = examples[idx]
            loss = model(input_ids=torch.tensor([ids]), labels=torch.tensor([lab])).loss
            (loss / grad_accumulation).backward()
            running += loss.item()
            if i % grad_accumulation == 0 or i == len(order):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if i % log_every == 0:
                history.append({"epoch": epoch, "step": i, "loss": running / log_every})
                print(f"epoch {epoch} example {i}/{len(order)} loss {running / log_every:.4f} ({time.time() - start:.0f}s)", flush=True)
                running = 0.0
    return model, history


@torch.no_grad()
def predict(model, tokenizer, texts: list[str], max_new_tokens: int = 20) -> list[tuple[str, str | None]]:
    """Greedy decoding; returns the raw answer and the parsed product (None if invalid)."""
    model.eval()
    outputs = []
    for text in texts:
        ids = encode_prompt(tokenizer, text)
        generated = model.generate(
            torch.tensor([ids]), max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        raw = tokenizer.decode(generated[0][len(ids) :], skip_special_tokens=True)
        outputs.append((raw, parse_product(raw)))
    return outputs


def load_adapter(adapter_dir: str, model_name: str = BASE_MODEL):
    tokenizer, base = load_base(model_name)
    return tokenizer, PeftModel.from_pretrained(base, adapter_dir)
