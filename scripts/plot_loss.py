"""Plots the training loss recorded by complaints.train."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

history = json.load(open("results/training_loss.json"))
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot([h["step"] for h in history], [h["loss"] for h in history], marker="o")
ax.set(xlabel="Training examples seen", ylabel="Loss (answer tokens only)", title="LoRA fine-tuning loss")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/figures/training_loss.png", dpi=150)
