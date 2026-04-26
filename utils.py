"""
utils.py — Shared utilities: seeding, checkpointing, metrics, plotting.
"""

from __future__ import annotations
import os
import random
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ──────────────────────────────────────────────────────────────────────────────
# Running average meter
# ──────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count


# ──────────────────────────────────────────────────────────────────────────────
# Checkpointing
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(state: dict, filepath: str) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)


def load_checkpoint(filepath: str, map_location="cpu") -> dict:
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    return torch.load(filepath, map_location=map_location)


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

COLORS = {
    "clean":     "#2196F3",
    "pgd":       "#F44336",
    "strategic": "#FF9800",
    "adaptive":  "#9C27B0",
}

LABELS = {
    "clean":     "Clean",
    "pgd":       "PGD (Adversarial)",
    "strategic": "Strategic (Learned u)",
    "adaptive":  "Adaptive (EXP3 Game)",
}


def plot_training_curves(history: dict[str, list[float]], save_dir: str) -> None:
    """
    Produces two publication-quality figures:
      1. Accuracy curves over epochs (all four conditions).
      2. Degradation gap:  clean_acc − attack_acc  (shows which attack
         hurts most and how quickly it compounds under adaptive play).
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = list(range(1, len(next(iter(history.values()))) + 1))

    # ── Figure 1: Accuracy curves ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, vals in history.items():
        if not vals:
            continue
        ax.plot(epochs, [v * 100 for v in vals],
                label=LABELS.get(key, key),
                color=COLORS.get(key, "grey"),
                linewidth=2, marker="o", markersize=4)

    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.set_title("Strategic Robustness: Accuracy Under Different Attack Regimes",
                 fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f"))
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    path1 = os.path.join(save_dir, "accuracy_curves.png")
    fig.savefig(path1, dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved → {path1}")

    # ── Figure 2: Degradation gap ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    clean = history.get("clean", [])
    for key in ("pgd", "strategic", "adaptive"):
        vals = history.get(key, [])
        if not vals or not clean:
            continue
        gap = [(c - v) * 100 for c, v in zip(clean, vals)]
        ax.plot(epochs, gap,
                label=f"Gap: Clean − {LABELS.get(key, key)}",
                color=COLORS.get(key, "grey"),
                linewidth=2, linestyle="--", marker="s", markersize=4)

    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Accuracy Drop (%)", fontsize=13)
    ax.set_title("Degradation Gap Under Adaptive vs. Static Attacks",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    path2 = os.path.join(save_dir, "degradation_gap.png")
    fig.savefig(path2, dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved → {path2}")


def plot_incentive_uncertainty(
    std_history: list[float], save_dir: str
) -> None:
    """Epistemic uncertainty of ensemble over training (Contribution 3)."""
    os.makedirs(save_dir, exist_ok=True)
    epochs = list(range(1, len(std_history) + 1))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, std_history, color="#4CAF50", linewidth=2)
    ax.fill_between(epochs, 0, std_history, alpha=0.15, color="#4CAF50")
    ax.set_xlabel("Epoch", fontsize=13)
    ax.set_ylabel("Ensemble Std (Epistemic Uncertainty)", fontsize=12)
    ax.set_title("Incentive Uncertainty Reduction Over Training",
                 fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    path = os.path.join(save_dir, "incentive_uncertainty.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved → {path}")
