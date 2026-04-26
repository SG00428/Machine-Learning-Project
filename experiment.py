"""
experiment.py — Ablation study: 4 conditions compared on the same test set.

Conditions
----------
  baseline    : Standard ERM, no adversarial or strategic awareness.
  adversarial : PGD adversarial training (Madry et al., 2018).
  strategic   : Strategic training with static learned incentive (no EXP3).
  full        : Strategic + Bayesian IRL + EXP3 dynamic game (ours).

Usage
-----
    python experiment.py              # fast (CPU < 1 hr)
    python experiment.py --full       # original full-scale (hours on CPU)
"""

from __future__ import annotations
import argparse, json, os, time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import TrainConfig
from models import Classifier, IncentiveEnsemble, BayesianIncentive
from adversary import pgd_attack, best_response
from incentive_learning import IncentiveLearner, BayesianIncentiveLearner
from adaptive_attacker import (
    AdaptiveAttacker,
    evaluate_clean, evaluate_pgd, evaluate_strategic, evaluate_adaptive,
)
from utils import set_seed, AverageMeter


# ─────────────────────────────────────────────────────────────────────────────
# Shared data loader
# ─────────────────────────────────────────────────────────────────────────────

def _get_loaders(cfg: TrainConfig):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    tr = datasets.CIFAR10(cfg.data_root, train=True,  download=True, transform=train_tf)
    te = datasets.CIFAR10(cfg.data_root, train=False, download=True, transform=test_tf)

    # Subset for speed
    if cfg.train_subset_fraction < 1.0:
        n = int(len(tr) * cfg.train_subset_fraction)
        tr = Subset(tr, torch.randperm(len(tr))[:n].tolist())

    n_test = min(2000, len(te))
    te = Subset(te, torch.randperm(len(te))[:n_test].tolist())

    return (DataLoader(tr, batch_size=cfg.batch_size, shuffle=True,
                       num_workers=cfg.num_workers, pin_memory=False),
            DataLoader(te, batch_size=cfg.batch_size, shuffle=False,
                       num_workers=cfg.num_workers, pin_memory=False))


# ─────────────────────────────────────────────────────────────────────────────
# Single condition
# ─────────────────────────────────────────────────────────────────────────────

def _train_condition(condition, cfg, train_loader, test_loader, device):
    set_seed(cfg.seed)
    input_dim = 3 * 32 * 32

    clf     = Classifier(num_classes=cfg.num_classes).to(device)
    opt_clf = optim.AdamW(
        filter(lambda p: p.requires_grad, clf.parameters()),
        lr=cfg.classifier_lr, weight_decay=cfg.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        opt_clf, T_max=cfg.epochs * len(train_loader)
    )

    # Only create ensemble / bayesian / attacker when needed
    ensemble = irl_learner = bayes_learner = attacker = None

    if condition in ("strategic", "full"):
        ensemble = IncentiveEnsemble(input_dim, cfg.num_incentive_models,
                                     cfg.incentive_hidden).to(device)
        opt_ens  = optim.Adam(ensemble.parameters(), lr=cfg.incentive_lr)
        irl_learner = IncentiveLearner(ensemble, opt_ens,
                                       n_neg_samples=cfg.n_neg_samples)

    if condition == "full":
        bayes    = BayesianIncentive(input_dim, cfg.incentive_hidden,
                                     cfg.bayesian_prior_std).to(device)
        opt_b    = optim.Adam(bayes.parameters(), lr=cfg.incentive_lr)
        bayes_learner = BayesianIncentiveLearner(bayes, opt_b, cfg.bayesian_kl_weight,
                                                 n_neg_samples=cfg.n_neg_samples)
        attacker = AdaptiveAttacker(clf, ensemble, lr=cfg.no_regret_lr,
                                    epsilon=cfg.epsilon, pgd_steps=cfg.pgd_steps)

    for epoch in range(cfg.epochs):
        clf.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            if condition == "baseline":
                delta = torch.zeros_like(x)
            elif condition == "adversarial":
                delta = pgd_attack(clf, x, y, epsilon=cfg.epsilon, steps=cfg.pgd_steps)
            else:
                delta = best_response(clf, ensemble, x, y,
                                      epsilon=cfg.epsilon, steps=cfg.pgd_steps)

            loss = F.cross_entropy(clf((x + delta).clamp(0, 1)), y)
            opt_clf.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(clf.parameters(), 5.0)
            opt_clf.step(); scheduler.step()

            if irl_learner is not None:
                irl_learner.update(x.detach(), delta.detach())
            if bayes_learner is not None:
                bayes_learner.update(x.detach(), delta.detach(),
                                     dataset_size=len(train_loader.dataset))

        print(f"  [{condition}] epoch {epoch+1}/{cfg.epochs} done")

    # ── Final evaluation ──────────────────────────────────────────────────────
    clf.eval()
    if attacker is not None:
        attacker.reset_weights()

    return {
        "condition":   condition,
        "clean":       evaluate_clean(clf, test_loader, device),
        "pgd":         evaluate_pgd(clf, test_loader, device,
                                    epsilon=cfg.epsilon, steps=cfg.pgd_steps),
        "strategic":   evaluate_strategic(clf, ensemble, test_loader, device,
                                          epsilon=cfg.epsilon,
                                          steps=cfg.pgd_steps),   # None-safe
        "adaptive":    evaluate_adaptive(clf, attacker, test_loader, device),  # None-safe
    }


# ─────────────────────────────────────────────────────────────────────────────
# Comparison plot
# ─────────────────────────────────────────────────────────────────────────────

def _plot_comparison(results, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    conds   = [r["condition"] for r in results]
    metrics = ["clean", "pgd", "strategic", "adaptive"]
    labels  = ["Clean", "PGD Attack", "Strategic Attack", "Adaptive (EXP3)"]
    colors  = ["#2196F3", "#F44336", "#FF9800", "#9C27B0"]
    x, w    = np.arange(len(conds)), 0.18

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (m, lbl, col) in enumerate(zip(metrics, labels, colors)):
        vals = [r.get(m, 0) * 100 for r in results]
        bars = ax.bar(x + i * w, vals, w, label=lbl, color=col, alpha=0.85)
        for j, v in enumerate(vals):
            ax.text(x[j] + i * w, v + 0.5, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + w * 1.5)
    ax.set_xticklabels([c.capitalize() for c in conds], fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.set_title("Ablation Study: Accuracy Under Different Attack Regimes",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11); ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    path = os.path.join(save_dir, "ablation_comparison.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"[INFO] Plot → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_experiments(full_scale=False):
    cfg = TrainConfig()   # uses scaled-down defaults

    if full_scale:
        cfg.epochs                = 20
        cfg.batch_size            = 64
        cfg.num_incentive_models  = 5
        cfg.incentive_hidden      = 256
        cfg.pgd_steps             = 10
        cfg.train_subset_fraction = 1.0
        cfg.n_neg_samples         = 4
        cfg.num_workers           = 4
        print("[INFO] --full flag: using original full-scale configuration")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.results_dir, exist_ok=True)
    os.makedirs(cfg.plots_dir,   exist_ok=True)

    train_loader, test_loader = _get_loaders(cfg)
    all_results = []

    for cond in ("baseline", "adversarial", "strategic", "full"):
        print(f"\n{'='*60}\n  {cond.upper()}\n{'='*60}")
        t0 = time.time()
        r  = _train_condition(cond, cfg, train_loader, test_loader, device)
        r["time_s"] = round(time.time() - t0, 1)
        all_results.append(r)
        print(f"  ✓ Clean={r['clean']*100:.2f}%  PGD={r['pgd']*100:.2f}%  "
              f"Adaptive={r['adaptive']*100:.2f}%")

    out = os.path.join(cfg.results_dir, "ablation_results.json")
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Saved → {out}")
    _plot_comparison(all_results, cfg.plots_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true",
                   help="Full-scale run (original settings, takes hours on CPU)")
    run_experiments(full_scale=p.parse_args().full)
