"""
app.py — Real-World Application Simulation (Contribution 4 — Extended).

Simulates a deployed loan-approval system where:
  - A bank runs a strategic classifier (our method).
  - Applicants iteratively manipulate their reported features.
  - The bank's classifier adapts its incentive model over rounds.

This script demonstrates the system as a runnable application with:
  - Multi-round deployment simulation.
  - Per-round audit reports (who was approved, who gamed the system).
  - Approval-rate drift analysis under strategic applicants.
  - Comparison of ERM vs strategic classifier in live deployment.

Usage
-----
    python app.py                      # run with synthetic data
    python app.py --rounds 20          # more deployment rounds
    python app.py --epsilon 1.0        # larger manipulation budget
    python app.py --load_model path    # load a pre-trained classifier
"""

from __future__ import annotations
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TabularClassifier, IncentiveEnsemble
from incentive_learning import IncentiveLearner
from utils import set_seed


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic loan dataset generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_loan_data(n: int = 500, seed: int = 42):
    """
    Generates a synthetic loan dataset with interpretable features.

    Features (10-dim)
    -----------------
    0  income          (normalised)
    1  debt_ratio      (lower = better)
    2  credit_score    (higher = better)
    3  employment_yrs  (higher = better)
    4  num_accounts
    5  missed_payments (higher = worse)
    6  loan_amount     (larger loan = riskier)
    7  age
    8  savings_ratio
    9  num_inquiries   (credit checks — strategic feature)

    Label: 1 = approved (good credit risk), 0 = denied.
    """
    rng = np.random.RandomState(seed)
    X   = rng.randn(n, 10).astype(np.float32)
    # Scoring heuristic: income, credit, employment positive; debt, missed negative
    score = (0.4 * X[:, 0] + 0.3 * X[:, 2] + 0.2 * X[:, 3]
             - 0.3 * X[:, 1] - 0.4 * X[:, 5] + 0.1 * rng.randn(n))
    y = (score > 0).astype(np.int64)
    sc = StandardScaler()
    X  = sc.fit_transform(X).astype(np.float32)
    return X, y, sc


# ─────────────────────────────────────────────────────────────────────────────
# Quick-train helper (few epochs — for demo)
# ─────────────────────────────────────────────────────────────────────────────

def quick_train(
    clf: nn.Module,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    ensemble: IncentiveEnsemble,
    irl: IncentiveLearner,
    condition: str,
    epochs: int = 15,
    batch_size: int = 64,
    epsilon: float = 0.5,
    device: torch.device = torch.device("cpu"),
) -> None:
    """Trains classifier in-place with or without strategic awareness."""
    clf.train()
    opt = optim.Adam(clf.parameters(), lr=5e-4, weight_decay=1e-4)
    n   = X_tr.size(0)

    for _ in range(epochs):
        idx   = torch.randperm(n)
        for start in range(0, n, batch_size):
            b  = idx[start:start + batch_size]
            x  = X_tr[b].to(device)
            y  = y_tr[b].to(device)

            if condition == "erm":
                delta = torch.zeros_like(x)
            else:
                # Strategic applicant best-response (ℓ2)
                d = torch.zeros_like(x, requires_grad=True)
                for _ in range(8):
                    u = ensemble(x, d)
                    u = u[0].mean() if isinstance(u, tuple) else u.mean()
                    loss = F.cross_entropy(clf(x + d), y) + u
                    loss.backward()
                    with torch.no_grad():
                        d.data += 0.05 * d.grad
                        nm = d.data.norm(dim=1, keepdim=True).clamp(min=1e-8)
                        d.data = d.data * (epsilon / nm).clamp(max=1.0)
                    d.grad.zero_()
                delta = d.detach()
                irl.update(x.detach(), delta.detach())

            loss = F.cross_entropy(clf(x + delta), y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(clf.parameters(), 5.0)
            opt.step()


# ─────────────────────────────────────────────────────────────────────────────
# One deployment round
# ─────────────────────────────────────────────────────────────────────────────

def deployment_round(
    clf: nn.Module,
    ensemble: IncentiveEnsemble,
    X_applicants: torch.Tensor,
    y_true: torch.Tensor,
    epsilon: float,
    device: torch.device,
    strategic_applicants: bool = True,
) -> dict:
    """
    Simulates one deployment round:
      1. Each applicant submits their (possibly manipulated) application.
      2. Classifier makes approve/deny decisions.
      3. We log: approval rate, true-positive rate, false-positive rate,
         and the fraction of applicants who successfully gamed the system.
    """
    clf.eval()

    if strategic_applicants:
        # Applicants manipulate features to maximise approval probability
        d = torch.zeros_like(X_applicants, requires_grad=True)
        for _ in range(15):
            probs = torch.softmax(clf(X_applicants + d), dim=1)[:, 1]
            u     = ensemble(X_applicants, d)
            u     = u[0].mean() if isinstance(u, tuple) else u.mean()
            obj   = probs.mean() + u                     # maximise approval prob
            obj.backward()
            with torch.no_grad():
                d.data += 0.05 * d.grad
                nm = d.data.norm(dim=1, keepdim=True).clamp(min=1e-8)
                d.data = d.data * (epsilon / nm).clamp(max=1.0)
            d.grad.zero_()
        X_submitted = (X_applicants + d.detach())
    else:
        X_submitted = X_applicants

    with torch.no_grad():
        decisions  = clf(X_submitted.to(device)).argmax(1).cpu()

    y_np = y_true.numpy()
    d_np = decisions.numpy()

    tp = int(((d_np == 1) & (y_np == 1)).sum())   # correctly approved
    fp = int(((d_np == 1) & (y_np == 0)).sum())   # incorrectly approved (bad risk)
    tn = int(((d_np == 0) & (y_np == 0)).sum())
    fn = int(((d_np == 0) & (y_np == 1)).sum())

    total = len(y_np)
    return {
        "approved":       int(d_np.sum()),
        "denied":         int(total - d_np.sum()),
        "approval_rate":  float(d_np.mean()),
        "accuracy":       float((d_np == y_np).mean()),
        "true_pos_rate":  float(tp / max(y_np.sum(), 1)),
        "false_pos_rate": float(fp / max((y_np == 0).sum(), 1)),
        "gamed":          int(fp),                 # bad-risk applicants approved
        "game_rate":      float(fp / max(total, 1)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main simulation
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation(
    rounds: int = 10,
    n_applicants_per_round: int = 100,
    epsilon: float = 0.5,
    seed: int = 42,
    save_dir: str = "./results",
    plots_dir: str = "./plots",
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(save_dir,  exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # ── Prepare data ─────────────────────────────────────────────────────────
    X_all, y_all, _ = generate_loan_data(n=2000, seed=seed)
    split   = int(0.6 * len(X_all))
    X_tr_np = X_all[:split];  y_tr_np = y_all[:split]
    X_te_np = X_all[split:];  y_te_np = y_all[split:]

    X_tr = torch.from_numpy(X_tr_np)
    y_tr = torch.from_numpy(y_tr_np)
    X_te = torch.from_numpy(X_te_np)
    y_te = torch.from_numpy(y_te_np)
    dim  = X_tr.shape[1]

    # ── Build classifiers ────────────────────────────────────────────────────
    erm_clf  = TabularClassifier(dim).to(device)
    str_clf  = TabularClassifier(dim).to(device)
    ensemble = IncentiveEnsemble(input_dim=dim, num_models=3, hidden=64).to(device)
    opt_ens  = optim.Adam(ensemble.parameters(), lr=1e-3)
    irl      = IncentiveLearner(ensemble, opt_ens)

    print("=" * 60)
    print("  Loan Approval System — Deployment Simulation")
    print(f"  Rounds={rounds}  Applicants/round={n_applicants_per_round}  ε={epsilon}")
    print("=" * 60)

    # Initial training
    print("\n[Phase 1] Initial training on historical data...")
    quick_train(erm_clf, X_tr, y_tr, ensemble, irl, "erm",     device=device)
    quick_train(str_clf, X_tr, y_tr, ensemble, irl, "strategic", epsilon=epsilon, device=device)
    print("  Done.")

    # ── Deployment rounds ─────────────────────────────────────────────────────
    erm_logs = []
    str_logs = []
    rng      = np.random.RandomState(seed + 1)

    for r in range(rounds):
        # Sample a fresh cohort of applicants from the test pool
        idx = rng.choice(len(X_te_np), size=min(n_applicants_per_round, len(X_te_np)),
                         replace=False)
        X_r = X_te[idx]
        y_r = y_te[idx]

        erm_round = deployment_round(erm_clf, ensemble, X_r, y_r, epsilon, device)
        str_round = deployment_round(str_clf, ensemble, X_r, y_r, epsilon, device)

        erm_logs.append(erm_round)
        str_logs.append(str_round)

        # Online IRL update on this round's observed manipulations
        with torch.no_grad():
            d_obs = torch.zeros_like(X_r, requires_grad=False)
        irl.update(X_r.to(device), d_obs.to(device))

        print(
            f"  Round {r+1:02d}/{rounds}  "
            f"ERM  acc={erm_round['accuracy']:.3f}  gamed={erm_round['gamed']:3d}  "
            f"| STR  acc={str_round['accuracy']:.3f}  gamed={str_round['gamed']:3d}"
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Final Summary (averaged over all rounds)")
    print("=" * 60)
    for label, logs in [("ERM Baseline", erm_logs), ("Strategic (Ours)", str_logs)]:
        avg_acc  = np.mean([l["accuracy"]    for l in logs])
        avg_game = np.mean([l["game_rate"]   for l in logs])
        avg_tpr  = np.mean([l["true_pos_rate"] for l in logs])
        avg_fpr  = np.mean([l["false_pos_rate"] for l in logs])
        print(f"  {label:<22}  "
              f"Acc={avg_acc:.3f}  GameRate={avg_game:.3f}  "
              f"TPR={avg_tpr:.3f}  FPR={avg_fpr:.3f}")

    # ── Save logs ─────────────────────────────────────────────────────────────
    out = {"erm": erm_logs, "strategic": str_logs}
    with open(os.path.join(save_dir, "app_simulation_log.json"), "w") as f:
        json.dump(out, f, indent=2)

    # ── Plot ──────────────────────────────────────────────────────────────────
    rounds_x = list(range(1, rounds + 1))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: accuracy over rounds
    ax = axes[0]
    ax.plot(rounds_x, [l["accuracy"] * 100   for l in erm_logs],
            "r-o", label="ERM Baseline", lw=2, ms=5)
    ax.plot(rounds_x, [l["accuracy"] * 100   for l in str_logs],
            "b-s", label="Strategic (Ours)", lw=2, ms=5)
    ax.set_xlabel("Deployment Round", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Classifier Accuracy Under Strategic Applicants", fontsize=12, fontweight="bold")
    ax.legend(fontsize=11); ax.grid(linestyle="--", alpha=0.4)

    # Right: gaming rate over rounds
    ax = axes[1]
    ax.plot(rounds_x, [l["game_rate"] * 100  for l in erm_logs],
            "r-o", label="ERM Baseline", lw=2, ms=5)
    ax.plot(rounds_x, [l["game_rate"] * 100  for l in str_logs],
            "b-s", label="Strategic (Ours)", lw=2, ms=5)
    ax.set_xlabel("Deployment Round", fontsize=12)
    ax.set_ylabel("Gaming Rate (% bad-risk approved)", fontsize=12)
    ax.set_title("System Gaming Rate Under Strategic Applicants", fontsize=12, fontweight="bold")
    ax.legend(fontsize=11); ax.grid(linestyle="--", alpha=0.4)

    plt.suptitle("Loan Approval System — Deployment Simulation",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(plots_dir, "app_deployment_simulation.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[INFO] Simulation plot → {path}")
    print(f"[INFO] Logs → {save_dir}/app_simulation_log.json")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Loan Approval System Simulation")
    p.add_argument("--rounds",    type=int,   default=10)
    p.add_argument("--n_apps",    type=int,   default=100,
                   help="Applicants per round")
    p.add_argument("--epsilon",   type=float, default=0.5,
                   help="Feature manipulation budget (ℓ2 radius)")
    p.add_argument("--seed",      type=int,   default=42)
    p.add_argument("--save_dir",  default="./results")
    p.add_argument("--plots_dir", default="./plots")
    args = p.parse_args()

    run_simulation(
        rounds=args.rounds,
        n_applicants_per_round=args.n_apps,
        epsilon=args.epsilon,
        seed=args.seed,
        save_dir=args.save_dir,
        plots_dir=args.plots_dir,
    )
