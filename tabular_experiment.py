"""
tabular_experiment.py — Real-world strategic ML: Credit Scoring (Contribution 4).

A bank deploys a loan classifier. Applicants strategically manipulate features
to get approved. We compare: ERM baseline vs adversarial training vs our
strategic training with learned incentive.

Dataset: UCI German Credit (auto-downloaded via sklearn).
"""

from __future__ import annotations
import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TabularClassifier, IncentiveEnsemble
from incentive_learning import IncentiveLearner
from utils import set_seed
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def load_german_credit(seed: int = 42):
    print("[INFO] Fetching German Credit dataset...")
    data = fetch_openml("credit-g", version=1, as_frame=False)
    # X = data.data.astype(np.float32)
    X = pd.DataFrame(data.data)
    X = pd.get_dummies(X).values.astype(np.float32)
    y = (data.target == "good").astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               random_state=seed, stratify=y)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr).astype(np.float32)
    X_te = sc.transform(X_te).astype(np.float32)
    to_t = lambda a, b: (torch.from_numpy(a), torch.from_numpy(b))
    return to_t(X_tr, y_tr), to_t(X_te, y_te), X_tr.shape[1]


# ─────────────────────────────────────────────────────────────────────────────
# Tabular best-response (ℓ2 feature manipulation budget)
# ─────────────────────────────────────────────────────────────────────────────

def tabular_best_response(
    clf, incentive_model, x, y,
    epsilon=0.5, steps=20, step_size=0.05,
):
    """
    Applicant manipulates features within ℓ2 budget ε.
    Returns detached delta tensor.
    """
    delta = torch.zeros_like(x, requires_grad=True)
    for _ in range(steps):
        adv = x + delta
        clf_loss = F.cross_entropy(clf(adv), y)
        u_out = incentive_model(x, delta)
        util  = u_out[0].mean() if isinstance(u_out, tuple) else u_out.mean()
        (clf_loss + util).backward()
        with torch.no_grad():
            delta.data += step_size * delta.grad
            norm = delta.data.norm(dim=1, keepdim=True).clamp(min=1e-8)
            delta.data = delta.data * (epsilon / norm).clamp(max=1.0)
        delta.grad.zero_()
    return delta.detach()


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_tabular(condition, X_tr, y_tr, X_te, y_te, input_dim,
                  epochs=30, batch_size=64, epsilon=0.5, seed=42,
                  device=torch.device("cpu")):
    set_seed(seed)

    clf = TabularClassifier(input_dim).to(device)
    opt = optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)

    # Incentive ensemble has input_dim = input_dim (tabular, 1-D features)
    ensemble = IncentiveEnsemble(input_dim=input_dim, num_models=3, hidden=64).to(device)
    opt_ens  = optim.Adam(ensemble.parameters(), lr=1e-3)
    irl      = IncentiveLearner(ensemble, opt_ens)

    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        clf.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            if condition == "baseline":
                delta = torch.zeros_like(x)
            elif condition == "adversarial":
                # Simple ℓ2 PGD for tabular data
                d = torch.zeros_like(x, requires_grad=True)
                for _ in range(10):
                    F.cross_entropy(clf(x + d), y).backward()
                    with torch.no_grad():
                        d.data += 0.05 * d.grad
                        norm = d.data.norm(dim=1, keepdim=True).clamp(min=1e-8)
                        d.data = d.data * (epsilon / norm).clamp(max=1.0)
                    d.grad.zero_()
                delta = d.detach()
            else:  # strategic
                delta = tabular_best_response(clf, ensemble, x, y, epsilon=epsilon)
                irl.update(x.detach(), delta.detach())

            loss = F.cross_entropy(clf(x + delta), y)
            opt.zero_grad(); loss.backward(); opt.step()

        if (epoch + 1) % 10 == 0:
            print(f"  [{condition}] epoch {epoch+1}/{epochs}")

    # ── Evaluation ─────────────────────────────────────────────────────────
    clf.eval()
    with torch.no_grad():
        logits = clf(X_te.to(device))
        probs  = torch.softmax(logits, 1)[:, 1].cpu().numpy()
        preds  = logits.argmax(1).cpu().numpy()
        y_np   = y_te.numpy()

    # Strategic manipulation at test time
    delta_te = tabular_best_response(clf, ensemble, X_te.to(device),
                                     y_te.to(device), epsilon=epsilon)
    with torch.no_grad():
        preds_s = clf(X_te.to(device) + delta_te).argmax(1).cpu().numpy()

    return {
        "condition":     condition,
        "clean_acc":     float(accuracy_score(y_np, preds)),
        "clean_auc":     float(roc_auc_score(y_np, probs)),
        "strategic_acc": float(accuracy_score(y_np, preds_s)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plot
# ─────────────────────────────────────────────────────────────────────────────

def _plot(results, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    conds = [r["condition"].capitalize() for r in results]
    clean = [r["clean_acc"] * 100 for r in results]
    strat = [r["strategic_acc"] * 100 for r in results]
    x, w  = np.arange(len(conds)), 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, clean, w, label="Clean Acc.",     color="#2196F3", alpha=0.85)
    ax.bar(x + w/2, strat, w, label="Strategic Acc.", color="#F44336", alpha=0.85)
    for i in range(len(conds)):
        ax.text(x[i]-w/2, clean[i]+0.5, f"{clean[i]:.1f}", ha="center", fontsize=9)
        ax.text(x[i]+w/2, strat[i]+0.5, f"{strat[i]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(conds, fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.set_title("Credit Scoring: Strategic Manipulation Robustness",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11); ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(0, 105); plt.tight_layout()
    path = os.path.join(save_dir, "tabular_credit_results.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"[INFO] Tabular plot → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (X_tr, y_tr), (X_te, y_te), dim = load_german_credit()
    results_dir, plots_dir = "./results", "./plots"
    os.makedirs(results_dir, exist_ok=True)

    all_r = []
    for cond in ("baseline", "adversarial", "strategic"):
        print(f"\n{'='*50}\n  {cond.upper()}\n{'='*50}")
        r = train_tabular(cond, X_tr, y_tr, X_te, y_te, dim, device=device)
        all_r.append(r)
        print(f"  Clean={r['clean_acc']*100:.2f}%  "
              f"Strategic={r['strategic_acc']*100:.2f}%  AUC={r['clean_auc']:.4f}")

    with open(os.path.join(results_dir, "tabular_results.json"), "w") as f:
        json.dump(all_r, f, indent=2)

    _plot(all_r, plots_dir)
