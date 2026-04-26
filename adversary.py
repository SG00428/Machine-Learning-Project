"""
adversary.py — Adversary best-response solvers.

Functions
---------
best_response          : Strategic best response using learned incentive u(x,δ).
pgd_attack             : Standard PGD (ℓ∞) as baseline.
strategic_pgd          : PGD guided by incentive model (no IRL update).
fgsm_attack            : Fast single-step baseline.

All functions keep perturbations in [-epsilon, epsilon] (ℓ∞ ball).
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def _project_linf(delta: torch.Tensor, epsilon: float) -> torch.Tensor:
    return delta.clamp(-epsilon, epsilon)


def _project_pixel(x_adv: torch.Tensor) -> torch.Tensor:
    """Clip to valid image range [0, 1]."""
    return x_adv.clamp(0.0, 1.0)


# ──────────────────────────────────────────────────────────────────────────────
# Best response under incentive-guided objective
# Solves: δ* = argmax_δ  L(θ; x+δ, y) + λ·u(x, δ)   s.t. ‖δ‖∞ ≤ ε
# ──────────────────────────────────────────────────────────────────────────────

def best_response(
    model: torch.nn.Module,
    incentive_model,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 8 / 255,
    steps: int = 10,
    step_size: float = 2 / 255,
    utility_weight: float = 1.0,
) -> torch.Tensor:
    """
    Compute the adversary's best response given the classifier and incentive model.

    The incentive_model may be:
        - IncentiveEnsemble  → returns (mean, std, members); we use mean.
        - BayesianIncentive  → returns a tensor directly.
        - IncentiveModel     → returns a tensor directly.

    Parameters
    ----------
    utility_weight : λ in the objective L + λ·u.  Set to 0 to recover PGD.
    """
    model.eval()
    delta = torch.zeros_like(x, requires_grad=False)

    # Random initialisation within the ℓ∞ ball (PGD-style)
    delta = torch.empty_like(x).uniform_(-epsilon, epsilon)
    delta.requires_grad_(True)

    for _ in range(steps):
        adv_x = _project_pixel(x + delta)

        # --- Classification loss ---
        logits = model(adv_x)
        clf_loss = F.cross_entropy(logits, y)

        # --- Incentive utility ---
        u_out = incentive_model(x, delta)
        utility = u_out[0].mean() if isinstance(u_out, tuple) else u_out.mean()

        # --- Combined objective (adversary maximises) ---
        objective = clf_loss + utility_weight * utility
        objective.backward()

        with torch.no_grad():
            delta.data = delta.data + step_size * delta.grad.sign()
            delta.data = _project_linf(delta.data, epsilon)

        delta.grad.zero_()

    return delta.detach()


# ──────────────────────────────────────────────────────────────────────────────
# Standard PGD (pure adversarial baseline — no incentive)
# ──────────────────────────────────────────────────────────────────────────────

def pgd_attack(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 8 / 255,
    steps: int = 20,
    step_size: float = 2 / 255,
    random_start: bool = True,
) -> torch.Tensor:
    """
    ℓ∞-PGD (Madry et al., 2018) — used as the adversarial robustness baseline.
    """
    model.eval()

    if random_start:
        delta = torch.empty_like(x).uniform_(-epsilon, epsilon)
    else:
        delta = torch.zeros_like(x)

    delta.requires_grad_(True)

    for _ in range(steps):
        adv_x = _project_pixel(x + delta)
        loss = F.cross_entropy(model(adv_x), y)
        loss.backward()

        with torch.no_grad():
            delta.data = delta.data + step_size * delta.grad.sign()
            delta.data = _project_linf(delta.data, epsilon)

        delta.grad.zero_()

    return delta.detach()


# ──────────────────────────────────────────────────────────────────────────────
# FGSM (single step, fastest baseline)
# ──────────────────────────────────────────────────────────────────────────────

def fgsm_attack(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 8 / 255,
) -> torch.Tensor:
    """Fast Gradient Sign Method (Goodfellow et al., 2015)."""
    delta = torch.zeros_like(x, requires_grad=True)
    loss  = F.cross_entropy(model(x + delta), y)
    loss.backward()
    return (epsilon * delta.grad.sign()).detach()


# ──────────────────────────────────────────────────────────────────────────────
# Strategic PGD — PGD variant that explicitly incorporates incentive signal
# ──────────────────────────────────────────────────────────────────────────────

def strategic_pgd(
    model: torch.nn.Module,
    incentive_model,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 8 / 255,
    steps: int = 20,
    step_size: float = 2 / 255,
    utility_weight: float = 0.5,
) -> torch.Tensor:
    """
    Strategic PGD: combines classification loss with adversary utility.
    Equivalent to best_response but named to match ablation labelling.
    """
    return best_response(
        model, incentive_model, x, y,
        epsilon=epsilon, steps=steps, step_size=step_size,
        utility_weight=utility_weight,
    )
