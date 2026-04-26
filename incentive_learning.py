"""
incentive_learning.py — Inverse Strategic Learning (Contributions 2 & 5).

This module implements the principled recovery of adversary incentives from
observed attack trajectories, framing it as Inverse Reinforcement Learning.

Key classes / functions
-----------------------
IncentiveLearner         : EM-style IRL update for incentive ensemble.
BayesianIncentiveLearner : Bayesian update with KL regularisation.
update_incentive_model   : Thin wrapper kept for backward compatibility.

Theory (brief)
--------------
Given observed perturbations {δ_t}, we assume the adversary acts under utility
u*(x, δ) that is unknown.  We recover u* by solving:

    max_{u ∈ U}  E_t[ u(x_t, δ_t) ]  −  log Z_u

where Z_u = ∫ exp(u(x, δ)) dδ is the partition function approximated via
importance sampling with PGD samples as negative examples (MaxEnt IRL).

Reference: Ziebart et al. "Maximum Entropy Inverse Reinforcement Learning" (2008).
Adaptation to strategic classifiers follows our novel framing.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────────
# Core IRL update: maximum-entropy formulation
# ──────────────────────────────────────────────────────────────────────────────

class IncentiveLearner:
    """
    Updates an IncentiveEnsemble from a buffer of observed (x, δ) pairs.

    The update maximises:
        E[(x,δ)~D_obs][u(x,δ)]  −  E[(x,δ)~D_neg][exp(u(x,δ))]

    D_obs : observed adversarial perturbations (attacker actually used these).
    D_neg : randomly sampled negative perturbations (not chosen by attacker).

    This gives a contrastive / noise-contrastive estimation flavour.
    """

    def __init__(self, ensemble, optimizer: torch.optim.Optimizer,
                 n_neg_samples: int = 4):
        self.ensemble      = ensemble
        self.optimizer     = optimizer
        self.n_neg_samples = n_neg_samples

    def update(
        self,
        x: torch.Tensor,
        observed_delta: torch.Tensor,
        n_neg_samples: int = None,   # override; falls back to self.n_neg_samples
    ) -> float:
        """
        One EM step: treat u as the E-step latent and update via M-step gradient.

        Parameters
        ----------
        x               : Clean input batch  [B, C, H, W].
        observed_delta  : Perturbation the adversary actually used [B, C, H, W].
        n_neg_samples   : How many random negatives to draw per sample.
        """
        if n_neg_samples is None:
            n_neg_samples = self.n_neg_samples

        device = x.device
        total_loss = torch.tensor(0.0, device=device)

        # --- Positive log-likelihood: u(x, δ_observed) should be high ---
        for member in self.ensemble.members:
            u_pos = member(x, observed_delta)           # [B, 1]
            # --- Negative samples: random ε-ball perturbations ---
            neg_deltas = [
                torch.empty_like(x).uniform_(-0.1, 0.1)
                for _ in range(n_neg_samples)
            ]
            u_negs = torch.stack(
                [member(x, nd.to(device)) for nd in neg_deltas], dim=0
            )                                           # [N, B, 1]

            # MaxEnt IRL objective (per-member)
            log_Z  = torch.logsumexp(u_negs.squeeze(-1), dim=0).mean()
            irl_loss = -u_pos.mean() + log_Z

            total_loss = total_loss + irl_loss

        total_loss = total_loss / len(self.ensemble.members)

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.ensemble.parameters(), max_norm=5.0)
        self.optimizer.step()

        return total_loss.item()


# ──────────────────────────────────────────────────────────────────────────────
# Bayesian IRL update (Contribution 3 integration)
# ──────────────────────────────────────────────────────────────────────────────

class BayesianIncentiveLearner:
    """
    Combines MaxEnt IRL loss with KL regularisation from BayesianIncentive.

    Total loss:
        L_IRL(u)  +  β · KL[q(u) || p(u)]

    This implements the full probabilistic objective from Contribution 3.
    """

    def __init__(
        self,
        bayes_incentive,
        optimizer: torch.optim.Optimizer,
        kl_weight: float = 0.01,
        n_neg_samples: int = 4,
    ):
        self.model         = bayes_incentive
        self.optimizer     = optimizer
        self.kl_weight     = kl_weight
        self.n_neg_samples = n_neg_samples

    def update(
        self,
        x: torch.Tensor,
        observed_delta: torch.Tensor,
        n_neg_samples: int = None,
        dataset_size: int = 50_000,
    ) -> dict[str, float]:
        """
        Single variational ELBO update step.

        Parameters
        ----------
        dataset_size : N in the ELBO  (scales the KL term per mini-batch).
        """
        if n_neg_samples is None:
            n_neg_samples = self.n_neg_samples

        device = x.device
        batch  = x.size(0)

        # --- Positive ---
        u_pos = self.model(x, observed_delta)

        # --- Negatives ---
        neg_deltas = [
            torch.empty_like(x).uniform_(-0.1, 0.1).to(device)
            for _ in range(n_neg_samples)
        ]
        u_negs = torch.stack(
            [self.model(x, nd) for nd in neg_deltas], dim=0
        )  # [N, B, 1]

        log_Z    = torch.logsumexp(u_negs.squeeze(-1), dim=0).mean()
        irl_loss = -u_pos.mean() + log_Z

        # --- KL term (scaled to batch size) ---
        kl = self.model.kl_divergence() * (batch / dataset_size)

        total = irl_loss + self.kl_weight * kl

        self.optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optimizer.step()

        return {
            "irl_loss": irl_loss.item(),
            "kl":       kl.item(),
            "total":    total.item(),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Backward-compatible thin wrapper (used in train.py)
# ──────────────────────────────────────────────────────────────────────────────

def update_incentive_model(
    ensemble,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    observed_delta: torch.Tensor,
    n_neg_samples: int = 4,
) -> float:
    """
    Stateless convenience wrapper — runs one MaxEnt IRL step directly.
    Safe to call repeatedly without creating a persistent object.
    """
    import torch as _torch
    device = x.device
    total_loss = _torch.tensor(0.0, device=device)
    for member in ensemble.members:
        u_pos  = member(x, observed_delta)
        negs   = [_torch.empty_like(x).uniform_(-0.1, 0.1).to(device)
                  for _ in range(n_neg_samples)]
        u_negs = _torch.stack([member(x, nd) for nd in negs], dim=0)
        log_Z  = _torch.logsumexp(u_negs.squeeze(-1), dim=0).mean()
        total_loss = total_loss + (-u_pos.mean() + log_Z)
    total_loss = total_loss / max(len(ensemble.members), 1)
    optimizer.zero_grad()
    total_loss.backward()
    _torch.nn.utils.clip_grad_norm_(ensemble.parameters(), max_norm=5.0)
    optimizer.step()
    return total_loss.item()
