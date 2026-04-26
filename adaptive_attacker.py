"""
adaptive_attacker.py — Dynamic Game & Adaptive Adversary (Contributions 1 & 6).

Theory
------
The adversary maintains a distribution w_t over K candidate utility functions
{u_1, …, u_K}.  At each round:
  1. Draw k ~ w_t; compute δ_t = best_response(model_t, u_k).
  2. Observe reward r_k = u_k(x, δ_t) + I[model misclassifies x+δ_t].
  3. EXP3 update: w_{k,t+1} ∝ w_{k,t} · exp(η · r̂_{k,t}).

This is the strategic analogue of adaptive PGD in adversarial ML.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# AdaptiveAttacker — EXP3 no-regret mixture over incentive set U
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveAttacker:
    """Repeated-game adversary with EXP3 mixture update."""

    def __init__(
        self,
        model: torch.nn.Module,
        incentive_model,
        lr: float = 0.05,
        epsilon: float = 8 / 255,
        pgd_steps: int = 10,
        step_size: float = 2 / 255,
    ):
        self.model           = model
        self.incentive_model = incentive_model
        self.lr              = lr
        self.epsilon         = epsilon
        self.pgd_steps       = pgd_steps
        self.step_size       = step_size
        K = len(incentive_model.members)
        self._log_weights = torch.zeros(K)   # log-space for stability

    def _update_weights(self, rewards: torch.Tensor) -> None:
        probs = F.softmax(self._log_weights, dim=0)
        estimated = rewards / (probs + 1e-8)
        self._log_weights = self._log_weights + self.lr * estimated
        self._log_weights -= self._log_weights.max()   # numerical stability

    def attack(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        update_weights: bool = True,
    ) -> torch.Tensor:
        device = x.device
        self._log_weights = self._log_weights.to(device)
        probs = F.softmax(self._log_weights, dim=0)
        K     = len(probs)

        # Sample one utility hypothesis
        k_idx  = torch.multinomial(probs, num_samples=1).item()
        member = self.incentive_model.members[k_idx]

        # PGD under selected utility (gradients ARE needed here)
        delta = torch.empty_like(x).uniform_(-self.epsilon, self.epsilon)
        delta.requires_grad_(True)

        for _ in range(self.pgd_steps):
            adv_x = (x + delta).clamp(0.0, 1.0)
            loss  = F.cross_entropy(self.model(adv_x), y) + member(x, delta).mean()
            loss.backward()
            with torch.no_grad():
                delta.data += self.step_size * delta.grad.sign()
                delta.data  = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.grad.zero_()

        delta = delta.detach()

        # EXP3 feedback — no gradients needed for reward computation
        if update_weights:
            with torch.no_grad():
                preds     = self.model((x + delta).clamp(0, 1)).argmax(1)
                fool_rate = (preds != y).float().mean()
                rewards   = torch.zeros(K, device=device)
                for k, m in enumerate(self.incentive_model.members):
                    rewards[k] = m(x, delta).mean() + fool_rate
            self._update_weights(rewards.cpu())

        return delta

    def reset_weights(self) -> None:
        self._log_weights = torch.zeros_like(self._log_weights)


# ─────────────────────────────────────────────────────────────────────────────
# DynamicGameTracker
# ─────────────────────────────────────────────────────────────────────────────

class DynamicGameTracker:
    def __init__(self):
        self.history: dict[str, list[float]] = {
            "clean": [], "pgd": [], "strategic": [], "adaptive": []
        }

    def log(self, key: str, value: float) -> None:
        self.history[key].append(value)

    def summary(self) -> dict[str, list[float]]:
        return dict(self.history)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_clean(model: torch.nn.Module, loader, device: torch.device) -> float:
    """Clean accuracy — no attack."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y    = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total   += y.size(0)
    model.train()
    return correct / max(total, 1)


def evaluate_pgd(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    epsilon: float = 8 / 255,
    steps: int = 5,           # default reduced from 20 → matches cfg.pgd_steps
) -> float:
    """
    PGD robustness.  NOT decorated with @no_grad — pgd_attack needs gradients.
    Gradients are disabled only for the final prediction step.
    """
    from adversary import pgd_attack
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y  = x.to(device), y.to(device)
        delta = pgd_attack(model, x, y, epsilon=epsilon, steps=steps)
        with torch.no_grad():
            correct += (model((x + delta).clamp(0, 1)).argmax(1) == y).sum().item()
        total += y.size(0)
    model.train()
    return correct / max(total, 1)


def evaluate_strategic(
    model: torch.nn.Module,
    incentive_model,
    loader,
    device: torch.device,
    epsilon: float = 8 / 255,
    steps: int = 5,           # default reduced from 10 → matches cfg.pgd_steps
) -> float:
    """
    Strategic robustness under learned incentive best-response.
    Returns 0.0 safely if incentive_model is None (ablation baseline).
    """
    if incentive_model is None:
        return 0.0
    from adversary import best_response
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y  = x.to(device), y.to(device)
        delta = best_response(model, incentive_model, x, y,
                              epsilon=epsilon, steps=steps)
        with torch.no_grad():
            correct += (model((x + delta).clamp(0, 1)).argmax(1) == y).sum().item()
        total += y.size(0)
    model.train()
    return correct / max(total, 1)


def evaluate_adaptive(
    model: torch.nn.Module,
    attacker,
    loader,
    device: torch.device,
) -> float:
    """
    Adaptive (EXP3) robustness.  Returns 0.0 safely if attacker is None.
    Weights update each batch — intentionally models the dynamic game.
    """
    if attacker is None:
        return 0.0
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y  = x.to(device), y.to(device)
        delta = attacker.attack(x, y, update_weights=True)
        with torch.no_grad():
            correct += (model((x + delta).clamp(0, 1)).argmax(1) == y).sum().item()
        total += y.size(0)
    model.train()
    return correct / max(total, 1)
