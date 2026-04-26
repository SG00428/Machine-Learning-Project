"""
models.py — All neural network modules.

Modules
-------
Classifier          : Fine-tuned ResNet-18 (Contributions 4, 6).
IncentiveModel      : Single utility estimator u(x, δ).
IncentiveEnsemble   : Bayesian ensemble over u (Contribution 3).
BayesianIncentive   : Variational approximation p(u) with KL regularisation.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torchvision.models as tv_models


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Classifier  (fine-tune only — backbone frozen)
# ──────────────────────────────────────────────────────────────────────────────

class Classifier(nn.Module):
    """
    ResNet-18 pre-trained on ImageNet, fine-tuned for CIFAR-10.

    Only the final FC layer and optionally layer4 are trainable.
    This satisfies the "no training from scratch" requirement.
    """

    def __init__(self, num_classes: int = 10, finetune_last_k: int = 1):
        super().__init__()
        self.backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)

        # Freeze all parameters first.
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze the last k ResNet blocks + FC for fine-tuning.
        layers_to_unfreeze = list(self.backbone.children())[-finetune_last_k - 1:]
        for layer in layers_to_unfreeze:
            for p in layer.parameters():
                p.requires_grad = True

        # Replace the head for the target number of classes.
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Single Incentive Model  u(x, δ) → scalar utility
# ──────────────────────────────────────────────────────────────────────────────

class IncentiveModel(nn.Module):
    """
    Predicts adversary's utility given original sample x and perturbation δ.

    Architecture: MLP that operates on the concatenation of flattened (x, δ).
    Used as a component inside IncentiveEnsemble and BayesianIncentive.
    """

    def __init__(self, input_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        flat_x = x.view(x.size(0), -1)
        flat_d = delta.view(delta.size(0), -1)
        return self.net(torch.cat([flat_x, flat_d], dim=1))   # [B, 1]


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Incentive Ensemble  (deep-ensemble Bayesian approximation)
#     Contribution 3: "Uncertainty over incentives"
# ──────────────────────────────────────────────────────────────────────────────

class IncentiveEnsemble(nn.Module):
    """
    Deep ensemble that approximates the Bayesian posterior p(u).

    Forward returns:
        mean   : E_{u~p(u)}[u(x, δ)]     — used in expected-worst-case loss
        std    : epistemic uncertainty     — used for active exploration
        members: list of individual predictions (for variance computation)

    Reference: "Simple and Scalable Predictive Uncertainty Estimation using
    Deep Ensembles" (Lakshminarayanan et al., 2017).
    """

    def __init__(self, input_dim: int, num_models: int = 5, hidden: int = 256):
        super().__init__()
        self.members = nn.ModuleList(
            [IncentiveModel(input_dim, hidden) for _ in range(num_models)]
        )

    def forward(
        self, x: torch.Tensor, delta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        preds = [m(x, delta) for m in self.members]          # list of [B,1]
        stacked = torch.stack(preds, dim=0)                   # [M, B, 1]
        mean = stacked.mean(dim=0)                            # [B, 1]
        std  = stacked.std(dim=0)                             # [B, 1]
        return mean, std, preds


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Bayesian Incentive  (mean-field variational)
#     Contribution 3 (alternative formulation with explicit KL)
# ──────────────────────────────────────────────────────────────────────────────

class _LinearBayes(nn.Module):
    """
    Bayesian linear layer with mean-field Gaussian variational distribution.
    Uses the local-reparameterisation trick for low-variance gradients.
    """

    def __init__(self, in_features: int, out_features: int, prior_std: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Variational parameters (mean and log-variance of weights/biases)
        self.weight_mu  = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.full((out_features, in_features), -3.0))
        self.bias_mu    = nn.Parameter(torch.zeros(out_features))
        self.bias_rho   = nn.Parameter(torch.full((out_features,), -3.0))

        self.prior_std  = prior_std
        self._init()

    def _init(self):
        nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5))

    @property
    def weight_sigma(self):
        return torch.log1p(torch.exp(self.weight_rho))

    @property
    def bias_sigma(self):
        return torch.log1p(torch.exp(self.bias_rho))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Local reparameterisation: sample activations directly.
        act_mu  = x @ self.weight_mu.T + self.bias_mu
        act_var = (x ** 2) @ (self.weight_sigma ** 2).T + self.bias_sigma ** 2
        eps     = torch.randn_like(act_mu)
        return act_mu + eps * act_var.sqrt()

    def kl_divergence(self) -> torch.Tensor:
        """KL[ q(w|θ) || p(w) ] for Gaussian prior with std=prior_std."""
        prior_var = self.prior_std ** 2
        kl_w = 0.5 * (
            (self.weight_sigma ** 2 + self.weight_mu ** 2) / prior_var
            - 1
            - torch.log(self.weight_sigma ** 2 / prior_var)
        ).sum()
        kl_b = 0.5 * (
            (self.bias_sigma ** 2 + self.bias_mu ** 2) / prior_var
            - 1
            - torch.log(self.bias_sigma ** 2 / prior_var)
        ).sum()
        return kl_w + kl_b


class BayesianIncentive(nn.Module):
    """
    Variational Bayesian incentive model.

    Minimises:
        E_{u~q}[ L_classifier ] + β · KL[q(u) || p(u)]

    This directly implements Contribution 3's probabilistic formulation:
        min_θ  E_{u~p(u)}[ max_{δ∈A(u)} L(θ, δ) ]
    """

    def __init__(
        self, input_dim: int, hidden: int = 256, prior_std: float = 1.0
    ):
        super().__init__()
        flat = input_dim * 2
        self.layers = nn.ModuleList([
            _LinearBayes(flat, hidden, prior_std),
            _LinearBayes(hidden, hidden // 2, prior_std),
            _LinearBayes(hidden // 2, 1, prior_std),
        ])
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x.view(x.size(0), -1), delta.view(delta.size(0), -1)], dim=1)
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i < len(self.layers) - 1:
                h = self.act(h)
        return h   # [B, 1]

    def kl_divergence(self) -> torch.Tensor:
        return sum(l.kl_divergence() for l in self.layers)


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Tabular Classifier  (for credit-scoring / fake-news domain experiments)
#     Contribution 4
# ──────────────────────────────────────────────────────────────────────────────

class TabularClassifier(nn.Module):
    """
    Small MLP for structured / tabular datasets (credit, news).
    No pre-training available → trained from scratch is acceptable here.
    """

    def __init__(self, input_dim: int, num_classes: int = 2, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
