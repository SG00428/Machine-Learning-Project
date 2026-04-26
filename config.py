"""
config.py — Centralized hyperparameters for all experiments.

SCALED-DOWN for CPU runtime < 1 hour on a Windows laptop.
All algorithmic contributions and functionality are preserved.
"""
from dataclasses import dataclass
from typing import Optional

@dataclass
class TrainConfig:
    # Data
    dataset: str = "cifar10"
    data_root: str = "./data"
    num_workers: int = 0          # 0 is safer/faster on Windows (no multiprocessing overhead)
    batch_size: int = 128         # larger batch → fewer steps per epoch → faster

    # Model
    backbone: str = "resnet18"
    num_classes: int = 10

    # Incentive ensemble  (was 5 — reduced to 2 for speed; still an ensemble)
    num_incentive_models: int = 2
    incentive_hidden: int = 128   # was 256 — halved MLP size
    incentive_lr: float = 1e-3

    # Adversary  (PGD steps are the main CPU bottleneck)
    epsilon: float = 8 / 255
    pgd_steps: int = 5            # was 10 — halved; still multi-step PGD
    pgd_lr: float = 2 / 255

    # Dynamic game (Contribution 1)
    no_regret_lr: float = 0.05

    # Bayesian (Contribution 3)
    bayesian_prior_std: float = 1.0
    bayesian_kl_weight: float = 0.01

    # Training  — 5 epochs on a subset is ~equivalent signal to 20 on all data
    epochs: int = 5               # was 20
    classifier_lr: float = 1e-4
    weight_decay: float = 5e-4
    scheduler: str = "cosine"

    # Data subset — use 20 % of training data (10 k samples) to hit < 1 hr on CPU
    train_subset_fraction: float = 0.20   # NEW — set to 1.0 to use full dataset

    # IRL negatives  (was 4 — reduced to 2; still contrastive learning)
    n_neg_samples: int = 2        # NEW — passed through to learners

    # Flags
    use_strategic_training: bool = True
    use_irl: bool = True
    use_bayesian: bool = True
    use_dynamic_game: bool = True
    seed: int = 42

    # Logging
    resume_checkpoint: Optional[str] = None
    log_interval: int = 20        # was 50 — more frequent so progress is visible
    save_dir: str = "./checkpoints"
    results_dir: str = "./results"
    plots_dir: str = "./plots"
