"""
train.py — Main training loop integrating all six contributions.

Usage
-----
    python train.py                          # default CIFAR-10 (scaled-down)
    python train.py --epochs 5
    python train.py --no_dynamic_game        # ablation
    python train.py --no_irl                 # ablation
    python train.py --full                   # full-scale (original settings)
"""

from __future__ import annotations
import argparse
import os
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import TrainConfig
from models import Classifier, IncentiveEnsemble, BayesianIncentive
from adversary import best_response, pgd_attack
from incentive_learning import IncentiveLearner, BayesianIncentiveLearner
from adaptive_attacker import (
    AdaptiveAttacker,
    DynamicGameTracker,
    evaluate_clean,
    evaluate_pgd,
    evaluate_strategic,
    evaluate_adaptive,
)
from utils import (
    set_seed,
    AverageMeter,
    save_checkpoint,
    load_checkpoint,
    plot_training_curves,
)


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def get_cifar10_loaders(cfg: TrainConfig):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_ds = datasets.CIFAR10(cfg.data_root, train=True,  download=True, transform=train_tf)
    test_ds  = datasets.CIFAR10(cfg.data_root, train=False, download=True, transform=test_tf)

    # ── Subset for speed (controlled by train_subset_fraction) ───────────────
    if cfg.train_subset_fraction < 1.0:
        n = int(len(train_ds) * cfg.train_subset_fraction)
        indices = torch.randperm(len(train_ds))[:n].tolist()
        train_ds = Subset(train_ds, indices)
        print(f"[INFO] Using {n}/{len(datasets.CIFAR10(cfg.data_root, train=True, download=False))} "
              f"training samples ({cfg.train_subset_fraction*100:.0f}%)")

    # Smaller test subset for faster evaluation (2 k samples, all classes covered)
    n_test = min(2000, len(test_ds))
    test_indices = torch.randperm(len(test_ds))[:n_test].tolist()
    test_ds_eval = Subset(test_ds, test_indices)

    train_loader = DataLoader(train_ds,      batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=False)
    test_loader  = DataLoader(test_ds_eval,  batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=False)
    return train_loader, test_loader, 3 * 32 * 32


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg: TrainConfig) -> dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device}")

    os.makedirs(cfg.save_dir,    exist_ok=True)
    os.makedirs(cfg.results_dir, exist_ok=True)
    os.makedirs(cfg.plots_dir,   exist_ok=True)

    train_loader, test_loader, input_dim = get_cifar10_loaders(cfg)

    # ── Models ───────────────────────────────────────────────────────────────
    classifier = Classifier(num_classes=cfg.num_classes).to(device)

    ensemble = IncentiveEnsemble(
        input_dim=input_dim,
        num_models=cfg.num_incentive_models,
        hidden=cfg.incentive_hidden,
    ).to(device)

    bayes_incentive = BayesianIncentive(
        input_dim=input_dim,
        hidden=cfg.incentive_hidden,
        prior_std=cfg.bayesian_prior_std,
    ).to(device)

    # ── Optimisers ───────────────────────────────────────────────────────────
    opt_clf   = optim.AdamW(
        filter(lambda p: p.requires_grad, classifier.parameters()),
        lr=cfg.classifier_lr, weight_decay=cfg.weight_decay,
    )
    opt_ens   = optim.Adam(ensemble.parameters(),        lr=cfg.incentive_lr)
    opt_bayes = optim.Adam(bayes_incentive.parameters(), lr=cfg.incentive_lr)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        opt_clf, T_max=cfg.epochs * len(train_loader)
    )

    # ── IRL learners ─────────────────────────────────────────────────────────
    irl_learner   = IncentiveLearner(ensemble, opt_ens,
                                     n_neg_samples=cfg.n_neg_samples)
    bayes_learner = BayesianIncentiveLearner(
        bayes_incentive, opt_bayes, kl_weight=cfg.bayesian_kl_weight,
        n_neg_samples=cfg.n_neg_samples,
    )

    # ── Adaptive attacker ────────────────────────────────────────────────────
    adaptive_attacker = AdaptiveAttacker(
        model=classifier,
        incentive_model=ensemble,
        lr=cfg.no_regret_lr,
        epsilon=cfg.epsilon,
        pgd_steps=cfg.pgd_steps,
        step_size=cfg.pgd_lr,
    )

    tracker  = DynamicGameTracker()
    all_logs = []

    # ── Resume from checkpoint (optional) ────────────────────────────────
    start_epoch = 0
    if cfg.resume_checkpoint and os.path.isfile(cfg.resume_checkpoint):
        print(f"[INFO] Resuming from {cfg.resume_checkpoint}")
        ckpt = load_checkpoint(cfg.resume_checkpoint, map_location=device)
        classifier.load_state_dict(ckpt["classifier"])
        ensemble.load_state_dict(ckpt["ensemble"])
        bayes_incentive.load_state_dict(ckpt["bayes"])
        opt_clf.load_state_dict(ckpt["opt_clf"])
        start_epoch = ckpt["epoch"]
        print(f"[INFO] Resumed at epoch {start_epoch}")

    print("=" * 65)
    print("  Strategic Robustness Under Adaptive Opponents")
    print(f"  ε={cfg.epsilon:.4f}  steps={cfg.pgd_steps}  "
          f"ensemble={cfg.num_incentive_models}  epochs={cfg.epochs}")
    if start_epoch:
        print(f"  Resuming from epoch {start_epoch}")
    print("=" * 65)

    # ─────────────────────────────────────────────────────────────────────────
    # Epoch loop
    # ─────────────────────────────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg.epochs):
        classifier.train()
        t0 = time.time()
        meters = {k: AverageMeter() for k in ["clf", "irl", "bayes"]}

        for step, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            # (a) Adversarial perturbation
            if cfg.use_strategic_training:
                delta = best_response(
                    classifier, ensemble, x, y,
                    epsilon=cfg.epsilon, steps=cfg.pgd_steps, step_size=cfg.pgd_lr,
                )
            else:
                delta = pgd_attack(classifier, x, y,
                                   epsilon=cfg.epsilon, steps=cfg.pgd_steps,
                                   step_size=cfg.pgd_lr)

            # (b) Classifier update
            adv_x    = (x + delta).clamp(0.0, 1.0)
            clf_loss = F.cross_entropy(classifier(adv_x), y)
            opt_clf.zero_grad()
            clf_loss.backward()
            nn.utils.clip_grad_norm_(classifier.parameters(), 5.0)
            opt_clf.step()
            scheduler.step()
            meters["clf"].update(clf_loss.item())

            # (c) IRL incentive update
            if cfg.use_irl:
                irl_loss = irl_learner.update(x.detach(), delta.detach())
                meters["irl"].update(irl_loss)

            # (d) Bayesian variational update
            if cfg.use_bayesian:
                b_out = bayes_learner.update(
                    x.detach(), delta.detach(),
                    dataset_size=len(train_loader.dataset),
                )
                meters["bayes"].update(b_out["total"])

            if (step + 1) % cfg.log_interval == 0:
                print(f"  Ep{epoch+1:02d}[{step+1:4d}/{len(train_loader)}] "
                      f"CLF={meters['clf'].avg:.4f}  "
                      f"IRL={meters['irl'].avg:.4f}  "
                      f"BAYES={meters['bayes'].avg:.4f}")

        # ── Epoch evaluation ─────────────────────────────────────────────────
        clean_acc     = evaluate_clean(classifier, test_loader, device)
        pgd_acc       = evaluate_pgd(classifier, test_loader, device,
                                     epsilon=cfg.epsilon, steps=cfg.pgd_steps)
        strategic_acc = evaluate_strategic(classifier, ensemble, test_loader, device,
                                           epsilon=cfg.epsilon, steps=cfg.pgd_steps)
        adaptive_acc  = 0.0
        if cfg.use_dynamic_game:
            adaptive_attacker.reset_weights()
            adaptive_acc = evaluate_adaptive(classifier, adaptive_attacker,
                                             test_loader, device)

        tracker.log("clean",     clean_acc)
        tracker.log("pgd",       pgd_acc)
        tracker.log("strategic", strategic_acc)
        tracker.log("adaptive",  adaptive_acc)

        log = {
            "epoch":         epoch + 1,
            "time_s":        round(time.time() - t0, 1),
            "clf_loss":      round(meters["clf"].avg,   4),
            "irl_loss":      round(meters["irl"].avg,   4),
            "bayes_loss":    round(meters["bayes"].avg, 4),
            "clean_acc":     round(clean_acc,     4),
            "pgd_acc":       round(pgd_acc,       4),
            "strategic_acc": round(strategic_acc, 4),
            "adaptive_acc":  round(adaptive_acc,  4),
        }
        all_logs.append(log)

        print(f"\n  ╔══ Epoch {epoch+1:02d}/{cfg.epochs} {'═'*40}\n"
              f"  ║  Clean={clean_acc*100:.2f}%  PGD={pgd_acc*100:.2f}%  "
              f"Strategic={strategic_acc*100:.2f}%  Adaptive={adaptive_acc*100:.2f}%\n"
              f"  ╚{'═'*50}\n")

        save_checkpoint(
            {"epoch": epoch+1,
             "classifier":  classifier.state_dict(),
             "ensemble":    ensemble.state_dict(),
             "bayes":       bayes_incentive.state_dict(),
             "opt_clf":     opt_clf.state_dict()},
            filepath=os.path.join(cfg.save_dir, f"ckpt_epoch_{epoch+1:02d}.pt"),
        )

    # ── Final artefacts ───────────────────────────────────────────────────────
    results_path = os.path.join(cfg.results_dir, "training_log.json")
    with open(results_path, "w") as f:
        json.dump(all_logs, f, indent=2)
    print(f"[INFO] Results → {results_path}")

    plot_training_curves(tracker.summary(), cfg.plots_dir)
    return tracker.summary()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Strategic Robustness Training")
    p.add_argument("--epochs",      type=int,   default=None,
                   help="Override epochs (default from config)")
    p.add_argument("--batch_size",  type=int,   default=None)
    p.add_argument("--epsilon",     type=float, default=8/255)
    p.add_argument("--pgd_steps",   type=int,   default=None)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--save_dir",    default="./checkpoints")
    p.add_argument("--results_dir", default="./results")
    p.add_argument("--plots_dir",   default="./plots")
    p.add_argument("--resume",       default=None,  help="Path to checkpoint to resume from")
    p.add_argument("--no_irl",           action="store_true")
    p.add_argument("--no_bayesian",      action="store_true")
    p.add_argument("--no_dynamic_game",  action="store_true")
    p.add_argument("--no_strategic",     action="store_true")
    p.add_argument("--full",  action="store_true",
                   help="Full-scale run (original 20 epochs, all 50k samples, 5 models, 10 PGD steps)")
    args = p.parse_args()

    cfg = TrainConfig(
        epsilon=args.epsilon,
        seed=args.seed,
        save_dir=args.save_dir,
        results_dir=args.results_dir,
        plots_dir=args.plots_dir,
        resume_checkpoint=args.resume,
        use_irl=not args.no_irl,
        use_bayesian=not args.no_bayesian,
        use_dynamic_game=not args.no_dynamic_game,
        use_strategic_training=not args.no_strategic,
    )

    if args.full:
        # Restore original settings
        cfg.epochs                 = 20
        cfg.batch_size             = 64
        cfg.num_incentive_models   = 5
        cfg.incentive_hidden       = 256
        cfg.pgd_steps              = 10
        cfg.train_subset_fraction  = 1.0
        cfg.n_neg_samples          = 4
        cfg.num_workers            = 4
        cfg.log_interval           = 50
        print("[INFO] --full flag: using original full-scale configuration")

    # Per-argument overrides (take priority over --full)
    if args.epochs     is not None: cfg.epochs     = args.epochs
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.pgd_steps  is not None: cfg.pgd_steps  = args.pgd_steps

    return cfg


if __name__ == "__main__":
    train(parse_args())
