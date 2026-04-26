"""
inference.py — Load a trained strategic classifier and predict on new samples.

Usage
-----
    # Single image / sample prediction
    python inference.py --checkpoint checkpoints/ckpt_epoch_20.pt --input sample.png

    # Batch prediction on a CSV of tabular features
    python inference.py --checkpoint checkpoints/ckpt_epoch_20.pt --csv data/new_applicants.csv

    # Predict with robustness report (shows clean vs strategic vs PGD decisions)
    python inference.py --checkpoint checkpoints/ckpt_epoch_20.pt --csv data/test.csv --report
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from models import Classifier, TabularClassifier, IncentiveEnsemble
from adversary import best_response, pgd_attack
from utils import load_checkpoint


# ─────────────────────────────────────────────────────────────────────────────
# Predictor class — wraps classifier + ensemble for production inference
# ─────────────────────────────────────────────────────────────────────────────

class StrategicPredictor:
    """
    Production-ready predictor that:
      1. Returns clean predictions.
      2. Optionally returns predictions under simulated strategic attack
         (useful for stress-testing deployed systems).
      3. Returns per-sample uncertainty from the incentive ensemble.

    Parameters
    ----------
    checkpoint_path : Path to saved .pt checkpoint from train.py.
    model_type      : "image" (ResNet-18) or "tabular" (MLP).
    input_dim       : Required for tabular models.
    num_classes     : Number of output classes.
    device          : Inference device.
    """

    def __init__(
        self,
        checkpoint_path: str,
        model_type: str = "tabular",
        input_dim:  int = 10,
        num_classes: int = 2,
        device: str = "cpu",
    ):
        self.device     = torch.device(device)
        self.model_type = model_type
        self.input_dim  = input_dim

        # Load classifier
        if model_type == "image":
            self.clf = Classifier(num_classes=num_classes)
        else:
            self.clf = TabularClassifier(input_dim=input_dim,
                                         num_classes=num_classes)

        # Load incentive ensemble
        self.ensemble = IncentiveEnsemble(
            input_dim=input_dim, num_models=5, hidden=256
        )

        # Restore weights
        ckpt = load_checkpoint(checkpoint_path, map_location=self.device)
        self.clf.load_state_dict(ckpt["classifier"])
        if "ensemble" in ckpt:
            self.ensemble.load_state_dict(ckpt["ensemble"])

        self.clf.to(self.device).eval()
        self.ensemble.to(self.device).eval()
        print(f"[Inference] Loaded checkpoint: {checkpoint_path}")

    # ── Core predict ────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(
        self, x: torch.Tensor
    ) -> dict:
        """
        Clean prediction with uncertainty estimate.

        Returns
        -------
        dict with keys:
            labels      : Predicted class indices [N]
            probs       : Softmax probabilities    [N, C]
            uncertainty : Ensemble std over utility (epistemic uncertainty) [N]
        """
        x = x.to(self.device)
        logits = self.clf(x)
        probs  = F.softmax(logits, dim=1)
        labels = probs.argmax(dim=1)

        # Ensemble uncertainty (use zero delta → measures input-level uncertainty)
        delta_zero = torch.zeros_like(x)
        _, std, _  = self.ensemble(x, delta_zero)
        uncertainty = std.squeeze(-1)

        return {
            "labels":      labels.cpu().numpy(),
            "probs":       probs.cpu().numpy(),
            "uncertainty": uncertainty.cpu().numpy(),
        }

    # ── Strategic stress-test ───────────────────────────────────────────────

    def predict_under_attack(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        attack: str = "strategic",
        epsilon: float = 8 / 255,
        steps: int = 10,
    ) -> dict:
        """
        Predict after simulating an adversarial/strategic attack.

        Parameters
        ----------
        attack : "strategic" | "pgd" | "none"
        """
        x, y = x.to(self.device), y.to(self.device)

        if attack == "strategic":
            delta = best_response(self.clf, self.ensemble, x, y,
                                  epsilon=epsilon, steps=steps)
        elif attack == "pgd":
            delta = pgd_attack(self.clf, x, y, epsilon=epsilon, steps=steps)
        else:
            delta = torch.zeros_like(x)

        adv_x  = (x + delta).clamp(0.0, 1.0)
        result = self.predict(adv_x)
        result["attack"]        = attack
        result["avg_delta_norm"] = float(delta.norm(dim=list(range(1, delta.dim()))).mean())
        return result

    # ── Robustness report ───────────────────────────────────────────────────

    def robustness_report(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        epsilon: float = 8 / 255,
    ) -> dict:
        """
        Full robustness report for a batch:
        clean accuracy, strategic accuracy, PGD accuracy, uncertainty.
        """
        y_np = y.numpy()

        clean    = self.predict(x)
        strat    = self.predict_under_attack(x, y, "strategic", epsilon)
        pgd      = self.predict_under_attack(x, y, "pgd",       epsilon)

        def acc(preds): return float((preds == y_np).mean())

        report = {
            "n_samples":         len(y_np),
            "clean_accuracy":    acc(clean["labels"]),
            "strategic_accuracy": acc(strat["labels"]),
            "pgd_accuracy":      acc(pgd["labels"]),
            "mean_uncertainty":  float(clean["uncertainty"].mean()),
            "max_uncertainty":   float(clean["uncertainty"].max()),
            "strategic_delta_norm": strat["avg_delta_norm"],
            "pgd_delta_norm":    pgd["avg_delta_norm"],
        }
        return report


# ─────────────────────────────────────────────────────────────────────────────
# CLI helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_csv(path: str):
    """Load CSV: last column = label, rest = features."""
    import pandas as pd
    df  = pd.read_csv(path)
    X   = df.iloc[:, :-1].values.astype(np.float32)
    y   = df.iloc[:,  -1].values.astype(np.int64)
    return torch.from_numpy(X), torch.from_numpy(y)


def main():
    p = argparse.ArgumentParser(description="Strategic Classifier Inference")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--csv",        default=None,  help="CSV file for batch prediction")
    p.add_argument("--input_dim",  type=int, default=10)
    p.add_argument("--num_classes",type=int, default=2)
    p.add_argument("--epsilon",    type=float, default=0.3)
    p.add_argument("--report",     action="store_true",
                   help="Print full robustness report")
    p.add_argument("--device",     default="cpu")
    args = p.parse_args()

    predictor = StrategicPredictor(
        checkpoint_path=args.checkpoint,
        model_type="tabular",
        input_dim=args.input_dim,
        num_classes=args.num_classes,
        device=args.device,
    )

    if args.csv:
        X, y = _load_csv(args.csv)
        print(f"[Inference] Loaded {len(X)} samples from {args.csv}")

        if args.report:
            report = predictor.robustness_report(X, y, epsilon=args.epsilon)
            print("\n" + "="*50)
            print("  ROBUSTNESS REPORT")
            print("="*50)
            for k, v in report.items():
                if isinstance(v, float):
                    print(f"  {k:<28} {v:.4f}")
                else:
                    print(f"  {k:<28} {v}")
            print("="*50)
        else:
            result = predictor.predict(X)
            print("\nPredictions (first 10):")
            print(f"  Labels:      {result['labels'][:10]}")
            print(f"  Uncertainty: {result['uncertainty'][:10].round(4)}")

    else:
        print("[Inference] No --csv provided. Pass --csv path/to/data.csv")
        sys.exit(1)


if __name__ == "__main__":
    main()
