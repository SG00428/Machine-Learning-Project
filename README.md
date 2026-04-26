# Strategic Robustness Under Adaptive Opponents

> Novel extensions to *"Adversaries with Incentives: A Strategic Alternative to Adversarial Robustness"* (arXiv 2406.11458)

---

## Contributions Implemented

| # | Contribution | Key file |
|---|---|---|
| 1 | **Dynamic Games** — EXP3 no-regret adaptive adversary | `adaptive_attacker.py` |
| 2 | **Inverse Strategic Learning (IRL)** — MaxEnt recovery of u* | `incentive_learning.py` |
| 3 | **Bayesian Incentive Uncertainty** — deep ensemble + variational | `models.py`, `incentive_learning.py` |
| 4 | **Real-world domain** — credit scoring strategic manipulation | `tabular_experiment.py` |
| 5 | **Learn adversary utility** — neural latent variable model | `models.py` (`BayesianIncentive`) |
| 6 | **Co-evolutionary defender–adversary** — repeated game loop | `train.py` |

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### Full training run (CIFAR-10, fine-tuned ResNet-18)
```bash
python train.py
# with options:
python train.py --epochs 30 --epsilon 0.031 --pgd_steps 20
```

### Ablation study (4 conditions: baseline / PGD / strategic / full)
```bash
python experiment.py
python experiment.py --fast   # 3-epoch smoke test
```

### Credit-scoring domain experiment (Contribution 4)
```bash
python tabular_experiment.py
```

### Flags

| Flag | Effect |
|---|---|
| `--no_irl` | Disable IRL incentive update (ablation) |
| `--no_bayesian` | Disable Bayesian KL term |
| `--no_dynamic_game` | Static incentive set only |
| `--no_strategic` | Fall back to standard PGD training |

---

## Output files

```
results/
  training_log.json          # per-epoch metrics (train.py)
  ablation_results.json      # 4-condition comparison (experiment.py)
  tabular_results.json       # credit scoring results

plots/
  accuracy_curves.png        # clean / PGD / strategic / adaptive accuracy
  degradation_gap.png        # accuracy drop under each attack type
  ablation_comparison.png    # grouped bar chart across conditions
  tabular_credit_results.png # credit-scoring domain results

checkpoints/
  ckpt_epoch_XX.pt           # classifier + ensemble state dicts
```

---

## Architecture overview

```
Classifier (ResNet-18, fine-tune last block + FC)
     │
     ├─── best_response() ←── IncentiveEnsemble (5 × IncentiveModel)
     │         ↑                    ↑
     │    adversary δ*         IRL update (MaxEnt)
     │                         Bayesian KL update
     │
     └─── AdaptiveAttacker (EXP3 over K utility hypotheses)
               ↕  weight update each epoch
          DynamicGameTracker → plots/degradation_gap.png
```

---

## Citation

```bibtex
@article{strategic_robustness_2024,
  title   = {Adversaries with Incentives: A Strategic Alternative to Adversarial Robustness},
  journal = {arXiv:2406.11458},
  year    = {2024}
}
```
