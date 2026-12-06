# BONUS TASK: TransMorph-Large vs standard TransMorph (OASIS)

Everything in this folder comes from the **bonus task**, not Task 2 (Task 2 results are in `../../../results/oasis/` and `../../../results/ixi/`).

- **Dataset:** OASIS, Learn2Reg 2021 Task 3, the same 19 validation pairs as Task 2 (`dataset/OASIS/Test`).
- **Models:** standard `TransMorph` and `TransMorph-Large`, both the authors' released pretrained OASIS weights.
- **No training or fine-tuning** was done. Inference only.
- **Protocol:** identical to Task 2 (`scripts/oasis_infer.py` + `scripts/oasis_eval.py`, unchanged metrics).
- **Why Large:** the official OASIS page releases weights only for these two models. TransMorph-diff, -bspl and -Bayes
  have no OASIS weights, so they would need training.
- **Hardware:** Google Colab GPU (device name is recorded in `oasis_*/inference_cost.csv`).

## Reproduce
```
bash scripts/colab/launch_bonus.sh A100     # runs scripts/colab/run_bonus.py on Colab, writes bonus/results/oasis/
```

## Files
| Path | Content |
|---|---|
| `transmorph/`, `transmorph-large/` (one folder per model) | `per_case.csv`, `per_structure_*`, `summary.csv`, `inference_cost.csv` |
| `comparison.csv` | mean ± std per model, parameters, time, GPU memory |
| `paired_TransMorph-Large_vs_TransMorph.csv` | paired per-case differences, Wilcoxon p |
| `per_structure_{dice,hd95}_delta.csv` | per-label differences |
| `figures/` | boxplots, per-case scatter, per-structure Dice deltas |

## Results (19 validation pairs, Colab Tesla T4)

| Model | Dice | HD95 | SDlogJ | % \|J\| ≤ 0 (IXI fn) | Params | s/pair | Peak GPU mem |
|---|---|---|---|---|---|---|---|
| TransMorph | 0.8575 ± 0.0146 | 1.459 ± 0.334 | 0.1253 ± 0.0156 | 0.807 ± 0.142 | 46.6 M | 0.40 | 2.06 GB |
| TransMorph-Large | 0.8623 ± 0.0144 | 1.431 ± 0.282 | 0.1276 ± 0.0207 | 0.765 ± 0.139 | 107.9 M | 0.44 | 2.74 GB |
| Published (standard / Large) | 0.8575 / 0.8623 | 1.4594 / 1.4315 | 0.1253 / 0.1276 | not reported | | | |

Both models reproduce the published leaderboard values (regression check of the unchanged standard-model path).

Paired Large − standard (`paired_TransMorph-Large_vs_TransMorph.csv`, Wilcoxon signed-rank, n = 19):
- Dice +0.0047, better in 18/19 pairs, p = 2e-5.
- % |J| ≤ 0: −0.042 (IXI function), fewer folds in 19/19 pairs, p = 4e-6.
- HD95 (−0.028, p = 0.28) and SDlogJ (+0.002, p = 0.20) are not significantly different.

Timing is from the first run on a T4 (the first case includes warm-up and is excluded from the mean).
