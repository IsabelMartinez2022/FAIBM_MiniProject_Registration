# Results

## Task 2: In-dataset reproduction

Reproduction of the published TransMorph results with the released pretrained weights:

- **IXI**, atlas-to-patient registration (paper Section 4.1.2), 115 test subjects
- **OASIS**, patient-to-patient registration, Learn2Reg 2021 (paper Section 4.1.3), 19 validation pairs

Setup, data and weights: see the [main README](../README.md).

### Metrics

| Dataset | Evaluation set | Metric | Reproduced | Published |
|---|---|---|---|---|
| IXI | test, n = 115 | Dice (17 structures) | 0.753 ± 0.126 ³ | 0.753 ± 0.123 ¹ |
| IXI | | % \|J\| ≤ 0 | 1.502 ± 0.342 | 1.579 ± 0.328 ¹ |
| OASIS | Learn2Reg validation, n = 19 | Dice (35 structures) | 0.8575 ± 0.0146 | 0.8575 ± 0.0145 ² |
| OASIS | | SDlogJ | 0.1253 ± 0.0156 | 0.1253 ² |
| OASIS | | HD95 | 1.4594 ± 0.3342 | 1.4594 ² |
| OASIS | | % \|J\| ≤ 0 | 0.807 ± 0.142 | not reported |

¹ Official repository, IXI results after the label-warping update of Sept 2022.
² Official repository, Learn2Reg validation leaderboard.
³ ± as in the official `IXI/analysis.py`: SD over all 17 × 115 structure–case values. SD across the
  115 cases: 0.030.

- **IXI Dice** follows the official `IXI/analysis.py`: 30 FreeSurfer labels grouped into 17 structures (left and
  right averaged).
- **OASIS** is evaluated on the 19 validation pairs, because the challenge's test labels are not public. The
  local evaluation reproduces the published leaderboard values to four decimals, so it is equivalent to the
  official Learn2Reg scoring.
- **% |J| ≤ 0** is the percentage of voxels where the deformation folds (non-positive Jacobian determinant). For
  both datasets it is computed with the same function, the official IXI implementation.
- ± is the standard deviation across cases, except where marked ³.

### Files in this folder

| Path | Content |
|---|---|
| [`ixi/summary.csv`](ixi/summary.csv) | mean and SD of all IXI metrics |
| [`ixi/per_structure_dice.csv`](ixi/per_structure_dice.csv) | Dice per structure (17), mean and SD over cases |
| [`ixi/per_case_17structures.csv`](ixi/per_case_17structures.csv) | per subject: Dice of each structure, mean Dice and % \|J\| ≤ 0 |
| [`ixi/per_case_extra.csv`](ixi/per_case_extra.csv) | per subject: file name, Dice over all 46 labels before and after registration, % \|J\| ≤ 0 (both Jacobian functions) |
| [`oasis/summary.csv`](oasis/summary.csv) | mean and SD of all OASIS metrics |
| [`oasis/per_structure_dice.csv`](oasis/per_structure_dice.csv) | Dice per label (35), mean and SD over pairs |
| [`oasis/per_case.csv`](oasis/per_case.csv) | per pair: Dice, HD95, SDlogJ and % \|J\| ≤ 0 |
| [`oasis/per_structure_dice_by_case.csv`](oasis/per_structure_dice_by_case.csv) | Dice of each label in each pair |
| [`oasis/per_structure_hd95_by_case.csv`](oasis/per_structure_hd95_by_case.csv) | HD95 of each label in each pair |
| [`figures/`](figures) | moving, fixed and warped images of example cases |
| [`pip_freeze.txt`](pip_freeze.txt) | exact package versions used |

### Scripts

| Script | Purpose | Based on (official code) |
|---|---|---|
| `scripts/ixi_infer.py` | IXI inference | `IXI/TransMorph/infer_TransMorph.py` |
| `scripts/ixi_summarize.py` | IXI reported metrics | grouping from `IXI/analysis.py` |
| `scripts/oasis_infer.py` | OASIS inference | `OASIS/TransMorph/submit_TransMorph.py` |
| `scripts/oasis_eval.py` | OASIS metrics | steps and metric code from `OASIS/evaluation.py` |
| `scripts/jacobian.py` | Jacobian-determinant functions | official IXI and Learn2Reg implementations |
| `scripts/visualize.py` | figures of moving, fixed and warped images | |

### Commands

```
# OASIS
python scripts/oasis_infer.py --pkl_dir dataset/OASIS/Test --weights_dir weights/OASIS --out_dir outputs/oasis --save_images 3
python scripts/oasis_eval.py  --pkl_dir dataset/OASIS/Test --disp_dir outputs/oasis/task_03 --out_dir outputs/oasis --save_images 3

# IXI
python scripts/ixi_infer.py --data_dir dataset/IXI --weights_dir weights/IXI --out_dir outputs/ixi --save_images 3
python scripts/ixi_summarize.py --csv outputs/ixi/TransMorph_ncc_1_diffusion_1.csv

# Figures
python scripts/visualize.py --out_dir outputs/ixi
python scripts/visualize.py --out_dir outputs/oasis
```
`ixi_infer.py` accepts `--resume` to continue an interrupted run.

### Changes compared with the official code

The official files in `TransMorph_repo/` are unchanged. Our scripts differ from the official ones as follows:

| Script | Change | Reason |
|---|---|---|
| `ixi_infer.py` | evaluates on `Test/` (official default: `Val/`) | the paper reports on the 115 test subjects |
| `ixi_infer.py` | label warping and Dice computed one label at a time | the official 46-channel one-hot tensors (2.5 GB each) exceed the memory of small GPUs; same arithmetic, results verified identical |
| `ixi_infer.py` | `--resume` option | continue an interrupted run |
| both inference scripts | `torch.load(..., weights_only=False)` | required by PyTorch ≥ 2.6 for the released checkpoints |
| both inference scripts | save deformation fields and example images | needed for the analysis |
| `oasis_infer.py` | model configuration `TransMorph` (script default: `TransMorph-Large`) | reproduce the standard model |
| `oasis_infer.py` | `os.path.basename` instead of `split('\\')` | the original handles only Windows paths |
| `oasis_eval.py` | local evaluation instead of upload to the challenge server | official metric code applied to the `.pkl` data |
| `ixi_summarize.py` | also reports SD across cases | the official ± is over all structure × case values |