# Bonus · TransMorph variants on IXI

Start with the table below for the three pretrained variants and the standard Task 2 baseline. Each variant has its own folder: [bspl](bspl/summary.csv), [Bayes](bayes/summary.csv), and [diff](diff/summary.csv). The two PDFs in each folder show the subjects with the highest and lowest case-mean Dice for that variant. The images and metrics can be viewed without running Colab.

## Reproduce a run

Open the [notebook](../../../notebooks/IXI_TransMorph_Bonus.ipynb) in Google Colab, select a GPU, set `VARIANT` to `"diff"`, `"bspl"`, or `"bayes"`, and run all cells. Each run downloads the official IXI data and the selected checkpoint, checks one case, evaluates 115 test subjects and exports a ZIP. Repeat for another variant if needed. Bayes uses 25 predictions per subject. The data and weights are downloaded at runtime.

## Files in each variant folder

| File | What to use it for |
| --- | --- |
| `comparison_to_standard.csv` | Compare each metric with standard TransMorph. Delta is variant minus standard. |
| `summary.csv` | View aggregate metrics. The table below uses SD **across cases**, not across all structure–case values. |
| `per_case_17structures.csv` | Find a subject by ID, see its mean Dice and folding percentage, or reproduce the best/worst selection. |
| `per_structure_dice.csv`, `per_label_scores.csv` | Inspect grouped anatomy scores or the original per-label scores. |
| `high_dice_*.pdf`, `low_dice_*.pdf` | Open or insert one example per figure in LaTeX. |
| `run_metadata.json` | Identify the checkpoint and its hash, pinned commits, GPU, PyTorch version and seed. |

## Protocol

We compared the released TransMorph-diff, TransMorph-bspl and TransMorph-Bayes checkpoints with our Task 2 standard TransMorph baseline on the same 115 IXI Test subjects. The atlas was moving and each subject was fixed. Each variant used its official spatial transform to warp one-hot labels by trilinear interpolation, followed by argmax. We used the same 17 grouped structures and voxelwise non-positive Jacobian determinant metric as the baseline. All runs used pretrained weights.

## Results

| Model | Mean Dice ± SD across cases | Voxels with det J ≤ 0, mean ± SD across cases |
| --- | ---: | ---: |
| Standard TransMorph | 0.7527 ± 0.0305 | 1.5020% ± 0.3415% |
| TransMorph-diff | 0.5943 ± 0.0455 | 0.0000% ± 0.0000% |
| TransMorph-bspl | 0.7607 ± 0.0266 | 0.0000% ± 0.0000% |
| TransMorph-Bayes | 0.7530 ± 0.0301 | 1.4644% ± 0.3168% |

**B-spline deformation.** TransMorph-bspl improved mean Dice by 0.0080 and had no detected folds on the sampled voxel grid. This is consistent with the model's integrated B-spline deformation. The high-Dice example (subject 347, Dice 0.7981) shows closer visual agreement around the lateral ventricles than the low-Dice example (subject 206, Dice 0.6734). Both had zero detected folds, so the folding metric and anatomical overlap capture different aspects of registration.

[Higher-Dice example](bspl/high_dice_subject_347.pdf) · [Lower-Dice example](bspl/low_dice_subject_206.pdf) · [Comparison CSV](bspl/comparison_to_standard.csv)

**Bayesian uncertainty.** We drew 25 stochastic predictions per subject and, following the released inference script, scored the draw with the lowest fixed-image MSE. The uncertainty maps show the square root of the sum of the sample variances of the three displacement components, in voxels. Bayes had nearly the same mean Dice as standard TransMorph, with a decrease of 0.038 percentage points in the mean fraction of voxels with non-positive Jacobian determinants.

The Bayes examples show localized uncertainty in both the lower-Dice case (subject 206, Dice 0.6598, mean foreground uncertainty 0.2471 voxels) and the higher-Dice case (subject 366, Dice 0.7940, mean foreground uncertainty 0.2526 voxels). Across all 115 subjects, Spearman's ρ between mean foreground uncertainty and 1 − Dice was 0.0079. In this experiment, spatial uncertainty showed where the stochastic predictions disagreed, while averaging it over the whole foreground gave little indication of overall case difficulty. The figure panels use independent color scales. Refer to the color bars when comparing magnitudes.

[Higher-Dice example](bayes/high_dice_subject_366.pdf) · [Lower-Dice example](bayes/low_dice_subject_206.pdf) · [Comparison CSV](bayes/comparison_to_standard.csv)

**TransMorph-diff.** Across 115 subjects, mean Dice decreased by 0.1584 relative to standard TransMorph. No voxels had a non-positive Jacobian determinant under the official evaluation. The model achieved local regularity by this measure, but anatomical overlap was lower. The mean closely matches the official IXI value (0.594).

[Higher-Dice example](diff/high_dice_subject_199.pdf) · [Lower-Dice example](diff/low_dice_subject_378.pdf) · [Comparison CSV](diff/comparison_to_standard.csv)

[Official IXI data and checkpoints](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/TransMorph_on_IXI.md) · [Task 2 baseline](https://github.com/IsabelMartinez2022/FAIBM_MiniProject_Registration/tree/fd900e14cbaf22318deb94184224a3bbab4afb5a/results/ixi) · [Reproduction notebook](../../../notebooks/IXI_TransMorph_Bonus.ipynb)
