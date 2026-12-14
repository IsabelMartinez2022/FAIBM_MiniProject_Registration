# Task 4 · Standard TransMorph
The group evaluated atlas-to-subject registration on 115 IXI test subjects and patient-to-patient registration on 19 OASIS validation pairs. We selected the highest and lowest mean Dice within each evaluation. The cases illustrate extremes; they do not estimate how often a visual error occurs.

| Evaluation | Case | Rank | Dice | Voxels with det J ≤ 0 | HD95 |
|---|---|---|---:|---:|---:|
| IXI | subject_366 | highest | 0.7955 | 1.507% | — |
| IXI | subject_206 | lowest | 0.6645 | 1.421% | — |
| OASIS | 0445_0446 | highest | 0.8736 | 0.881% | 1.278 |
| OASIS | 0440_0441 | lowest | 0.8155 | 0.664% | 1.994 |

Dice and folding quantify different properties. In both datasets the lower-Dice case had a smaller fraction of non-positive Jacobian determinants than the higher-Dice case. For OASIS the lower Dice was also accompanied by a larger boundary distance (HD95). A displacement magnitude map displays the size of the predicted movement. A large displacement alone does not establish a fold.

The IXI structure scores locate part of the overlap gap. The choroid plexus Dice was 0.460 in subject 366 versus 0.180 in subject 206, the third ventricle 0.804 versus 0.562, and the putamen 0.743 versus 0.518. The central intensity slices cannot independently establish overlap for an entire 3D label.

## Visual inspection
In the axial IXI slices the atlas has relatively narrow lateral ventricles. After registration their outlines expand toward the fixed anatomy, especially in subject 366. In subject 206 the fixed image has lower tissue contrast than the warped atlas, so brightness differences alone are difficult to interpret as alignment errors. For OASIS pair 0445_0446, the registered lateral ventricles more closely follow the fixed outline than the moving ventricles do. Pair 0440_0441 still shows good gross brain alignment, despite its lower whole-volume Dice and higher HD95. The extremal cases are relative to each evaluation. The displacement maps share their colour range and ticks across both cases in each experiment. Ranges in voxels are 0–30 for IXI, 0–15 for OASIS, and 0–20 for each cross-dataset evaluation. These three central slices cannot localize all folds or label mismatches.

## Reproducibility
The team's IXI mean Dice rounded to the official 0.753. Across all structure–case values the reproduced SD was 0.126 versus 0.123 in the reference; across case means it was 0.0305. These SDs have different denominators. The reproduced non-positive Jacobian fraction was 1.502% versus the reported 1.579%, a difference of −0.077 percentage points. Even on the same saved fields, switching from the official IXI to the Learn2Reg determinant implementation changes the team's result to 1.602%. This demonstrates sensitivity to metric implementation, although it does not identify the cause of the published discrepancy.

On OASIS validation, mean Dice (0.8575), HD95 (1.4594), and SDlogJ (0.1253) matched the team's cited leaderboard reference at four decimal places. To reproduce the comparisons, use the standard checkpoint, the correct split, and the same label grouping and interpolation. The team documents its package versions, use of the IXI test split, and its memory-saving implementation of one-hot label warping. IXI Dice covers 17 grouped structures; OASIS covers 35. Interpret each ranking within its own dataset and protocol.

[Team metrics, reference values and reproduction notes](https://github.com/IsabelMartinez2022/FAIBM_MiniProject_Registration/tree/42f2c43f51e21672367ce9c07c8b32946dec86ae/results)

## Cross-dataset evaluation

The first dataset names the training domain and the second the test domain. We ranked all 19 OASIS pairs and 115 IXI subjects by the team's common-label mean Dice in each direction. Only individual cases from per_case_extra.csv enter this ranking. The per-structure tables also contain Average and Stdev rows.

| Model → test | Case | Team Dice | Rerun Dice | Rerun det J ≤ 0 |
|---|---|---:|---:|---:|
| IXI → OASIS | p_0451_0452 | 0.821307 | 0.821278 | 0.973% |
| IXI → OASIS | p_0444_0445 | 0.718914 | 0.718933 | 1.613% |
| OASIS → IXI | subject_135 | 0.718723 | 0.718755 | 1.379% |
| OASIS → IXI | subject_206 | 0.468908 | 0.468940 | 1.190% |

On OASIS pair 0444_0445, the moving lateral ventricles appear wider than the fixed ventricles in the central axial slice. Registration narrows them substantially, with residual differences along the ventricular and cortical margins. The lower overlap coincides with more folding than in pair 0451_0452. On IXI, the registered atlas follows the ventricular outline more closely in subject 135. In subject 206 the central sagittal slice shows a pronounced change in the posterior contour and strong local displacement. The low contrast of the fixed scan limits visual interpretation. Subject 206 has the lowest Dice in both IXI evaluations, although its cross-dataset folding rate is lower than that of subject 135. The maps show displacement magnitude and cannot locate individual folds. The IXI evaluations use different label definitions, so their absolute Dice gap also reflects the scoring protocol.

## Running the notebook

Open Task4_TransMorph.ipynb in Google Colab, select a GPU and run all cells. The default reproduces the four cross-dataset PDFs and two metrics files. Set RUN_IN_DATASET = True to include the four same-dataset figures. Allow space for the two official data archives and checkpoints. The notebook extracts the selected inputs, runs the frozen standard models and downloads Task4_results.zip. The temporary images and flows stay in the Colab runtime.

Task4_selected_cases.csv records the original team scores for reporting and ranking. Same-dataset titles use the original Task 2 scores. Cross-dataset titles use the metrics measured during the T4 rerun. The maximum absolute Dice difference was 0.000032 and the maximum folding difference was 0.000320 percentage points. For subject 135 the two Dice values round to 0.7187 and 0.7188. Each cross-dataset metrics.csv records both sources, checkpoint hash and code revision. Pixelwise equality with the original predictions was not tested.

[Task 3 code and scores](https://github.com/IsabelMartinez2022/FAIBM_MiniProject_Registration/tree/71d85b8ef2f3d0253d3d2fe7ebc24c321a052e50)


The shared-scale update caches the displayed slices in each *_panels_slices.npz file and records exact limits in displacement_scales.json. The two cross-dataset metrics files record the latest rerun. Individual PDFs remain independent files.

To redraw the eight PDFs from the cached slices, install numpy and matplotlib and run python redraw_figures.py from this folder. Full 3D fields are retained only in the Colab runtime. The saved slices contain the exact displayed data.
