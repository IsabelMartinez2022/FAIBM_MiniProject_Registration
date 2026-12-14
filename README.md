# Reproducing TransMorph for deformable brain MRI registration

This repository reproduces and analyses **TransMorph** (Chen et al., *Medical Image Analysis*, 2022) on two brain
MRI datasets, using the authors' released pretrained weights and official code:

- **IXI**, atlas-to-patient registration
- **OASIS**, patient-to-patient registration from the Learn2Reg 2021 challenge

---

## Tasks and where to find them

Task 2 and the bonus are on the `main` branch. Tasks 3 and 4 are kept on their own branches.

| Task | Description | Branch | Where in Repo |
|---|---|---|---|
| **Task 1** | Understand the TransMorph method: registration setup, architecture and training objective | – | Report |
| **Task 2** | Reproduce the published in-dataset results on **IXI** and **OASIS** with the pretrained models | `main` | [`scripts/ixi_infer.py`](scripts/ixi_infer.py), [`scripts/ixi_summarize.py`](scripts/ixi_summarize.py), [`scripts/oasis_infer.py`](scripts/oasis_infer.py), [`scripts/oasis_eval.py`](scripts/oasis_eval.py), [`scripts/jacobian.py`](scripts/jacobian.py), [`scripts/visualize.py`](scripts/visualize.py), [`results/`](results/README.md) |
| **Task 3** | Cross-dataset generalization: OASIS model on IXI and IXI model on OASIS | [`task3_cross_dataset_evaluation`](../../tree/task3_cross_dataset_evaluation) | [`scripts/ixi_infer_task03.py`](../../blob/task3_cross_dataset_evaluation/scripts/ixi_infer_task03.py), [`scripts/oasis_infer_task03.py`](../../blob/task3_cross_dataset_evaluation/scripts/oasis_infer_task03.py), [`scripts/label_mapping.py`](../../blob/task3_cross_dataset_evaluation/scripts/label_mapping.py), [`config/label_mapping.json`](../../blob/task3_cross_dataset_evaluation/config/label_mapping.json) |
| **Task 4** | Qualitative evaluation of good and poor cases, and reproducibility analysis | [`task4_qualitative_evaluation`](../../tree/task4_qualitative_evaluation) | [`task4/Task4_TransMorph.ipynb`](../../blob/task4_qualitative_evaluation/task4/Task4_TransMorph.ipynb), [`task4/redraw_figures.py`](../../blob/task4_qualitative_evaluation/task4/redraw_figures.py) |
| **Bonus** | Comparison of TransMorph variants with the standard model: TransMorph-bspl, TransMorph-diff and TransMorph-Bayes on **IXI**, TransMorph-Large on **OASIS** | `main` | IXI: [`bonus/notebooks/IXI_TransMorph_Bonus.ipynb`](bonus/notebooks/IXI_TransMorph_Bonus.ipynb), [`bonus/results/ixi/`](bonus/results/ixi/README.md); OASIS: [`scripts/colab/run_bonus.py`](scripts/colab/run_bonus.py), [`scripts/colab/launch_bonus.sh`](scripts/colab/launch_bonus.sh), [`scripts/compare.py`](scripts/compare.py), [`scripts/download.sh`](scripts/download.sh), [`bonus/results/oasis/`](bonus/results/oasis/README.md); see [`bonus/README.md`](bonus/README.md) |

---

## Repository structure (`main`)

```
├── README.md
├── requirements.txt
├── scripts/                  our scripts: Task 2 and the OASIS bonus (colab/, compare.py, download.sh)
├── bonus/                    bonus: TransMorph variants, see bonus/README.md
│   ├── notebooks/            IXI bonus notebook
│   └── results/
│       ├── ixi/              TransMorph-bspl, -diff and -Bayes on IXI
│       └── oasis/            TransMorph-Large vs. TransMorph on OASIS
├── TransMorph_repo/          official code, unchanged (MIT licence, see TransMorph_repo/LICENSE)
│   ├── TransMorph_IXI/
│   └── TransMorph_OASIS/
└── results/                  Task 2 metrics, figures and package versions, see results/README.md
```

Data, pretrained weights and full outputs (deformation fields, several GB) are not included.

---

## Setup

### Requirements
- An NVIDIA GPU (the official code requires CUDA)
- Python 3.9 and the packages in `requirements.txt`, with PyTorch installed first with CUDA support:
  ```
  conda create -n transmorph python=3.9 -y
  conda activate transmorph
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  pip install -r requirements.txt
  ```

### Data and weights
Download from the official instructions,
[`IXI/TransMorph_on_IXI.md`](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/IXI/TransMorph_on_IXI.md)
and
[`OASIS/TransMorph_on_OASIS.md`](https://github.com/junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration/blob/main/OASIS/TransMorph_on_OASIS.md):

| Item | Place in |
|---|---|
| IXI preprocessed data | `dataset/IXI/` (contains `atlas.pkl`, `Test/`) |
| OASIS preprocessed data | `dataset/OASIS/` (contains `Test/`) |
| IXI TransMorph weights | `weights/IXI/` |
| OASIS TransMorph weights (standard model, not TransMorph-Large) | `weights/OASIS/` |

All commands are run from the repository root.
