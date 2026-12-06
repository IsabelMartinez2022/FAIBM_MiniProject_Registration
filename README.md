# Reproducing TransMorph for deformable brain MRI registration

This repository reproduces and analyses **TransMorph** (Chen et al., *Medical Image Analysis*, 2022) on two brain
MRI datasets, using the authors' released pretrained weights and official code:

- **IXI**, atlas-to-patient registration
- **OASIS**, patient-to-patient registration from the Learn2Reg 2021 challenge

---

## Tasks Covered (`main` branch)

| Task | Description | Where in Repo |
|---|---|---|
| **Task 1** | Understand the TransMorph method: registration setup, architecture and training objective | Report |
| **Task 2** | Reproduce the published in-dataset results on **IXI** and **OASIS** with the pretrained models | [`scripts/ixi_infer.py`](scripts/ixi_infer.py), [`scripts/ixi_summarize.py`](scripts/ixi_summarize.py), [`scripts/oasis_infer.py`](scripts/oasis_infer.py), [`scripts/oasis_eval.py`](scripts/oasis_eval.py), [`results/`](results/README.md) |
| **Task 3** | Cross-dataset generalization: OASIS model on IXI and IXI model on OASIS | _to be added_ |
| **Task 4** | Qualitative evaluation of good and poor cases, and reproducibility analysis | [`scripts/visualize.py`](scripts/visualize.py), report |
| **Bonus** | Comparison with a TransMorph variant | _to be added_ |

---

## Repository structure

```
├── README.md
├── requirements.txt
├── scripts/                  our scripts
├── TransMorph_repo/          official code, unchanged (MIT licence, see TransMorph_repo/LICENSE)
│   ├── TransMorph_IXI/
│   └── TransMorph_OASIS/
└── results/                  metrics, figures and package versions, see results/README.md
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
