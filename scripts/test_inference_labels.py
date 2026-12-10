
import os
import sys
import glob
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from label_mapping import convert_segmentation

# Ajusta esta ruta si tu carpeta tiene otro nombre.
IXI_DIR = ROOT / "dataset" / "IXI_data"

atlas_path = IXI_DIR / "atlas.pkl"
patient_files = sorted(glob.glob(str(IXI_DIR / "Test" / "*.pkl")))

import pickle

with open(atlas_path, "rb") as f:
    x, x_seg = pickle.load(f)

with open(patient_files[0], "rb") as f:
    y, y_seg = pickle.load(f)

x_seg = convert_segmentation(x_seg, "IXI")
y_seg = convert_segmentation(y_seg, "IXI")

allowed_labels = set(range(36)) | {255}

assert set(np.unique(x_seg)).issubset(allowed_labels)
assert set(np.unique(y_seg)).issubset(allowed_labels)

print("IXI atlas labels:", np.unique(x_seg))
print("IXI patient labels:", np.unique(y_seg))
print("IXI label conversion: OK")


OASIS_DIR = ROOT / "dataset" / "OASIS_L2R_2021_task03"

oasis_files = sorted(glob.glob(str(OASIS_DIR / "Test" / "*.pkl")))

with open(oasis_files[0], "rb") as f:
    x, y, x_seg, y_seg = pickle.load(f)

x_seg = convert_segmentation(x_seg, "OASIS")
y_seg = convert_segmentation(y_seg, "OASIS")

assert set(np.unique(x_seg)).issubset(allowed_labels)
assert set(np.unique(y_seg)).issubset(allowed_labels)

print("OASIS moving labels:", np.unique(x_seg))
print("OASIS fixed labels:", np.unique(y_seg))
print("OASIS label conversion: OK")
