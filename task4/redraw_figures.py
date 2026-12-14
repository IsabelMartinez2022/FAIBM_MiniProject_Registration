import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import json
import math

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
from pathlib import Path
out = Path(__file__).resolve().parent
scales = json.loads((out / "displacement_scales.json").read_text())
for experiment in ("ixi", "oasis", "ixi_to_oasis", "oasis_to_ixi"):
    paths = sorted((out / experiment).glob("*_panels_slices.npz"))
    assert len(paths) == 2, (experiment, paths)
    upper = scales[experiment]["vmax"]
    ticks = scales[experiment]["ticks"]
    for path in paths:
        with np.load(path) as p:
            case_id, rank = str(p["case_id"]), str(p["rank"])
            fig, axes = plt.subplots(3, 4, figsize=(18, 12), layout="constrained")
            for axis in range(3):
                for col, (name, title) in enumerate([
                    ("fixed", "Fixed"), ("moving", "Moving"),
                    ("registered", "Registered"), ("magnitude", "Displacement (voxels)")]):
                    view = p[f"{name}_{axis}"]
                    options = dict(cmap="magma", vmin=0, vmax=upper) if col == 3 else dict(cmap="gray")
                    im = axes[axis, col].imshow(view, **options)
                    axes[axis, col].axis("off")
                    if axis == 0:
                        axes[axis, col].set_title(title, fontsize=22)
                    if col == 3:
                        bar = fig.colorbar(im, ax=axes[axis, col], shrink=0.85, ticks=ticks)
                        bar.ax.tick_params(labelsize=18)
            direction = experiment.upper().replace("_TO_", " → ")
            fig.suptitle(f"{direction} | {case_id} | {rank} Dice {float(p['dice']):.4f}"
                         f" | det J ≤ 0: {float(p['folding']):.2f}%", fontsize=23)
            fig.savefig(out / experiment / f"{rank}_{case_id}.pdf", dpi=300)
            plt.close(fig)
    print(experiment, "shared displacement range:", 0, upper, "voxels", flush=True)
(out / "displacement_scales.json").write_text(json.dumps(scales, indent=2))
assert len(list(out.glob("*/*.pdf"))) == 8
