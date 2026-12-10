
import json
from pathlib import Path

import numpy as np


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "label_mapping.json"


def load_label_mapping():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def convert_segmentation(segmentation, dataset, mapping_config=None):
    """
    Convert an original segmentation to the common label system.

    Parameters
    ----------
    segmentation : np.ndarray
        Original segmentation array.
    dataset : str
        Either "IXI" or "OASIS".
    mapping_config : dict, optional
        Mapping configuration loaded from JSON.

    Returns
    -------
    np.ndarray
        Segmentation with common IDs (0-35 and 255).
    """

    if mapping_config is None:
        mapping_config = load_label_mapping()

    if dataset not in mapping_config["datasets"]:
        raise ValueError(f"Unknown dataset: {dataset}")

    label_map = mapping_config["datasets"][dataset]["to_common"]

    segmentation = np.asarray(segmentation)

    # Convert source labels to Python integers.
    source_labels = np.unique(segmentation).astype(np.int64)
    known_labels = {int(k) for k in label_map.keys()}

    # Fail explicitly if unexpected labels are found.
    unknown_labels = set(source_labels.tolist()) - known_labels

    if unknown_labels:
        raise ValueError(
            f"Unexpected labels in {dataset}: "
            f"{sorted(unknown_labels)}"
        )

    # Build the converted segmentation.
    converted = np.full(
        segmentation.shape,
        mapping_config["ignore_id"],
        dtype=np.uint8
    )

    for source_id, target_id in label_map.items():
        converted[segmentation == int(source_id)] = target_id

    return converted
