"""MMSeg dataset configuration shared by linear probes."""

from pathlib import Path
from typing import Any
from omegaconf import DictConfig


def build_dataset_config(dataset_cfg: DictConfig) -> dict[str, Any]:
    """Create the MMSeg test dataset configuration for one benchmark."""
    data_root = Path(dataset_cfg.data_root)
    image_root = data_root / dataset_cfg.image_path
    mask_root = data_root / dataset_cfg.mask_path
    for required_dir in (data_root, image_root, mask_root):
        if not required_dir.is_dir():
            raise FileNotFoundError(
                f"Required dataset directory not found: {required_dir}"
            )

    annotation_file = dataset_cfg.annotation_file
    if annotation_file is not None:
        annotation_path = data_root / annotation_file
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Required dataset split file not found: {annotation_path}"
            )

    dataset = {
        "type": str(dataset_cfg.dataset_type),
        "data_root": str(data_root),
        "data_prefix": {
            "img_path": str(dataset_cfg.image_path),
            "seg_map_path": str(dataset_cfg.mask_path),
        },
        "reduce_zero_label": bool(dataset_cfg.reduce_zero_label),
        "pipeline": [
            {"type": "LoadImageFromFile"},
            {
                "type": "Resize",
                "scale": tuple(int(value) for value in dataset_cfg.resize_scale),
                "keep_ratio": True,
            },
            {"type": "LoadAnnotations"},
            {"type": "PackSegInputs"},
        ],
    }
    if annotation_file is not None:
        dataset["ann_file"] = str(annotation_file)
    return dataset
