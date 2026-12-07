"""Cache CLIP patch features and unified semantic labels from relabeled MSeg.

Usage:
    python scripts/training/save_mseg_activations.py \
        data=mseg_relabeled \
        data.root_path=/path/to/mseg-parent \
        activation_extraction.cache_dir=/path/to/cache

The official ``mseg-api`` checkout must be on ``PYTHONPATH``. The unified
taxonomy is defined by ``data.taxonomy_datasets``, while only ``data.datasets``
contribute images. The script applies MSeg's ``TaxonomyConverter`` before any
spatial transform. It does not download or rewrite source datasets.
"""

from collections import Counter
import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from spatial_sae.data.mseg import (
    JointMsegTransform,
    MsegRelabeledDataset,
    create_unified_label_mapper,
    official_mseg_split_list,
    read_mseg_split,
    validate_dataset_selection,
)
from spatial_sae.models import ImageEncoder


LOGGER = logging.getLogger(__name__)


class SemanticCacheStatistics:
    """Accumulate patch-label and pair-target diagnostics without pair matrices."""

    def __init__(self, patches_per_image: int) -> None:
        self.patches_per_image = patches_per_image
        self.image_count = 0
        self.valid_patch_count = 0
        self.label_count = 0
        self.positive_pair_count = 0
        self.negative_pair_count = 0
        self.ignored_pair_count = 0
        self.valid_anchor_count = 0
        self.anchors_with_both_count = 0
        self.class_patch_counts: Counter[int] = Counter()
        self.source_image_counts: Counter[str] = Counter()

    def update(self, labels: torch.Tensor, sources: list[str]) -> None:
        """Add one CPU batch of patch labels and source dataset names."""
        if labels.ndim != 2 or labels.shape[1] != self.patches_per_image:
            raise ValueError("Unexpected semantic patch-label shape")
        if labels.shape[0] != len(sources):
            raise ValueError("Patch-label batch size differs from source names")

        total_pairs = self.patches_per_image * (self.patches_per_image - 1)
        self.image_count += labels.shape[0]
        self.source_image_counts.update(sources)
        for image_labels in labels:
            valid_labels = image_labels[image_labels >= 0]
            valid_count = int(valid_labels.numel())
            self.valid_patch_count += valid_count
            self.valid_anchor_count += valid_count
            if valid_count == 0:
                self.ignored_pair_count += total_pairs
                continue

            classes, counts = torch.unique(valid_labels, return_counts=True)
            class_counts = [int(count) for count in counts]
            self.label_count += len(classes)
            self.class_patch_counts.update(
                {
                    int(label): count
                    for label, count in zip(classes.tolist(), class_counts)
                }
            )
            positive_pairs = sum(count * (count - 1) for count in class_counts)
            valid_pairs = valid_count * (valid_count - 1)
            self.positive_pair_count += positive_pairs
            self.negative_pair_count += valid_pairs - positive_pairs
            self.ignored_pair_count += total_pairs - valid_pairs
            self.anchors_with_both_count += sum(
                count for count in class_counts if count > 1 and valid_count > count
            )

    def as_dict(self) -> dict[str, object]:
        """Return JSON-serializable aggregate diagnostics."""
        total_patches = self.image_count * self.patches_per_image
        total_pairs = total_patches * (self.patches_per_image - 1)
        class_total = sum(self.class_patch_counts.values())
        return {
            "num_images": self.image_count,
            "num_patches": total_patches,
            "valid_patch_fraction": self.valid_patch_count / total_patches,
            "ambiguous_patch_fraction": 1 - self.valid_patch_count / total_patches,
            "positive_pair_fraction": self.positive_pair_count / total_pairs,
            "negative_pair_fraction": self.negative_pair_count / total_pairs,
            "ignored_pair_fraction": self.ignored_pair_count / total_pairs,
            "anchors_with_both_targets_fraction": (
                self.anchors_with_both_count / self.valid_anchor_count
                if self.valid_anchor_count
                else 0.0
            ),
            "mean_labels_per_image": self.label_count / self.image_count,
            "source_image_counts": dict(sorted(self.source_image_counts.items())),
            "class_patch_counts": {
                str(label): count
                for label, count in sorted(self.class_patch_counts.items())
            },
            "class_patch_fractions": {
                str(label): count / class_total
                for label, count in sorted(self.class_patch_counts.items())
            },
        }


class MsegFeatureExtractor:
    """Write one MSeg split as aligned feature and patch-label memmaps."""

    def __init__(
        self,
        config: DictConfig,
        encoder: ImageEncoder,
        dataloader: DataLoader,
    ) -> None:
        self.config = config
        self.encoder = encoder
        self.dataloader = dataloader

    @torch.inference_mode()
    def save(self, split: str, output_dir: Path) -> dict[str, object]:
        """Extract and save one configured MSeg split."""
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)

        image_size = int(self.config.data.preprocessing.image_size)
        patch_size = int(self.config.data.preprocessing.patch_size)
        grid_size = image_size // patch_size
        patches_per_image = grid_size * grid_size
        feature_dim = int(self.encoder.model.visual_projection.out_features)
        image_count = len(self.dataloader.dataset)
        features_shape = (image_count, patches_per_image, feature_dim)
        labels_shape = (image_count, patches_per_image)

        features_path = output_dir / "features.dat"
        labels_path = output_dir / "patch_labels.dat"
        features = np.memmap(
            features_path,
            dtype=np.float16,
            mode="w+",
            shape=features_shape,
        )
        labels = np.memmap(
            labels_path,
            dtype=np.int16,
            mode="w+",
            shape=labels_shape,
        )
        write_memmap_metadata(features_path, features_shape, np.float16)
        write_memmap_metadata(labels_path, labels_shape, np.int16)

        keys = []
        saved_count = 0
        statistics = SemanticCacheStatistics(patches_per_image)
        for batch in tqdm(self.dataloader, desc=f"Processing {split}", unit="batch"):
            batch_labels = batch["patch_labels"]
            pixel_values = self.encoder.processor(
                images=batch["image"],
                return_tensors="pt",
                do_resize=False,
                do_center_crop=False,
                do_rescale=False,
            )["pixel_values"].to(self.config.device)
            batch_features = self.encoder.get_features(pixel_values)
            validate_batch(batch_features, batch_labels, patches_per_image)

            end = saved_count + batch_features.shape[0]
            if end > image_count:
                raise ValueError("MSeg dataloader produced too many samples")
            features[saved_count:end] = (
                batch_features.detach().cpu().to(torch.float16).numpy()
            )
            labels[saved_count:end] = batch_labels.to(torch.int16).numpy()
            keys.extend(batch["key"])
            statistics.update(batch_labels, batch["dataset_name"])
            saved_count = end

        if saved_count != image_count:
            raise ValueError(f"Saved {saved_count} samples, expected {image_count}")
        features.flush()
        labels.flush()
        write_json(output_dir / "keys.json", keys)
        write_json(output_dir / "statistics.json", statistics.as_dict())
        manifest = build_manifest(
            self.config,
            split,
            {
                "num_images": image_count,
                "feature_dim": feature_dim,
                "features_shape": list(features_shape),
                "patch_labels_shape": list(labels_shape),
                "patch_grid": [grid_size, grid_size],
            },
        )
        write_json(output_dir / "manifest.json", manifest)
        return manifest


def selected_splits(selection: str) -> tuple[str, ...]:
    """Expand the configured extraction split."""
    if selection == "all":
        return ("train", "val")
    if selection in {"train", "val"}:
        return (selection,)
    raise ValueError("data.split must be 'train', 'val', or 'all'")


def build_mseg_dataset(cfg: DictConfig, split: str) -> MsegRelabeledDataset:
    """Build the combined natural-frequency MSeg dataset for one split."""
    taxonomy_dataset_names = [
        str(dataset_name) for dataset_name in cfg.data.taxonomy_datasets
    ]
    active_dataset_names = [str(source.name) for source in cfg.data.datasets]
    validate_dataset_selection(taxonomy_dataset_names, active_dataset_names)
    label_mapper = create_unified_label_mapper(taxonomy_dataset_names)
    samples = []
    for source in cfg.data.datasets:
        dataset_root = Path(cfg.data.root_path) / str(source.relative_root)
        samples.extend(
            read_mseg_split(
                dataset_root,
                official_mseg_split_list(str(source.name), split),
                str(source.name),
            )
        )
    transform = JointMsegTransform(
        image_size=int(cfg.data.preprocessing.image_size),
        patch_size=int(cfg.data.preprocessing.patch_size),
        majority_fraction=float(cfg.data.preprocessing.patch_occupancy_threshold),
    )
    return MsegRelabeledDataset(samples, label_mapper, transform)


def validate_batch(
    features: torch.Tensor,
    labels: torch.Tensor,
    patches_per_image: int,
) -> None:
    """Validate alignment and fixed CLIP dimensions for one extracted batch."""
    if features.ndim != 3 or labels.ndim != 2:
        raise ValueError("Expected features [B, P, D] and labels [B, P]")
    if features.shape[:2] != labels.shape:
        raise ValueError("CLIP features and semantic labels are not patch-aligned")
    if features.shape[1] != patches_per_image:
        raise ValueError("CLIP output does not match the configured patch grid")
    if features.shape[2] != 512:
        raise ValueError("CLIP post-projection feature dimension must be 512")


def build_manifest(
    cfg: DictConfig,
    split: str,
    shapes: dict[str, object],
) -> dict[str, object]:
    """Describe the exact semantic cache inputs and tensor layout."""
    datasets = [str(source.name) for source in cfg.data.datasets]
    dataset_roots = {
        str(source.name): str(Path(cfg.data.root_path) / str(source.relative_root))
        for source in cfg.data.datasets
    }
    preprocessing = OmegaConf.to_container(cfg.data.preprocessing, resolve=True)
    return {
        "split": split,
        "supervision_source": "semantic_labels",
        "taxonomy_datasets": [
            str(dataset_name) for dataset_name in cfg.data.taxonomy_datasets
        ],
        "datasets": datasets,
        "dataset_roots": dataset_roots,
        "taxonomy": "mseg_unified",
        "mseg_ignore_index": int(cfg.data.preprocessing.mseg_ignore_index),
        "ignore_index": int(cfg.data.preprocessing.patch_ignore_index),
        "patch_occupancy_threshold": float(
            cfg.data.preprocessing.patch_occupancy_threshold
        ),
        "preprocessing": preprocessing,
        "student_model": cfg.image_encoder.model_name,
        "student_revision": "main",
        "feature_space": "clip_post_projection",
        "l2_normalized": False,
        "save_affinity": False,
        "save_patch_labels": True,
        "features_file": "features.dat",
        "patch_labels_file": "patch_labels.dat",
        "keys_file": "keys.json",
        "dtype": "float16",
        "patch_labels_dtype": "int16",
        **shapes,
    }


def write_memmap_metadata(
    data_path: Path,
    shape: tuple[int, ...],
    dtype: type[np.generic],
) -> None:
    """Write shape and dtype metadata for one raw memmap."""
    write_json(
        Path(f"{data_path}.meta"),
        {"shape": list(shape), "dtype": np.dtype(dtype).name},
    )


def write_json(path: Path, value: object) -> None:
    """Write a JSON artifact with stable human-readable formatting."""
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2)


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    """Extract the configured train and/or validation MSeg caches."""
    logging.basicConfig(
        level=getattr(logging, cfg.logging.log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cache_dir = cfg.activation_extraction.cache_dir
    if not cache_dir:
        raise ValueError("activation_extraction.cache_dir is required")
    if cfg.data.name != "mseg_relabeled":
        raise ValueError("save_mseg_activations.py requires data=mseg_relabeled")

    LOGGER.info("Loading student model: %s", cfg.image_encoder.model_name)
    encoder = ImageEncoder(model_name=cfg.image_encoder.model_name)
    for split in selected_splits(str(cfg.data.split)):
        dataset = build_mseg_dataset(cfg, split)
        dataloader = DataLoader(
            dataset,
            batch_size=int(cfg.data.batch_size),
            num_workers=int(cfg.data.num_workers),
            shuffle=False,
        )
        output_dir = Path(cache_dir) / split
        extractor = MsegFeatureExtractor(cfg, encoder, dataloader)
        extractor.save(split, output_dir)
        LOGGER.info("Saved %s cache to %s", split, output_dir)


if __name__ == "__main__":
    main()
