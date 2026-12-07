"""Aligned CLIP-activation and DINOv3-patch data for Patch-MonoLoss."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from spatial_sae.data import ActivationsAndAffinity, collate_fn
from spatial_sae.utils.utils import safe_path_name


DINO_FEATURE_FILE = "patch_features.dat"
DINO_METADATA_FILE = "patch_features.dat.meta"


def default_dino_cache_root(
    saving_dump_root: str | Path,
    model_name: str,
) -> Path:
    """Return the standard CC3M DINO cache root for one model.

    Args:
        saving_dump_root: Shared scratch root used by activation extraction.
        model_name: Hugging Face DINO model id.

    Returns:
        Directory containing one subdirectory per CC3M split.
    """
    return (
        Path(saving_dump_root)
        / "patch_monoloss"
        / "dino_patch_embeddings"
        / "cc3m"
        / safe_path_name(model_name)
    )


class PatchMonoLossDataset(ActivationsAndAffinity):
    """Pair existing CLIP patch activations with cached DINOv3 patch vectors.

    Alignment is checked by image key, image count, patch count, and image
    preprocessing. A mismatch fails before training rather than silently
    pairing unrelated patches.

    Args:
        activation_root: Existing CLIP activation-cache root.
        dino_root: DINO patch-cache root containing split subdirectories.
        split: ``"train"`` or ``"val"``.
        expected_dino_model: Model id required in the DINO cache manifest.
    """

    def __init__(
        self,
        activation_root: str | Path,
        dino_root: str | Path,
        split: str,
        expected_dino_model: str,
    ) -> None:
        super().__init__(
            root=activation_root,
            split=split,
            load_affinity=False,
        )

        self.dino_split_root = Path(dino_root) / split
        manifest_path = self.dino_split_root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"DINO patch manifest not found: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            self.dino_manifest = json.load(manifest_file)

        if self.dino_manifest.get("model_name") != expected_dino_model:
            raise ValueError("DINO cache model does not match the training config")
        if self.dino_manifest.get("l2_normalized") is not True:
            raise ValueError("DINO patch cache must contain L2-normalized vectors")
        if self.dino_manifest.get("preprocessing") != self.manifest.get(
            "preprocessing"
        ):
            raise ValueError("CLIP and DINO caches use different image preprocessing")

        metadata_path = self.dino_split_root / DINO_METADATA_FILE
        shape, dtype = self.read_meta_data(metadata_path)
        if tuple(shape) != tuple(self.dino_manifest.get("features_shape", [])):
            raise ValueError("DINO feature metadata differs from its manifest")
        if shape[0] != len(self.activations):
            raise ValueError("CLIP and DINO caches have different image counts")
        if shape[1] != self.activations.shape[1]:
            raise ValueError("CLIP and DINO caches have different patch counts")
        if shape[2] != self.dino_manifest.get("feature_dim"):
            raise ValueError("DINO feature width differs from its manifest")

        dino_keys_path = self.dino_split_root / "keys.json"
        with dino_keys_path.open("r", encoding="utf-8") as keys_file:
            dino_keys = json.load(keys_file)
        if dino_keys != self.keys:
            raise ValueError("CLIP and DINO cache image keys are not in the same order")

        feature_path = self.dino_split_root / DINO_FEATURE_FILE
        if not feature_path.is_file():
            raise FileNotFoundError(f"DINO patch features not found: {feature_path}")
        self.dino_dtype = self.TORCH_DTYPES.get(dtype)
        if self.dino_dtype is None:
            raise ValueError(f"Unsupported DINO cache dtype: {dtype}")
        self.dino_features = np.memmap(
            feature_path,
            dtype=dtype,
            mode="r",
            shape=shape,
        )

    def __getitem__(self, index: int) -> dict:
        """Return one aligned CLIP/DINO patch sample."""
        sample = super().__getitem__(index)
        sample["dino_patch_embedding"] = torch.tensor(
            self.dino_features[index],
            dtype=self.dino_dtype,
        )
        return sample


def patch_monoloss_collate(batch: list[dict]) -> dict:
    """Stack Patch-MonoLoss samples while reusing the standard collator."""
    collated = collate_fn(batch)
    collated["dino_patch_embedding"] = torch.stack(
        [sample["dino_patch_embedding"] for sample in batch]
    )
    return collated
