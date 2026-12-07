"""Memory-mapped activation and supervision datasets used for SAE training."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ActivationsAndAffinity(Dataset):
    """Load aligned patch activations and optional teacher affinities."""

    FILE_NAMES = {
        "activations": {"values": "features.dat", "metadata": "features.dat.meta"},
        "affinity": {"values": "affinity.dat", "metadata": "affinity.dat.meta"},
    }
    TORCH_DTYPES = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }

    def __init__(
        self,
        root: str | Path,
        split: str,
        load_affinity: bool = True,
        default_dtype: torch.dtype = torch.float32,
        spatial_supervision_fraction: float = 1.0,
        spatial_supervision_seed: int = 0,
    ) -> None:
        """Initialize a memory-mapped activation split.

        Args:
            root: Root directory containing one directory per split.
            split: Dataset split, such as ``train``, ``train_val``, or ``val``.
            load_affinity: Whether to load the aligned affinity cache.
            default_dtype: Fallback dtype for unrecognized metadata dtypes.
            spatial_supervision_fraction: Fraction of images that receive the
                spatial objective.
            spatial_supervision_seed: Seed used to select supervised images.
        """
        super().__init__()
        self.root = Path(root) / split
        self.load_affinity = load_affinity
        self.data_types = {
            "activations": default_dtype,
            "affinity": default_dtype,
        }

        self.activations_root_path = (
            self.root / self.FILE_NAMES["activations"]["values"]
        )
        self.affinity_root_path = self.root / self.FILE_NAMES["affinity"]["values"]

        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Activation manifest not found: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as manifest_file:
            self.manifest = json.load(manifest_file)
        self.feature_space = self.manifest.get("feature_space")
        self.feature_dim = self.manifest.get("feature_dim")
        if not isinstance(self.feature_space, str) or not self.feature_space:
            raise ValueError("Activation cache must define a non-empty feature_space")
        if not isinstance(self.feature_dim, int) or self.feature_dim <= 0:
            raise ValueError("Activation cache must define a positive feature_dim")
        if self.manifest.get("l2_normalized") is not False:
            raise ValueError("Activation cache features must not be L2-normalized")

        if not self.activations_root_path.exists():
            raise FileNotFoundError(
                "Activations files not found in the specified root directory."
            )

        shape, dtype = self.read_meta_data(
            self.root / self.FILE_NAMES["activations"]["metadata"]
        )
        if len(shape) != 3:
            raise ValueError(
                "Saved features must have shape [images, patches, feature_dim]"
            )
        if tuple(shape) != tuple(self.manifest["features_shape"]):
            raise ValueError("Feature metadata shape differs from the manifest")
        if shape[-1] != self.feature_dim:
            raise ValueError("Saved feature dimension differs from the manifest")
        if self.manifest.get("num_images") != shape[0]:
            raise ValueError("Saved image count differs from the manifest")
        self.data_types["activations"] = self.TORCH_DTYPES.get(dtype, default_dtype)
        self.activations = np.memmap(
            self.activations_root_path,
            dtype=dtype,
            mode="r",
            shape=shape,
        )

        if not 0.0 <= spatial_supervision_fraction <= 1.0:
            raise ValueError(
                "spatial_supervision_fraction must be between 0.0 and 1.0."
            )
        if spatial_supervision_fraction == 1.0:
            self.spatial_supervised_indices = None
        else:
            num_spatial = int(len(self.activations) * spatial_supervision_fraction)
            rng = np.random.default_rng(spatial_supervision_seed)
            selected = rng.choice(
                len(self.activations),
                size=num_spatial,
                replace=False,
            )
            self.spatial_supervised_indices = set(selected.tolist())

        self.keys = self.read_meta_data(self.root / "keys.json", keys=True)
        if len(self.keys) != len(self.activations):
            raise ValueError("Activation keys and features have different lengths")

        if self.load_affinity:
            if self.manifest.get("save_affinity") is not True:
                raise ValueError(
                    "Activation cache does not contain finalized affinities"
                )
            if not self.affinity_root_path.exists():
                raise FileNotFoundError(
                    "Affinity files not found in the specified root directory."
                )
            shape, dtype = self.read_meta_data(
                self.root / self.FILE_NAMES["affinity"]["metadata"]
            )
            if tuple(shape) != tuple(self.manifest["affinity_shape"]):
                raise ValueError("Affinity metadata shape differs from the manifest")
            if shape[0] != len(self.activations):
                raise ValueError("Affinity and feature caches have different lengths")
            if shape[1] != shape[2] or shape[1] != self.activations.shape[1]:
                raise ValueError("Affinity dimensions do not match the patch features")
            self.data_types["affinity"] = self.TORCH_DTYPES.get(dtype, default_dtype)
            self.affinity = np.memmap(
                self.affinity_root_path,
                dtype=dtype,
                mode="r",
                shape=shape,
            )

    def __len__(self) -> int:
        """Return the number of cached images."""
        return len(self.activations)

    @staticmethod
    def read_meta_data(metadata_path: str | Path, keys: bool = False):
        """Read cache metadata or image keys from a JSON file.

        Args:
            metadata_path: JSON metadata path.
            keys: Return the complete JSON value instead of ``(shape, dtype)``.

        Returns:
            The complete JSON value when ``keys`` is true, otherwise the saved
            tensor shape and NumPy dtype name.
        """
        with Path(metadata_path).open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        if keys:
            return metadata

        shape = tuple(metadata["shape"])
        dtype = metadata["dtype"]
        return shape, dtype

    def __getitem__(self, idx: int) -> dict:
        """Return one cached activation sample and its metadata.

        Args:
            idx: Image index in the selected split.

        Returns:
            A dictionary containing the activation, sample key, index,
            supervision flag, and optional affinity matrix.
        """
        activation = torch.tensor(
            self.activations[idx],
            dtype=self.data_types["activations"],
        )
        key = self.keys[idx]
        spatial_supervised = (
            self.spatial_supervised_indices is None
            or idx in self.spatial_supervised_indices
        )
        if self.load_affinity:
            affinity = torch.tensor(
                self.affinity[idx],
                dtype=self.data_types["affinity"],
            )
            return {
                "activation": activation,
                "affinity": affinity,
                "key": key,
                "index": idx,
                "spatial_supervised": spatial_supervised,
            }
        return {
            "activation": activation,
            "key": key,
            "index": idx,
            "spatial_supervised": spatial_supervised,
        }


@dataclass(frozen=True)
class SpatialSupervisionSampling:
    """Deterministic subset selection for the spatial objective."""

    fraction: float = 1.0
    seed: int = 0


class ActivationsAndLabels(ActivationsAndAffinity):
    """Load aligned patch activations and semantic patch labels."""

    LABEL_FILE_NAMES = {
        "values": "patch_labels.dat",
        "metadata": "patch_labels.dat.meta",
    }

    def __init__(
        self,
        root: str | Path,
        split: str,
        sampling: SpatialSupervisionSampling | None = None,
    ) -> None:
        """Initialize a semantic-label activation split.

        Args:
            root: Root directory containing one directory per split.
            split: Dataset split, such as ``train`` or ``val``.
            sampling: Optional deterministic spatial-supervision subset.
        """
        selection = sampling or SpatialSupervisionSampling()
        super().__init__(
            root=root,
            split=split,
            load_affinity=False,
            spatial_supervision_fraction=selection.fraction,
            spatial_supervision_seed=selection.seed,
        )
        if self.manifest.get("supervision_source") != "semantic_labels":
            raise ValueError(
                "Semantic cache manifest must set supervision_source=semantic_labels"
            )
        if self.manifest.get("save_patch_labels") is not True:
            raise ValueError("Activation cache does not contain finalized patch labels")

        labels_path = self.root / self.LABEL_FILE_NAMES["values"]
        if not labels_path.is_file():
            raise FileNotFoundError(f"Patch-label cache not found: {labels_path}")
        shape, dtype = self.read_meta_data(
            self.root / self.LABEL_FILE_NAMES["metadata"]
        )
        if len(shape) != 2:
            raise ValueError("Saved patch labels must have shape [images, patches]")
        if tuple(shape) != tuple(self.manifest["patch_labels_shape"]):
            raise ValueError("Patch-label metadata shape differs from the manifest")
        if shape[:2] != self.activations.shape[:2]:
            raise ValueError("Patch labels and features must be patch-aligned")
        if not np.issubdtype(np.dtype(dtype), np.signedinteger):
            raise ValueError("Patch labels must use a signed integer dtype")
        self.patch_labels = np.memmap(
            labels_path,
            dtype=dtype,
            mode="r",
            shape=shape,
        )

    def __getitem__(self, idx: int) -> dict:
        """Return one activation sample and its semantic patch labels."""
        sample = super().__getitem__(idx)
        sample["patch_labels"] = torch.tensor(
            self.patch_labels[idx],
            dtype=torch.long,
        )
        return sample


def collate_fn(batch: list[dict]) -> dict:
    """Collate activation-cache samples into a training batch.

    Args:
        batch: Samples returned by an activation-cache dataset.

    Returns:
        Batched activations, exactly one optional supervision tensor, keys,
        indices, and spatial supervision flags.
    """
    activations = torch.stack([item["activation"] for item in batch])
    keys = [item["key"] for item in batch]
    indices = torch.tensor([item["index"] for item in batch])
    spatial_supervised = torch.tensor(
        [item["spatial_supervised"] for item in batch],
        dtype=torch.bool,
    )
    collated = {
        "activation": activations,
        "key": keys,
        "index": indices,
        "spatial_supervised": spatial_supervised,
    }
    optional_fields = ("affinity", "patch_labels")
    present_fields = [field for field in optional_fields if field in batch[0]]
    if len(present_fields) > 1:
        raise ValueError("A cache batch cannot contain multiple supervision sources")
    for field in optional_fields:
        if any((field in item) != (field in batch[0]) for item in batch):
            raise ValueError(f"Inconsistent {field} presence within cache batch")
    if present_fields:
        field = present_fields[0]
        collated[field] = torch.stack([item[field] for item in batch])
    return collated
