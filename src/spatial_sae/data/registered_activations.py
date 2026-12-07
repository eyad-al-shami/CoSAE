"""Load saved patch features and optional teacher affinities.

Schema-v2 caches keep student features and teacher affinities in independent
artifact roots. Their manifests provide the contract used to join them safely.
Existing combined caches continue to use data.activations, unchanged.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Dataset

from spatial_sae.utils.artifact_utils import (
    SHARED_PREPROCESSING_SCHEMA_VERSION,
    SHARED_RESIZE_ANTIALIAS,
    SHARED_RESIZE_INTERPOLATION,
    canonical_sha256,
    ordered_keys_sha256,
)

SCHEMA_VERSION = 2
ALIGNMENT_FIELDS = (
    "dataset",
    "split",
    "shard_fingerprint",
    "num_images",
    "ordered_keys_sha256",
    "shared_preprocessing",
    "patch_grid",
    "token_order",
)


def compute_ordered_keys_sha256(keys: Iterable[str]) -> str:
    """Hash an ordered sequence of UTF-8 sample keys unambiguously."""
    key_list = list(keys)
    if any(not isinstance(key, str) for key in key_list):
        raise ValueError("Every sample key must be a string")
    return ordered_keys_sha256(key_list)


def compute_alignment_hash(manifest: Mapping[str, Any]) -> str:
    """Hash the manifest fields that must agree when joining artifacts."""

    missing = [field for field in ALIGNMENT_FIELDS if field not in manifest]
    if missing:
        raise ValueError(f"Manifest is missing alignment fields: {missing}")
    contract = {field: manifest[field] for field in ALIGNMENT_FIELDS}
    return canonical_sha256(contract)


def _require_manifest_fields(
    manifest: Mapping[str, Any], expected: Mapping[str, Any], label: str
) -> None:
    """Reject manifest metadata that disagrees with the selected representation."""
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(
                f"{label} manifest {field} does not match the configured model"
            )


def load_registered_training_split(
    cache_root: Path, split: str, cfg: DictConfig
) -> ActivationsAndAffinity:
    """Join a registered VLM cache for the current plain/spatial SAE trainer.

    Validates the configured model against artifact contracts. Plain training
    needs only features; spatial training also requires matching affinities.
    The returned dataset exposes the same samples and provenance fields as
    the existing combined-cache reader, without modifying files on disk.
    """
    from spatial_sae.data.artifacts import (
        resolve_artifact_paths,
        resolve_feature_artifact_path,
    )
    from spatial_sae.models.model_registry import load_model_registry

    registry = load_model_registry(cfg.model_registry_path)
    student = registry.validate_student(
        str(cfg.image_encoder.registry_key), int(cfg.data.preprocessing.image_size)
    )
    dataset = ActivationsAndAffinity(
        split=split,
        feature_root=cache_root,
        affinity_root=OmegaConf.select(cfg, "activation_extraction.affinity_cache_dir"),
        load_affinity=bool(cfg.sae.use_spatial_loss),
        spatial_supervision_fraction=cfg.sae_training.spatial_supervision_fraction,
        spatial_supervision_seed=cfg.seed,
    )
    expected_features = resolve_feature_artifact_path(
        student=student,
        artifact_root=cache_root,
        geometry=str(cfg.data.preprocessing.geometry),
        feature_root=cache_root,
    )
    if dataset.feature_manifest["artifact_contract"] != expected_features.contract:
        raise ValueError(
            "Feature artifact does not match the configured VLM representation"
        )
    _require_manifest_fields(
        dataset.feature_manifest,
        {
            "model_id": student.model_id,
            "revision": student.revision,
            "feature_space": student.feature_space,
            "feature_dim": student.feature_dim,
            "patch_grid": list(student.grid_size),
            "token_order": student.token_order,
            "model_normalization": student.normalization,
        },
        "Feature",
    )
    _require_manifest_fields(
        dataset.feature_manifest["shared_preprocessing"],
        {
            "input_height": student.input_size,
            "input_width": student.input_size,
            "geometry": str(cfg.data.preprocessing.geometry),
        },
        "Feature preprocessing",
    )
    dataset.manifest = dict(dataset.feature_manifest, student_model=student.model_id)
    if dataset.load_affinity:
        pair = registry.validate_pair(
            student.key,
            str(cfg.teacher_model.registry_key),
            str(cfg.activation_extraction.affinity_signal),
            student.input_size,
        )
        expected = resolve_artifact_paths(
            pair=pair,
            artifact_root=cache_root,
            geometry=str(cfg.data.preprocessing.geometry),
        )
        if dataset.affinity_manifest["artifact_contract"] != expected.affinity_contract:
            raise ValueError("Affinity artifact does not match the configured teacher")
        _require_manifest_fields(
            dataset.affinity_manifest,
            {
                "model_id": pair.teacher.model_id,
                "revision": pair.teacher.revision,
                "teacher_signal": pair.affinity_signal,
                "affinity_threshold": None,
            },
            "Affinity",
        )
        dataset.manifest.update(
            teacher_model=pair.teacher.model_id,
            teacher_revision=pair.teacher.revision,
            affinity_source=pair.affinity_signal,
            affinity_threshold=None,
        )
    return dataset


class ActivationsAndAffinity(Dataset):
    """Strict schema-v2 reader; pair separately saved, aligned VLM artifacts."""

    TORCH_DTYPES = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
    }

    def __init__(
        self,
        split: str | None = None,
        load_affinity: bool = True,
        default_dtype: torch.dtype = torch.float32,
        spatial_supervision_fraction: float = 1.0,
        spatial_supervision_seed: int = 0,
        *,
        feature_root: str | Path | None = None,
        affinity_root: str | Path | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(split, str) or not split:
            raise ValueError("split must be a non-empty string")
        if feature_root is None:
            raise ValueError("feature_root is required")
        if feature_root is not None and load_affinity and affinity_root is None:
            raise ValueError("affinity_root is required when load_affinity is true")
        if not 0.0 <= spatial_supervision_fraction <= 1.0:
            raise ValueError(
                "spatial_supervision_fraction must be between 0.0 and 1.0."
            )

        self.load_affinity = bool(load_affinity)
        self.data_types = {
            "activations": default_dtype,
            "affinity": default_dtype,
        }
        self.feature_root = Path(feature_root) / split
        self.affinity_root = (
            Path(affinity_root) / split if affinity_root is not None else None
        )
        self.root = self.feature_root
        self._load_separate(split)

        if spatial_supervision_fraction == 1.0:
            self.spatial_supervised_indices = None
        else:
            num_spatial = int(len(self.activations) * spatial_supervision_fraction)
            rng = np.random.default_rng(spatial_supervision_seed)
            selected = rng.choice(
                len(self.activations), size=num_spatial, replace=False
            )
            self.spatial_supervised_indices = set(selected.tolist())

    def _load_separate(self, split: str) -> None:
        self.feature_manifest = self._read_manifest(self.feature_root)
        self._validate_common_manifest(
            self.feature_manifest, "features", split, "Feature"
        )
        self._validate_feature_manifest(self.feature_manifest)
        self.keys = self._read_and_validate_keys(
            self.feature_root, self.feature_manifest, "Feature"
        )
        self.activations, activation_dtype = self._open_v2_memmap(
            self.feature_root, self.feature_manifest, "Feature"
        )
        self.data_types["activations"] = self._torch_dtype(activation_dtype, "Feature")

        feature_shape = tuple(self.activations.shape)
        if feature_shape[0] != self.feature_manifest["num_images"]:
            raise ValueError("Feature image count differs from the manifest")
        if feature_shape[1] != math.prod(self.feature_manifest["patch_grid"]):
            raise ValueError("Feature patch count differs from patch_grid")
        if feature_shape[2] != self.feature_manifest["feature_dim"]:
            raise ValueError("Saved feature dimension differs from the manifest")
        if len(self.keys) != feature_shape[0]:
            raise ValueError("Feature keys and features have different lengths")

        self.feature_space = self.feature_manifest["feature_space"]
        self.feature_dim = self.feature_manifest["feature_dim"]
        self.manifest = self.feature_manifest
        self.activations_root_path = (
            self.feature_root / self.feature_manifest["storage"]["file"]
        )

        self.affinity_manifest = None
        self.affinity_rootpath = None
        if not self.load_affinity:
            return
        if self.affinity_root is None:
            raise ValueError("affinity_root is required when load_affinity is true")

        self.affinity_manifest = self._read_manifest(self.affinity_root)
        self._validate_common_manifest(
            self.affinity_manifest, "affinity", split, "Affinity"
        )
        self._validate_affinity_manifest(self.affinity_manifest)
        affinity_keys = self._read_and_validate_keys(
            self.affinity_root, self.affinity_manifest, "Affinity"
        )
        self._validate_artifact_alignment(self.feature_manifest, self.affinity_manifest)
        if affinity_keys != self.keys:
            raise ValueError("Feature and affinity ordered sample keys differ")

        self.affinity, affinity_dtype = self._open_v2_memmap(
            self.affinity_root, self.affinity_manifest, "Affinity"
        )
        self.data_types["affinity"] = self._torch_dtype(affinity_dtype, "Affinity")
        affinity_shape = tuple(self.affinity.shape)
        if affinity_shape[0] != feature_shape[0]:
            raise ValueError("Affinity and feature caches have different lengths")
        if affinity_shape[1] != affinity_shape[2]:
            raise ValueError("Affinity must be square per image")
        if affinity_shape[1] != feature_shape[1]:
            raise ValueError("Affinity dimensions do not match the patch features")
        if affinity_shape[1] != math.prod(self.affinity_manifest["patch_grid"]):
            raise ValueError("Affinity patch count differs from patch_grid")
        self.affinity_rootpath = (
            self.affinity_root / self.affinity_manifest["storage"]["file"]
        )

    @classmethod
    def _validate_common_manifest(
        cls,
        manifest: Mapping[str, Any],
        artifact_type: str,
        requested_split: str,
        label: str,
    ) -> None:
        required = {
            "schema_version",
            "status",
            "artifact_type",
            "artifact_id",
            "artifact_contract",
            "artifact_contract_hash",
            "source_shards",
            *ALIGNMENT_FIELDS,
            "alignment_hash",
            "storage",
        }
        missing = sorted(required.difference(manifest))
        if missing:
            raise ValueError(f"{label} manifest is missing required fields: {missing}")
        if manifest["schema_version"] != SCHEMA_VERSION:
            raise ValueError(
                f"{label} manifest schema_version must be {SCHEMA_VERSION}"
            )
        if manifest["status"] != "complete":
            raise ValueError(f"{label} artifact is not complete")
        if manifest["artifact_type"] != artifact_type:
            raise ValueError(
                f"{label} manifest artifact_type must be {artifact_type!r}"
            )
        if not isinstance(manifest["artifact_id"], str) or not manifest["artifact_id"]:
            raise ValueError(f"{label} artifact_id must be a non-empty string")
        if not isinstance(manifest["artifact_contract"], Mapping):
            raise ValueError(f"{label} artifact_contract must be an object")
        cls._validate_sha256(
            manifest["artifact_contract_hash"], "artifact_contract_hash", label
        )
        if manifest["artifact_contract_hash"] != canonical_sha256(
            manifest["artifact_contract"]
        ):
            raise ValueError(f"{label} artifact_contract_hash is invalid")
        if manifest["split"] != requested_split:
            raise ValueError(f"{label} manifest split does not match request")
        if not isinstance(manifest["dataset"], str) or not manifest["dataset"]:
            raise ValueError(f"{label} manifest dataset must be a non-empty string")
        source_shards = manifest["source_shards"]
        if not isinstance(source_shards, list) or not source_shards:
            raise ValueError(f"{label} source_shards must be a non-empty list")
        for record in source_shards:
            if not isinstance(record, Mapping):
                raise ValueError(f"{label} source shard records must be objects")
            if not isinstance(record.get("path"), str) or not record["path"]:
                raise ValueError(f"{label} source shard path must be non-empty")
            if not cls._is_positive_int(record.get("size")):
                raise ValueError(f"{label} source shard size must be positive")
            mtime_ns = record.get("mtime_ns")
            if (
                isinstance(mtime_ns, bool)
                or not isinstance(mtime_ns, int)
                or mtime_ns < 0
            ):
                raise ValueError(
                    f"{label} source shard mtime_ns must be a non-negative integer"
                )
        cls._validate_sha256(manifest["shard_fingerprint"], "shard_fingerprint", label)
        if manifest["shard_fingerprint"] != canonical_sha256(source_shards):
            raise ValueError(f"{label} shard_fingerprint is invalid")
        cls._validate_sha256(
            manifest["ordered_keys_sha256"], "ordered_keys_sha256", label
        )
        cls._validate_sha256(manifest["alignment_hash"], "alignment_hash", label)
        if not cls._is_positive_int(manifest["num_images"]):
            raise ValueError(f"{label} manifest num_images must be a positive integer")

        preprocessing = manifest["shared_preprocessing"]
        if not isinstance(preprocessing, Mapping):
            raise ValueError(f"{label} shared_preprocessing must be an object")
        expected_preprocessing = {
            "schema_version",
            "geometry",
            "interpolation",
            "antialias",
            "input_height",
            "input_width",
            "range",
            "shared_resized_raster",
        }
        missing_preprocessing = sorted(expected_preprocessing.difference(preprocessing))
        if missing_preprocessing:
            raise ValueError(
                f"{label} shared_preprocessing is missing fields: "
                f"{missing_preprocessing}"
            )
        if (
            not isinstance(preprocessing["geometry"], str)
            or not preprocessing["geometry"]
        ):
            raise ValueError(f"{label} preprocessing geometry must be non-empty")
        if preprocessing["schema_version"] != SHARED_PREPROCESSING_SCHEMA_VERSION:
            raise ValueError(f"{label} preprocessing schema version is unsupported")
        if preprocessing["interpolation"] != SHARED_RESIZE_INTERPOLATION:
            raise ValueError(f"{label} preprocessing interpolation must be bicubic")
        if preprocessing["antialias"] is not SHARED_RESIZE_ANTIALIAS:
            raise ValueError(f"{label} preprocessing antialias must be true")
        if preprocessing["shared_resized_raster"] is not True:
            raise ValueError(
                f"{label} preprocessing must use one shared resized raster"
            )
        if not cls._is_positive_int(
            preprocessing["input_height"]
        ) or not cls._is_positive_int(preprocessing["input_width"]):
            raise ValueError(f"{label} preprocessing dimensions must be positive")
        if preprocessing["range"] != [0, 1]:
            raise ValueError(f"{label} shared raster range must be [0, 1]")

        patch_grid = manifest["patch_grid"]
        if (
            not isinstance(patch_grid, list)
            or len(patch_grid) != 2
            or not all(cls._is_positive_int(value) for value in patch_grid)
        ):
            raise ValueError(f"{label} patch_grid must contain two positive integers")
        if not isinstance(manifest["token_order"], str) or not manifest["token_order"]:
            raise ValueError(f"{label} token_order must be a non-empty string")
        if not isinstance(manifest["storage"], Mapping):
            raise ValueError(f"{label} storage must be an object")

        if manifest["alignment_hash"] != compute_alignment_hash(manifest):
            raise ValueError(f"{label} manifest alignment_hash is invalid")

    @classmethod
    def _validate_feature_manifest(cls, manifest: Mapping[str, Any]) -> None:
        required = {
            "student_key",
            "model_id",
            "revision",
            "adapter",
            "feature_space",
            "feature_dim",
            "l2_normalized",
            "model_normalization",
        }
        missing = sorted(required.difference(manifest))
        if missing:
            raise ValueError(f"Feature manifest is missing required fields: {missing}")
        for field in (
            "student_key",
            "model_id",
            "revision",
            "adapter",
            "feature_space",
        ):
            if not isinstance(manifest[field], str) or not manifest[field]:
                raise ValueError(f"Feature manifest {field} must be a non-empty string")
        if not cls._is_positive_int(manifest["feature_dim"]):
            raise ValueError("Feature manifest feature_dim must be a positive integer")
        if manifest["l2_normalized"] is not False:
            raise ValueError("Feature artifact must contain non-L2-normalized features")

    @classmethod
    def _validate_affinity_manifest(cls, manifest: Mapping[str, Any]) -> None:
        required = {
            "teacher_key",
            "model_id",
            "revision",
            "family",
            "adapter",
            "teacher_signal",
            "affinity_threshold",
            "model_normalization",
            "symmetric",
        }
        missing = sorted(required.difference(manifest))
        if missing:
            raise ValueError(f"Affinity manifest is missing required fields: {missing}")
        for field in (
            "teacher_key",
            "model_id",
            "revision",
            "family",
            "adapter",
            "teacher_signal",
        ):
            if not isinstance(manifest[field], str) or not manifest[field]:
                raise ValueError(
                    f"Affinity manifest {field} must be a non-empty string"
                )
        if manifest["affinity_threshold"] is not None:
            raise ValueError("Schema-v2 affinity artifacts must store raw affinities")
        if manifest["symmetric"] is not True:
            raise ValueError("Affinity manifest must declare symmetric=true")

    @staticmethod
    def _validate_artifact_alignment(
        feature_manifest: Mapping[str, Any],
        affinity_manifest: Mapping[str, Any],
    ) -> None:
        for field in (*ALIGNMENT_FIELDS, "alignment_hash"):
            if feature_manifest[field] != affinity_manifest[field]:
                raise ValueError(
                    f"Feature and affinity manifests differ for alignment field {field}"
                )

    @classmethod
    def _read_and_validate_keys(
        cls,
        split_root: Path,
        manifest: Mapping[str, Any],
        label: str,
    ) -> list[str]:
        keys_path = cls._resolve_artifact_file(
            split_root, manifest.get("keys_file", "keys.json"), label
        )
        if not keys_path.is_file():
            raise FileNotFoundError(f"{label} keys not found: {keys_path}")
        with keys_path.open("r", encoding="utf-8") as keys_file:
            keys = json.load(keys_file)
        if not isinstance(keys, list):
            raise ValueError(f"{label} keys must be a JSON list")
        if len(keys) != manifest["num_images"]:
            raise ValueError(f"{label} key count differs from the manifest")
        if compute_ordered_keys_sha256(keys) != manifest["ordered_keys_sha256"]:
            raise ValueError(f"{label} ordered sample-key SHA-256 mismatch")
        return keys

    @classmethod
    def _open_v2_memmap(
        cls,
        split_root: Path,
        manifest: Mapping[str, Any],
        label: str,
    ) -> tuple[np.memmap, str]:
        storage = manifest["storage"]
        required = {"file", "shape", "dtype", "nbytes"}
        missing = sorted(required.difference(storage))
        if missing:
            raise ValueError(f"{label} storage is missing required fields: {missing}")

        data_path = cls._resolve_artifact_file(split_root, storage["file"], label)
        metadata_path = Path(f"{data_path}.meta")
        if not data_path.is_file():
            raise FileNotFoundError(f"{label} memmap not found: {data_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"{label} memmap metadata not found: {metadata_path}"
            )

        shape = cls._validate_shape(storage["shape"], label)
        try:
            dtype = np.dtype(storage["dtype"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} storage dtype is invalid") from error
        expected_nbytes = math.prod(shape) * dtype.itemsize
        if not cls._is_positive_int(storage["nbytes"]):
            raise ValueError(f"{label} storage nbytes must be a positive integer")
        if storage["nbytes"] != expected_nbytes:
            raise ValueError(f"{label} storage nbytes differs from shape and dtype")

        metadata = cls._read_json_object(metadata_path, f"{label} memmap metadata")
        metadata_shape = cls._validate_shape(metadata.get("shape"), label)
        try:
            metadata_dtype = np.dtype(metadata.get("dtype"))
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} metadata dtype is invalid") from error
        if metadata_shape != shape:
            raise ValueError(f"{label} metadata shape differs from the manifest")
        if metadata_dtype != dtype:
            raise ValueError(f"{label} metadata dtype differs from the manifest")
        if data_path.stat().st_size != expected_nbytes:
            raise ValueError(f"{label} memmap file size differs from the manifest")
        return np.memmap(data_path, dtype=dtype, mode="r", shape=shape), dtype.name

    @classmethod
    def _torch_dtype(cls, dtype_name: str, label: str) -> torch.dtype:
        torch_dtype = cls.TORCH_DTYPES.get(dtype_name)
        if torch_dtype is None:
            raise ValueError(
                f"{label} storage dtype is not supported by torch: {dtype_name}"
            )
        return torch_dtype

    @staticmethod
    def _resolve_artifact_file(split_root: Path, filename: Any, label: str) -> Path:
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"{label} artifact filename must be a non-empty string")
        relative_path = Path(filename)
        if relative_path.is_absolute() or relative_path.name != filename:
            raise ValueError(f"{label} artifact filename must be a basename")
        return split_root / relative_path

    @classmethod
    def _validate_shape(cls, value: Any, label: str) -> tuple[int, ...]:
        if (
            not isinstance(value, list)
            or len(value) != 3
            or not all(cls._is_positive_int(dimension) for dimension in value)
        ):
            raise ValueError(
                f"{label} storage shape must contain three positive integers"
            )
        return tuple(value)

    @staticmethod
    def _validate_sha256(value: Any, field: str, label: str) -> None:
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"{label} manifest {field} must be a lowercase SHA-256")

    @staticmethod
    def _is_positive_int(value: Any) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and value > 0

    @staticmethod
    def _read_json_object(path: Path, label: str) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
        with path.open("r", encoding="utf-8") as json_file:
            value = json.load(json_file)
        if not isinstance(value, dict):
            raise ValueError(f"{label} must contain a JSON object")
        return value

    @classmethod
    def _read_manifest(cls, split_root: Path) -> dict[str, Any]:
        return cls._read_json_object(split_root / "manifest.json", "Artifact manifest")

    def __len__(self) -> int:
        return len(self.activations)

    def __getitem__(self, idx):
        activation = torch.tensor(
            self.activations[idx], dtype=self.data_types["activations"]
        )
        sample = {
            "activation": activation,
            "key": self.keys[idx],
            "index": idx,
            "spatial_supervised": (
                self.spatial_supervised_indices is None
                or idx in self.spatial_supervised_indices
            ),
        }
        if self.load_affinity:
            sample["affinity"] = torch.tensor(
                self.affinity[idx], dtype=self.data_types["affinity"]
            )
        return sample
