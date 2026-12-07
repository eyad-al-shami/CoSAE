"""Extract reusable CLIP features and teacher affinities into separate caches."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torchvision.transforms import v2
from tqdm import tqdm

from spatial_sae.data import CC3MImg, CustomDataCollatorImg
from spatial_sae.data.artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    ArtifactPaths,
    FeatureArtifactPath,
    alignment_hash,
    atomic_write_json,
    build_alignment_fields,
    resolve_artifact_paths,
    resolve_feature_artifact_path,
    source_shard_records,
)
from spatial_sae.data.cc3m import (
    compute_total_images_num,
    expand_shard_paths,
    get_selected_splits,
)
from spatial_sae.models.registered_encoders import (
    build_student_adapter,
    build_teacher_adapter,
)
from spatial_sae.models.model_registry import (
    StudentSpec,
    ValidatedModelPair,
    load_model_registry,
)
from spatial_sae.utils.artifact_utils import (
    SHARED_PREPROCESSING_SCHEMA_VERSION,
    SHARED_RESIZE_ANTIALIAS,
    SHARED_RESIZE_INTERPOLATION,
    canonical_sha256,
)

logger = logging.getLogger(__name__)
EXTRACTION_MODES = frozenset({"features", "affinities", "both"})


def _selected_outputs(mode: str) -> tuple[bool, bool]:
    """Return whether a mode writes features and affinities."""
    if mode not in EXTRACTION_MODES:
        choices = ", ".join(sorted(EXTRACTION_MODES))
        raise ValueError(f"activation_extraction.mode must be one of: {choices}")
    return mode in {"features", "both"}, mode in {"affinities", "both"}


def _optional_path(cfg: DictConfig, key: str) -> str | None:
    value = OmegaConf.select(cfg, key)
    return None if value in (None, "") else str(value)


def _forward_batch_size(cfg: DictConfig) -> int:
    """Return the validated maximum number of images per model forward."""
    value = OmegaConf.select(cfg, "activation_extraction.forward_batch_size")
    if value is None:
        value = int(cfg.data.batch_size)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            "activation_extraction.forward_batch_size must be a positive integer"
        )
    return value


def _shared_geometry(cfg: DictConfig) -> str:
    """Return the only geometry implemented by the shared raster transform."""
    geometry = str(cfg.data.preprocessing.geometry)
    if geometry != "resize_shortest_edge_center_crop":
        raise ValueError(
            "Shared preprocessing geometry must be 'resize_shortest_edge_center_crop'"
        )
    return geometry


def _shards_per_checkpoint(cfg: DictConfig) -> int:
    value = OmegaConf.select(
        cfg, "activation_extraction.shards_per_checkpoint", default=2
    )
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            "activation_extraction.shards_per_checkpoint must be a positive integer"
        )
    return value


def _group_shards(shard_paths: list[Path], group_size: int) -> list[list[Path]]:
    """Split ordered source shards into fixed checkpoint groups."""
    return [
        shard_paths[start : start + group_size]
        for start in range(0, len(shard_paths), group_size)
    ]


def _shared_preprocessing(
    student_spec: StudentSpec,
    geometry: str,
) -> dict[str, Any]:
    image_size = int(student_spec.input_size)
    return {
        "schema_version": SHARED_PREPROCESSING_SCHEMA_VERSION,
        "geometry": geometry,
        "interpolation": SHARED_RESIZE_INTERPOLATION,
        "antialias": SHARED_RESIZE_ANTIALIAS,
        "input_height": image_size,
        "input_width": image_size,
        "range": [0, 1],
        "shared_resized_raster": True,
    }


def _load_alignment_reference(
    *,
    root: Path,
    split: str,
    config: DictConfig,
    student_spec: StudentSpec,
    source_shards: list[dict[str, Any]],
    shard_fingerprint: str,
    shared_preprocessing: dict[str, Any],
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Load and fully validate the affinity row order reused by features."""
    split_root = root / split
    manifest_path = split_root / "manifest.json"
    keys_path = split_root / "keys.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        keys = json.loads(keys_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not read alignment reference for {split}: {error}"
        ) from error
    if not isinstance(manifest, dict) or not isinstance(keys, list):
        raise TypeError("Alignment reference must contain an object and a key list")

    expected_manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "status": "complete",
        "artifact_type": "affinity",
        "dataset": str(config.data.name),
        "split": split,
        "teacher_key": "dinov2_base",
        "teacher_signal": "raw_last_v_cosine",
        "patch_grid": list(student_spec.grid_size),
        "patch_size": int(student_spec.patch_size),
        "token_order": student_spec.token_order,
        "shared_preprocessing": shared_preprocessing,
        "source_shards": source_shards,
        "shard_fingerprint": shard_fingerprint,
    }
    for field, expected in expected_manifest.items():
        if manifest.get(field) != expected:
            raise ValueError(
                f"Alignment reference {field}={manifest.get(field)!r}, "
                f"expected {expected!r}"
            )

    num_images = manifest.get("num_images")
    if (
        isinstance(num_images, bool)
        or not isinstance(num_images, int)
        or num_images <= 0
        or len(keys) != num_images
        or any(not isinstance(key, str) for key in keys)
        or len(set(keys)) != num_images
    ):
        raise ValueError("Alignment reference keys are incomplete or not unique")

    alignment_fields = build_alignment_fields(
        dataset=str(config.data.name),
        split=split,
        shard_fingerprint=shard_fingerprint,
        num_images=num_images,
        keys=keys,
        shared_preprocessing=shared_preprocessing,
        patch_grid=student_spec.grid_size,
        token_order=student_spec.token_order,
    )
    reference_alignment_hash = alignment_hash(alignment_fields)
    if manifest.get("ordered_keys_sha256") != alignment_fields["ordered_keys_sha256"]:
        raise ValueError("Alignment reference ordered key hash is invalid")
    if manifest.get("alignment_hash") != reference_alignment_hash:
        raise ValueError("Alignment reference hash is invalid")
    return manifest, keys, alignment_fields


class FeatureExtractor:
    """Write one or both independent CC3M artifact types for a split."""

    def __init__(
        self,
        *,
        config: DictConfig,
        pair: ValidatedModelPair | None,
        paths: ArtifactPaths | None,
        student,
        teacher,
        dataloader,
        feature_output_dir: Path | None,
        affinity_output_dir: Path | None,
        student_spec: StudentSpec | None = None,
        feature_artifact: FeatureArtifactPath | None = None,
    ) -> None:
        self.config = config
        self.pair = pair
        self.paths = paths
        self.student = student
        self.teacher = teacher
        self.dataloader = dataloader
        self.feature_output_dir = feature_output_dir
        self.affinity_output_dir = affinity_output_dir
        self.student_spec = student_spec or (pair.student if pair is not None else None)
        self.feature_artifact = feature_artifact
        if self.feature_artifact is None and paths is not None:
            self.feature_artifact = FeatureArtifactPath(
                root=paths.feature_root,
                artifact_id=paths.feature_artifact_id,
                contract=paths.feature_contract,
            )

    @torch.inference_mode()
    def get_cc3m_out(self, split: str, shard_pattern: str) -> dict[str, dict[str, Any]]:
        """Extract and atomically publish the selected artifacts."""
        save_features = self.feature_output_dir is not None
        save_affinity = self.affinity_output_dir is not None
        if not save_features and not save_affinity:
            raise ValueError("At least one artifact output must be selected")
        if save_features and self.student is None:
            raise ValueError("A student adapter is required for feature extraction")
        if save_features and self.student_spec is None:
            raise ValueError(
                "A student specification is required for feature extraction"
            )
        if save_features and self.feature_artifact is None:
            raise ValueError(
                "A feature artifact contract is required for feature extraction"
            )
        if save_affinity and self.teacher is None:
            raise ValueError("A teacher adapter is required for affinity extraction")
        if save_affinity and (self.pair is None or self.paths is None):
            raise ValueError(
                "A validated model pair is required for affinity extraction"
            )
        shared_geometry = _shared_geometry(self.config)
        if (
            save_affinity
            and self.config.activation_extraction.affinity_threshold is not None
        ):
            raise ValueError(
                "New affinity caches must be raw: set "
                "activation_extraction.affinity_threshold=null and apply "
                "affinity_gamma during SAE training"
            )
        forward_batch_size = _forward_batch_size(self.config)

        output_dirs = [
            path
            for path in (self.feature_output_dir, self.affinity_output_dir)
            if path is not None
        ]
        if len(set(output_dirs)) != len(output_dirs):
            raise ValueError("Feature and affinity output directories must differ")
        claimed_dirs: list[Path] = []
        try:
            for output_dir in output_dirs:
                # The split directory is the writer claim. exist_ok=False is
                # atomic, so concurrent jobs cannot both reach memmap w+.
                output_dir.mkdir(parents=True, exist_ok=False)
                claimed_dirs.append(output_dir)
        except Exception:
            for claimed_dir in reversed(claimed_dirs):
                claimed_dir.rmdir()
            raise

        shard_paths = expand_shard_paths(shard_pattern)
        source_shards = source_shard_records(shard_paths)
        shard_fingerprint = canonical_sha256(source_shards)
        total_images = compute_total_images_num(shard_pattern)
        expected_grid = (
            self.pair.grid_size
            if self.pair is not None
            else self.student_spec.grid_size
        )
        expected_patches = expected_grid[0] * expected_grid[1]

        feature_path = (
            self.feature_output_dir / "features.dat" if save_features else None
        )
        affinity_path = (
            self.affinity_output_dir / "affinity.dat" if save_affinity else None
        )
        feature_memmap = (
            np.memmap(
                feature_path,
                dtype=np.float16,
                mode="w+",
                shape=(
                    total_images,
                    expected_patches,
                    self.student_spec.feature_dim,
                ),
            )
            if save_features
            else None
        )
        affinity_memmap = (
            np.memmap(
                affinity_path,
                dtype=np.float16,
                mode="w+",
                shape=(total_images, expected_patches, expected_patches),
            )
            if save_affinity
            else None
        )
        keys_all: list[str] = []
        num_images = 0
        num_batches = 0
        num_forward_batches = 0

        for batch_idx, (images, keys) in enumerate(
            tqdm(self.dataloader, desc=f"Processing {split}", unit="batch")
        ):
            keys = [str(key) for key in keys]
            batch_size = len(keys)
            if images.shape[0] != batch_size:
                raise ValueError("Shared image batch size does not match keys")

            start_idx = num_images
            end_idx = start_idx + batch_size
            if end_idx > total_images:
                raise ValueError(
                    "Dataloader produced more images than counted in shards"
                )

            for micro_start in range(0, batch_size, forward_batch_size):
                micro_end = min(micro_start + forward_batch_size, batch_size)
                micro_images = images[micro_start:micro_end]
                micro_size = micro_end - micro_start
                output_start = start_idx + micro_start
                output_end = start_idx + micro_end

                if save_features:
                    student_features = self.student.get_features(micro_images)
                    expected_shape = (
                        micro_size,
                        expected_patches,
                        self.student_spec.feature_dim,
                    )
                    if tuple(student_features.shape) != expected_shape:
                        raise ValueError(
                            "Student features have shape "
                            f"{tuple(student_features.shape)}, expected {expected_shape}"
                        )
                    if not torch.isfinite(student_features).all():
                        raise ValueError("Student features contain non-finite values")
                    feature_memmap[output_start:output_end] = (
                        student_features.detach()
                        .to(device="cpu", dtype=torch.float16)
                        .numpy()
                    )

                if save_affinity:
                    teacher_affinity, teacher_grid = self.teacher.get_affinity(
                        micro_images,
                        threshold=None,
                    )
                    expected_shape = (
                        micro_size,
                        expected_patches,
                        expected_patches,
                    )
                    if tuple(teacher_affinity.shape) != expected_shape:
                        raise ValueError(
                            "Teacher affinity has shape "
                            f"{tuple(teacher_affinity.shape)}, expected {expected_shape}"
                        )
                    if tuple(teacher_grid) != expected_grid:
                        raise ValueError(
                            f"Teacher grid {tuple(teacher_grid)} differs from registry "
                            f"grid {expected_grid}"
                        )
                    self._validate_affinity(teacher_affinity)
                    affinity_memmap[output_start:output_end] = (
                        teacher_affinity.detach()
                        .to(device="cpu", dtype=torch.float16)
                        .numpy()
                    )

                num_forward_batches += 1

            keys_all.extend(keys)
            num_images = end_idx
            num_batches = batch_idx + 1

            if num_batches % 5 == 0:
                if feature_memmap is not None:
                    feature_memmap.flush()
                if affinity_memmap is not None:
                    affinity_memmap.flush()

        if num_images == 0:
            raise ValueError("Dataloader produced no batches")
        if num_images != total_images:
            raise ValueError(f"Saved {num_images} images, but counted {total_images}")
        if feature_memmap is not None:
            feature_memmap.flush()
        if affinity_memmap is not None:
            affinity_memmap.flush()

        shared_preprocessing = _shared_preprocessing(self.student_spec, shared_geometry)
        alignment_fields = build_alignment_fields(
            dataset=str(self.config.data.name),
            split=split,
            shard_fingerprint=shard_fingerprint,
            num_images=num_images,
            keys=keys_all,
            shared_preprocessing=shared_preprocessing,
            patch_grid=expected_grid,
            token_order=self.student_spec.token_order,
        )
        split_alignment_hash = alignment_hash(alignment_fields)

        manifests: dict[str, dict[str, Any]] = {}
        if save_features:
            manifests["features"] = self._publish_feature_artifact(
                split=split,
                shard_pattern=shard_pattern,
                source_shards=source_shards,
                shard_fingerprint=shard_fingerprint,
                num_images_expected=total_images,
                num_images=num_images,
                num_batches=num_batches,
                num_forward_batches=num_forward_batches,
                keys=keys_all,
                shared_preprocessing=shared_preprocessing,
                alignment_fields=alignment_fields,
                split_alignment_hash=split_alignment_hash,
                feature_path=feature_path,
            )
        if save_affinity:
            manifests["affinity"] = self._publish_affinity_artifact(
                split=split,
                shard_pattern=shard_pattern,
                source_shards=source_shards,
                shard_fingerprint=shard_fingerprint,
                num_images_expected=total_images,
                num_images=num_images,
                num_batches=num_batches,
                num_forward_batches=num_forward_batches,
                keys=keys_all,
                shared_preprocessing=shared_preprocessing,
                alignment_fields=alignment_fields,
                split_alignment_hash=split_alignment_hash,
                affinity_path=affinity_path,
            )
        return manifests

    @staticmethod
    def _validate_affinity(affinity: torch.Tensor) -> None:
        if not torch.isfinite(affinity).all():
            raise ValueError("Teacher affinity contains non-finite values")
        if not torch.allclose(
            affinity,
            affinity.transpose(-1, -2),
            atol=5e-4,
            rtol=5e-4,
        ):
            raise ValueError("Teacher affinity is not symmetric")
        diagonal = affinity.diagonal(dim1=-2, dim2=-1)
        if not torch.allclose(
            diagonal,
            torch.ones_like(diagonal),
            atol=5e-4,
            rtol=5e-4,
        ):
            raise ValueError("Teacher affinity diagonal is not approximately one")

    def _common_manifest(
        self,
        *,
        artifact_type: str,
        artifact_id: str,
        artifact_contract: dict[str, Any],
        split: str,
        shard_pattern: str,
        source_shards: list[dict[str, Any]],
        shard_fingerprint: str,
        num_images_expected: int,
        num_images: int,
        num_batches: int,
        num_forward_batches: int,
        shared_preprocessing: dict[str, Any],
        alignment_fields: dict[str, Any],
        split_alignment_hash: str,
    ) -> dict[str, Any]:
        return {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "status": "complete",
            "artifact_type": artifact_type,
            "artifact_id": artifact_id,
            "artifact_contract": artifact_contract,
            "artifact_contract_hash": canonical_sha256(artifact_contract),
            "dataset": str(self.config.data.name),
            "split": split,
            "shard_pattern": shard_pattern,
            "source_shards": source_shards,
            "shard_fingerprint": shard_fingerprint,
            "num_images_expected": int(num_images_expected),
            "num_images": int(num_images),
            "num_batches": int(num_batches),
            "num_forward_batches": int(num_forward_batches),
            "batch_size": int(self.config.data.batch_size),
            "num_workers": int(self.config.data.num_workers),
            "forward_batch_size": _forward_batch_size(self.config),
            "partial_batches": bool(self.config.data.partial_batches),
            "shared_preprocessing": shared_preprocessing,
            "patch_grid": list(
                self.pair.grid_size
                if self.pair is not None
                else self.student_spec.grid_size
            ),
            "patch_size": int(self.student_spec.patch_size),
            "token_order": self.student_spec.token_order,
            "ordered_keys_sha256": alignment_fields["ordered_keys_sha256"],
            "alignment_fields": alignment_fields,
            "alignment_hash": split_alignment_hash,
            "keys_file": "keys.json",
        }

    def _publish_feature_artifact(
        self,
        *,
        feature_path: Path,
        keys: list[str],
        **common_kwargs,
    ) -> dict[str, Any]:
        shape = (
            common_kwargs["num_images"],
            self.student_spec.grid_size[0] * self.student_spec.grid_size[1],
            self.student_spec.feature_dim,
        )
        storage = self._publish_storage_metadata(feature_path, shape)
        student_metadata = {
            "registry_key": self.student_spec.key,
            "model_id": self.student_spec.model_id,
            "revision": self.student_spec.revision,
            "adapter": self.student_spec.adapter,
        }
        if self.student_spec.consumer_model_id is not None:
            student_metadata["consumer_model"] = {
                "model_id": self.student_spec.consumer_model_id,
                "revision": self.student_spec.consumer_revision,
            }
        manifest = self._common_manifest(
            artifact_type="features",
            artifact_id=self.feature_artifact.artifact_id,
            artifact_contract=self.feature_artifact.contract,
            **common_kwargs,
        )
        manifest.update(
            {
                "student": student_metadata,
                "student_key": self.student_spec.key,
                "student_registry_key": self.student_spec.key,
                "model_id": self.student_spec.model_id,
                "student_model": self.student_spec.model_id,
                "revision": self.student_spec.revision,
                "student_revision": self.student_spec.revision,
                "adapter": self.student_spec.adapter,
                "model_normalization": self.student_spec.normalization,
                "feature_space": self.student_spec.feature_space,
                "feature_dim": int(self.student_spec.feature_dim),
                "l2_normalized": False,
                "extraction_dtype": "float32",
                "dtype": "float16",
                "features_file": feature_path.name,
                "features_shape": list(shape),
                "storage": storage,
            }
        )
        if self.student_spec.transformer_block_index is not None:
            manifest.update(
                {
                    "transformer_block_index": int(
                        self.student_spec.transformer_block_index
                    ),
                    "hidden_state_index": int(self.student_spec.transformer_block_index)
                    + 1,
                    "prefix_tokens_removed": 1,
                }
            )
        atomic_write_json(self.feature_output_dir / "keys.json", keys)
        atomic_write_json(self.feature_output_dir / "manifest.json", manifest)
        return manifest

    def _publish_affinity_artifact(
        self,
        *,
        affinity_path: Path,
        keys: list[str],
        **common_kwargs,
    ) -> dict[str, Any]:
        shape = (
            common_kwargs["num_images"],
            self.pair.num_patches,
            self.pair.num_patches,
        )
        storage = self._publish_storage_metadata(affinity_path, shape)
        manifest = self._common_manifest(
            artifact_type="affinity",
            artifact_id=self.paths.affinity_artifact_id,
            artifact_contract=self.paths.affinity_contract,
            **common_kwargs,
        )
        manifest.update(
            {
                "teacher": {
                    "registry_key": self.pair.teacher.key,
                    "model_id": self.pair.teacher.model_id,
                    "revision": self.pair.teacher.revision,
                    "adapter": self.pair.teacher.adapter,
                    "family": self.pair.teacher.family,
                },
                "teacher_key": self.pair.teacher.key,
                "teacher_registry_key": self.pair.teacher.key,
                "model_id": self.pair.teacher.model_id,
                "teacher_model": self.pair.teacher.model_id,
                "revision": self.pair.teacher.revision,
                "teacher_revision": self.pair.teacher.revision,
                "family": self.pair.teacher.family,
                "adapter": self.pair.teacher.adapter,
                "model_normalization": self.pair.teacher.normalization,
                "teacher_signal": self.pair.affinity_signal,
                "affinity_signal": self.pair.affinity_signal,
                "affinity_source": self.pair.affinity_signal,
                "affinity_threshold": None,
                "symmetric": True,
                "save_affinity": True,
                "dtype": "float16",
                "affinity_file": affinity_path.name,
                "affinity_shape": list(shape),
                "storage": storage,
            }
        )
        atomic_write_json(self.affinity_output_dir / "keys.json", keys)
        atomic_write_json(self.affinity_output_dir / "manifest.json", manifest)
        return manifest

    @staticmethod
    def _publish_storage_metadata(
        data_path: Path,
        shape: tuple[int, ...],
    ) -> dict[str, Any]:
        expected_nbytes = (
            int(np.prod(shape, dtype=np.int64)) * np.dtype(np.float16).itemsize
        )
        actual_nbytes = data_path.stat().st_size
        if actual_nbytes != expected_nbytes:
            raise ValueError(
                f"Unexpected file size for {data_path}: got {actual_nbytes}, "
                f"expected {expected_nbytes}"
            )
        metadata_path = Path(f"{data_path}.meta")
        atomic_write_json(
            metadata_path,
            {"shape": list(shape), "dtype": "float16", "nbytes": expected_nbytes},
        )
        return {
            "file": data_path.name,
            "metadata_file": metadata_path.name,
            "shape": list(shape),
            "dtype": "float16",
            "nbytes": expected_nbytes,
        }


class ResumableFeatureCache:
    """Durably commit feature rows after each source-shard group."""

    STATE_FILE = "resume_state.json"
    KEY_JOURNAL = "keys.partial.jsonl"
    VERSION = 1

    def __init__(
        self,
        output_dir: Path,
        *,
        resume_contract: dict[str, Any],
        artifact_id: str,
        artifact_contract_hash: str,
        alignment_hash_value: str,
        features_shape: tuple[int, int, int],
    ) -> None:
        self.output_dir = output_dir
        self.resume_contract = resume_contract
        self.artifact_id = artifact_id
        self.artifact_contract_hash = artifact_contract_hash
        self.alignment_hash_value = alignment_hash_value
        self.features_shape = features_shape
        self.features_path = output_dir / "features.dat"
        self.manifest_path = output_dir / "manifest.json"
        self.state_path = output_dir / self.STATE_FILE
        self.journal_path = output_dir / self.KEY_JOURNAL
        self.manifest: dict[str, Any] | None = None
        self.state: dict[str, Any] | None = None
        self.features: np.memmap | None = None

        if self.manifest_path.is_file():
            self.manifest = self._read_json(self.manifest_path)
            self._validate_complete_manifest()
            return

        if self.state_path.is_file():
            self.state = self._read_json(self.state_path)
            self._validate_state()
            self._open_features("r+")
            with self.journal_path.open("r+b") as handle:
                handle.truncate(int(self.state["keys_bytes"]))
            self.state["resume_count"] = int(self.state["resume_count"]) + 1
            atomic_write_json(self.state_path, self.state)
            return

        if output_dir.exists():
            raise FileExistsError(
                f"Feature split already exists without valid resume state: {output_dir}"
            )
        output_dir.mkdir(parents=True, exist_ok=False)
        self._open_features("w+")
        expected_nbytes = (
            int(np.prod(features_shape, dtype=np.int64)) * np.dtype(np.float16).itemsize
        )
        atomic_write_json(
            Path(f"{self.features_path}.meta"),
            {
                "shape": list(features_shape),
                "dtype": "float16",
                "nbytes": expected_nbytes,
            },
        )
        self.journal_path.touch()
        self.state = {
            "version": self.VERSION,
            "resume_contract": resume_contract,
            "completed_groups": 0,
            "committed_images": 0,
            "committed_batches": 0,
            "committed_forward_batches": 0,
            "keys_bytes": 0,
            "resume_count": 0,
        }
        atomic_write_json(self.state_path, self.state)

    @property
    def is_complete(self) -> bool:
        return self.manifest is not None

    @property
    def completed_groups(self) -> int:
        return int(self.state["completed_groups"])

    @property
    def committed_images(self) -> int:
        return int(self.state["committed_images"])

    @property
    def committed_batches(self) -> int:
        return int(self.state["committed_batches"])

    @property
    def committed_forward_batches(self) -> int:
        return int(self.state["committed_forward_batches"])

    @property
    def resume_count(self) -> int:
        return int(self.state["resume_count"])

    def committed_keys(self) -> list[str]:
        """Return only journal entries covered by the latest atomic state."""
        keys_bytes = int(self.state["keys_bytes"])
        with self.journal_path.open("rb") as handle:
            raw = handle.read(keys_bytes)
        try:
            keys = [json.loads(line) for line in raw.splitlines()]
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Feature key journal is invalid") from error
        if len(keys) != self.committed_images or any(
            not isinstance(key, str) for key in keys
        ):
            raise ValueError("Feature key journal does not match committed rows")
        return keys

    def checkpoint(
        self,
        *,
        group_index: int,
        keys: list[str],
        num_batches: int,
        num_forward_batches: int,
        sentinels: list[tuple[int, np.ndarray]],
    ) -> None:
        """Flush, verify, and atomically commit one complete shard group."""
        if group_index != self.completed_groups:
            raise ValueError("Source-shard groups must be committed in order")
        self.features.flush()
        with self.features_path.open("r+b") as handle:
            os.fsync(handle.fileno())
        for row_index, expected in sentinels:
            if not np.array_equal(self.features[row_index], expected):
                raise OSError(f"Feature cache verification failed at row {row_index}")

        with self.journal_path.open("ab") as handle:
            for key in keys:
                handle.write(json.dumps(key).encode("utf-8") + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
            keys_bytes = handle.tell()

        self.state = {
            **self.state,
            "completed_groups": group_index + 1,
            "committed_images": self.committed_images + len(keys),
            "committed_batches": self.committed_batches + num_batches,
            "committed_forward_batches": (
                self.committed_forward_batches + num_forward_batches
            ),
            "keys_bytes": keys_bytes,
        }
        atomic_write_json(self.state_path, self.state)

    def finish(self) -> None:
        """Remove progress files only after the final manifest is published."""
        self.state_path.unlink(missing_ok=True)
        self.journal_path.unlink(missing_ok=True)

    def _open_features(self, mode: str) -> None:
        if mode == "r+":
            expected_nbytes = (
                int(np.prod(self.features_shape, dtype=np.int64))
                * np.dtype(np.float16).itemsize
            )
            if (
                not self.features_path.is_file()
                or self.features_path.stat().st_size != expected_nbytes
            ):
                raise ValueError("Resumable feature memmap has an invalid size")
            metadata_path = Path(f"{self.features_path}.meta")
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"Could not read resumable feature metadata: {error}"
                ) from error
            expected_metadata = {
                "shape": list(self.features_shape),
                "dtype": "float16",
                "nbytes": expected_nbytes,
            }
            if metadata != expected_metadata:
                raise ValueError("Resumable feature metadata is invalid")
        self.features = np.memmap(
            self.features_path,
            dtype=np.float16,
            mode=mode,
            shape=self.features_shape,
        )

    def _validate_state(self) -> None:
        if self.state.get("version") != self.VERSION:
            raise ValueError("Unsupported feature resume-state version")
        if self.state.get("resume_contract") != self.resume_contract:
            raise ValueError("Feature extraction settings differ from resume state")
        integer_fields = (
            "completed_groups",
            "committed_images",
            "committed_batches",
            "committed_forward_batches",
            "keys_bytes",
            "resume_count",
        )
        if any(
            isinstance(self.state.get(field), bool)
            or not isinstance(self.state.get(field), int)
            or self.state[field] < 0
            for field in integer_fields
        ):
            raise ValueError("Feature resume state contains invalid counters")
        if self.completed_groups > int(self.resume_contract["num_source_groups"]):
            raise ValueError("Feature resume state exceeds source shard groups")
        if self.committed_images > self.features_shape[0]:
            raise ValueError("Feature resume state exceeds expected images")
        if not self.journal_path.is_file() or self.journal_path.stat().st_size < int(
            self.state["keys_bytes"]
        ):
            raise ValueError("Feature key journal is missing or truncated")
        self.committed_keys()

    def _validate_complete_manifest(self) -> None:
        expected = {
            "status": "complete",
            "artifact_type": "features",
            "artifact_id": self.artifact_id,
            "artifact_contract_hash": self.artifact_contract_hash,
            "alignment_hash": self.alignment_hash_value,
            "features_shape": list(self.features_shape),
            "dtype": "float16",
        }
        for field, value in expected.items():
            if self.manifest.get(field) != value:
                raise ValueError(
                    f"Completed feature manifest has {field}="
                    f"{self.manifest.get(field)!r}, expected {value!r}"
                )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read {path}: {error}") from error
        if not isinstance(value, dict):
            raise TypeError(f"Expected a JSON object in {path}")
        return value


class ResumableFeatureExtractor(FeatureExtractor):
    """Extract feature-only artifacts in affinity-defined row order."""

    def __init__(
        self,
        *,
        config: DictConfig,
        student,
        feature_output_dir: Path,
        student_spec: StudentSpec,
        feature_artifact: FeatureArtifactPath,
        alignment_reference_root: Path,
        transform,
    ) -> None:
        super().__init__(
            config=config,
            pair=None,
            paths=None,
            student=student,
            teacher=None,
            dataloader=None,
            feature_output_dir=feature_output_dir,
            affinity_output_dir=None,
            student_spec=student_spec,
            feature_artifact=feature_artifact,
        )
        self.alignment_reference_root = alignment_reference_root
        self.transform = transform

    @torch.inference_mode()
    def get_cc3m_out(self, split: str, shard_pattern: str) -> dict[str, Any]:
        """Resume a split and publish it only after every reference row exists."""
        geometry = _shared_geometry(self.config)
        shard_paths = expand_shard_paths(shard_pattern)
        source_shards = source_shard_records(shard_paths)
        shard_fingerprint = canonical_sha256(source_shards)
        shared_preprocessing = _shared_preprocessing(self.student_spec, geometry)
        reference, reference_keys, alignment_fields = _load_alignment_reference(
            root=self.alignment_reference_root,
            split=split,
            config=self.config,
            student_spec=self.student_spec,
            source_shards=source_shards,
            shard_fingerprint=shard_fingerprint,
            shared_preprocessing=shared_preprocessing,
        )

        total_images = len(reference_keys)
        num_patches = self.student_spec.grid_size[0] * self.student_spec.grid_size[1]
        features_shape = (
            total_images,
            num_patches,
            int(self.student_spec.feature_dim),
        )
        shard_groups = _group_shards(shard_paths, _shards_per_checkpoint(self.config))
        resume_contract = {
            "artifact_id": self.feature_artifact.artifact_id,
            "artifact_contract_hash": canonical_sha256(self.feature_artifact.contract),
            "split": split,
            "source_shards": source_shards,
            "num_source_groups": len(shard_groups),
            "shards_per_checkpoint": _shards_per_checkpoint(self.config),
            "features_shape": list(features_shape),
            "alignment_reference_artifact_id": reference["artifact_id"],
            "alignment_hash": reference["alignment_hash"],
            "batch_size": int(self.config.data.batch_size),
            "forward_batch_size": _forward_batch_size(self.config),
            "num_workers": int(self.config.data.num_workers),
        }
        cache = ResumableFeatureCache(
            self.feature_output_dir,
            resume_contract=resume_contract,
            artifact_id=self.feature_artifact.artifact_id,
            artifact_contract_hash=canonical_sha256(self.feature_artifact.contract),
            alignment_hash_value=reference["alignment_hash"],
            features_shape=features_shape,
        )
        if cache.is_complete:
            logger.info(
                "Feature split is already complete: %s", self.feature_output_dir
            )
            return cache.manifest

        row_for_key = {key: index for index, key in enumerate(reference_keys)}
        seen = np.zeros(total_images, dtype=np.bool_)
        for key in cache.committed_keys():
            try:
                row_index = row_for_key[key]
            except KeyError as error:
                raise ValueError(
                    f"Committed feature key {key!r} is absent from affinity reference"
                ) from error
            if seen[row_index]:
                raise ValueError(f"Committed feature key is duplicated: {key!r}")
            seen[row_index] = True

        progress = tqdm(
            total=total_images,
            initial=cache.committed_images,
            desc=f"Processing {split}",
            unit="image",
        )
        try:
            for group_index in range(cache.completed_groups, len(shard_groups)):
                group_paths = [str(path) for path in shard_groups[group_index]]
                dataset = CC3MImg(
                    input_shards=group_paths,
                    transform=self.transform,
                    batch_size=self.config.data.batch_size,
                    collator=CustomDataCollatorImg(),
                    num_workers=min(
                        int(self.config.data.num_workers), len(group_paths)
                    ),
                    partial=self.config.data.partial_batches,
                )
                dataloader = dataset.get_dataloader(dataset.get_wds_dataset())
                group_keys: list[str] = []
                group_batches = 0
                group_forward_batches = 0
                sentinels: list[tuple[int, np.ndarray]] = []

                for images, keys in dataloader:
                    keys = [str(key) for key in keys]
                    if images.shape[0] != len(keys):
                        raise ValueError("Shared image batch size does not match keys")
                    group_batches += 1
                    for start in range(0, len(keys), _forward_batch_size(self.config)):
                        end = min(start + _forward_batch_size(self.config), len(keys))
                        micro_images = images[start:end]
                        micro_keys = keys[start:end]
                        features = self.student.get_features(micro_images)
                        expected_shape = (
                            len(micro_keys),
                            num_patches,
                            int(self.student_spec.feature_dim),
                        )
                        if tuple(features.shape) != expected_shape:
                            raise ValueError(
                                f"Student features have shape {tuple(features.shape)}, "
                                f"expected {expected_shape}"
                            )
                        if features.dtype != torch.float32:
                            raise ValueError(
                                "Hidden-state extraction must produce float32 features"
                            )
                        if not torch.isfinite(features).all():
                            raise ValueError(
                                "Student features contain non-finite values"
                            )
                        if torch.all(features == 0, dim=(1, 2)).any():
                            raise ValueError(
                                "Student features contain an all-zero image"
                            )

                        try:
                            rows = np.asarray(
                                [row_for_key[key] for key in micro_keys],
                                dtype=np.int64,
                            )
                        except KeyError as error:
                            raise ValueError(
                                f"CC3M key {error.args[0]!r} is absent from "
                                "the affinity reference"
                            ) from error
                        if len(np.unique(rows)) != len(rows) or seen[rows].any():
                            raise ValueError(
                                "CC3M extraction produced a duplicate affinity row"
                            )
                        saved = (
                            features.detach()
                            .to(device="cpu", dtype=torch.float16)
                            .numpy()
                        )
                        cache.features[rows] = saved
                        seen[rows] = True
                        if not sentinels:
                            sentinels.append((int(rows[0]), saved[0].copy()))
                        if len(sentinels) == 1:
                            sentinels.append((int(rows[-1]), saved[-1].copy()))
                        else:
                            sentinels[-1] = (int(rows[-1]), saved[-1].copy())
                        group_keys.extend(micro_keys)
                        group_forward_batches += 1
                        progress.update(len(micro_keys))

                if not group_keys:
                    raise ValueError(
                        f"Source-shard group {group_index} produced no images"
                    )
                cache.checkpoint(
                    group_index=group_index,
                    keys=group_keys,
                    num_batches=group_batches,
                    num_forward_batches=group_forward_batches,
                    sentinels=sentinels,
                )
        finally:
            progress.close()

        if cache.committed_images != total_images or not seen.all():
            missing = int((~seen).sum())
            raise ValueError(
                f"Feature extraction is missing {missing} affinity-reference rows"
            )

        manifest = self._publish_feature_artifact(
            split=split,
            shard_pattern=shard_pattern,
            source_shards=source_shards,
            shard_fingerprint=shard_fingerprint,
            num_images_expected=total_images,
            num_images=total_images,
            num_batches=cache.committed_batches,
            num_forward_batches=cache.committed_forward_batches,
            keys=reference_keys,
            shared_preprocessing=shared_preprocessing,
            alignment_fields=alignment_fields,
            split_alignment_hash=reference["alignment_hash"],
            feature_path=cache.features_path,
        )
        manifest.update(
            {
                "resumable": True,
                "resume_count": cache.resume_count,
                "shards_per_checkpoint": _shards_per_checkpoint(self.config),
                "alignment_reference": {
                    "artifact_id": reference["artifact_id"],
                    "artifact_type": "affinity",
                    "teacher_key": reference["teacher_key"],
                    "teacher_signal": reference["teacher_signal"],
                    "root": str(self.alignment_reference_root),
                },
            }
        )
        atomic_write_json(self.feature_output_dir / "manifest.json", manifest)
        cache.finish()
        return manifest


def _build_shared_transform(image_size: int):
    return v2.Compose(
        [
            v2.Lambda(lambda image: image.convert("RGB")),
            v2.Resize(
                image_size,
                interpolation=v2.InterpolationMode.BICUBIC,
                antialias=True,
            ),
            v2.CenterCrop(image_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="cc3m_clip_l14_tipsv2",
)
def main(cfg: DictConfig) -> None:
    """Validate the registry pair, load required adapters, and extract CC3M."""
    logging.basicConfig(
        level=getattr(logging, cfg.logging.log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    mode = str(cfg.activation_extraction.mode)
    save_features, save_affinity = _selected_outputs(mode)
    registry = load_model_registry(cfg.model_registry_path)
    geometry = _shared_geometry(cfg)
    pair: ValidatedModelPair | None = None
    paths: ArtifactPaths | None = None

    if save_affinity:
        if (
            OmegaConf.select(cfg, "activation_extraction.affinity_threshold")
            is not None
        ):
            raise ValueError(
                "New extraction stores raw affinities only; set "
                "activation_extraction.affinity_threshold=null"
            )
        pair = registry.validate_pair(
            str(cfg.image_encoder.registry_key),
            str(cfg.teacher_model.registry_key),
            str(cfg.activation_extraction.affinity_signal),
            input_size=None,
        )
        paths = resolve_artifact_paths(
            pair=pair,
            artifact_root=cfg.activation_extraction.artifact_root,
            geometry=geometry,
            feature_root=_optional_path(cfg, "activation_extraction.feature_cache_dir"),
            affinity_root=_optional_path(
                cfg, "activation_extraction.affinity_cache_dir"
            ),
            bundle_root=_optional_path(cfg, "activation_extraction.bundle_cache_dir"),
            affinity_threshold=None,
        )
        student_spec = pair.student
        feature_artifact = FeatureArtifactPath(
            root=paths.feature_root,
            artifact_id=paths.feature_artifact_id,
            contract=paths.feature_contract,
        )
        affinity_root: Path | None = paths.affinity_root
        logger.info(
            "Validated %s + %s at %sx%s (%s patches), signal=%s",
            pair.student.key,
            pair.teacher.key,
            pair.input_size[0],
            pair.input_size[1],
            pair.num_patches,
            pair.affinity_signal,
        )
        logger.info("Affinity artifact: %s", paths.affinity_root)
    else:
        student_spec = registry.validate_student(
            str(cfg.image_encoder.registry_key),
            input_size=None,
        )
        feature_artifact = resolve_feature_artifact_path(
            student=student_spec,
            artifact_root=cfg.activation_extraction.artifact_root,
            geometry=geometry,
            feature_root=_optional_path(cfg, "activation_extraction.feature_cache_dir"),
        )
        affinity_root = None
        logger.info(
            "Validated feature source %s at %sx%s (%s patches)",
            student_spec.key,
            student_spec.input_size,
            student_spec.input_size,
            student_spec.grid_size[0] * student_spec.grid_size[1],
        )

    logger.info("Feature artifact: %s", feature_artifact.root)

    alignment_reference = _optional_path(
        cfg, "activation_extraction.alignment_reference_dir"
    )
    resumable_features = student_spec.adapter == "clip_hidden_state"
    if resumable_features:
        if mode != "features":
            raise ValueError(
                "CLIP hidden-state extraction must use mode=features and reuse "
                "the existing DINOv2 affinity artifact"
            )
        if alignment_reference is None:
            raise ValueError(
                "CLIP hidden-state extraction requires "
                "activation_extraction.alignment_reference_dir"
            )
        _shards_per_checkpoint(cfg)

    cache_dir = _optional_path(cfg, "model_cache_dir")
    student = (
        build_student_adapter(student_spec, cache_dir=cache_dir)
        if save_features
        else None
    )
    teacher = (
        build_teacher_adapter(
            pair.teacher,
            pair.affinity_signal,
            cache_dir=cache_dir,
        )
        if save_affinity
        else None
    )
    shared_transform = _build_shared_transform(student_spec.input_size)

    for split, shard_pattern in get_selected_splits(cfg.data):
        logger.info("Processing split %s from %s", split, shard_pattern)
        if resumable_features:
            feature_manifest = ResumableFeatureExtractor(
                config=cfg,
                student=student,
                feature_output_dir=feature_artifact.root / split,
                student_spec=student_spec,
                feature_artifact=feature_artifact,
                alignment_reference_root=Path(alignment_reference),
                transform=shared_transform,
            ).get_cc3m_out(split=split, shard_pattern=shard_pattern)
            manifests = {"features": feature_manifest}
        else:
            dataset = CC3MImg(
                input_shards=shard_pattern,
                transform=shared_transform,
                batch_size=cfg.data.batch_size,
                collator=CustomDataCollatorImg(),
                num_workers=cfg.data.num_workers,
                partial=cfg.data.partial_batches,
            )
            dataloader = dataset.get_dataloader(dataset.get_wds_dataset())
            extractor = FeatureExtractor(
                config=cfg,
                pair=pair,
                paths=paths,
                student=student,
                teacher=teacher,
                dataloader=dataloader,
                feature_output_dir=(
                    feature_artifact.root / split if save_features else None
                ),
                affinity_output_dir=(affinity_root / split if save_affinity else None),
                student_spec=student_spec,
                feature_artifact=feature_artifact,
            )
            manifests = extractor.get_cc3m_out(
                split=split,
                shard_pattern=shard_pattern,
            )
        for artifact_type, manifest in manifests.items():
            logger.info(
                "Saved %s artifact %s (%s images)",
                artifact_type,
                manifest["artifact_id"],
                manifest["num_images"],
            )


if __name__ == "__main__":
    main()
