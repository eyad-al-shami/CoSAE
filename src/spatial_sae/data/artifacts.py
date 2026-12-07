"""Artifact contracts and paths for independently cached model outputs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from spatial_sae.data.registered_activations import (
    compute_alignment_hash,
    compute_ordered_keys_sha256,
)
from spatial_sae.models.model_registry import (
    StudentSpec,
    ValidatedModelPair,
)
from spatial_sae.utils.artifact_utils import (
    affinity_artifact_contract,
    affinity_artifact_id,
    bundle_artifact_id,
    feature_artifact_contract,
    feature_artifact_id,
)

ARTIFACT_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class FeatureArtifactPath:
    """Resolved path and identity for one reusable student feature artifact."""

    root: Path
    artifact_id: str
    contract: dict[str, Any]


@dataclass(frozen=True)
class ArtifactPaths:
    """Resolved representation-specific cache roots and identifiers."""

    feature_root: Path
    affinity_root: Path
    bundle_root: Path
    feature_artifact_id: str
    affinity_artifact_id: str
    bundle_artifact_id: str
    feature_contract: dict[str, Any]
    affinity_contract: dict[str, Any]


def feature_representation_metadata(student: StudentSpec) -> dict[str, Any] | None:
    """Return contract fields specific to non-final student representations."""
    if student.transformer_block_index is None:
        return None
    return {
        "transformer_block_index": int(student.transformer_block_index),
        "hidden_state_index": int(student.transformer_block_index) + 1,
        "attachment_point": "post_mlp_residual",
        "prefix_tokens_removed": 1,
        "includes_cls": False,
        "post_layernorm_applied": False,
        "visual_projection_applied": False,
        "pooling": "none",
        "token_sampling": "all_spatial_patches",
        "extraction_dtype": "float32",
    }


def resolve_feature_artifact_path(
    *,
    student: StudentSpec,
    artifact_root: str | Path,
    geometry: str,
    feature_root: str | Path | None = None,
) -> FeatureArtifactPath:
    """Resolve a student feature artifact without requiring a teacher."""
    contract_kwargs = {
        "student_key": student.key,
        "model_id": student.model_id,
        "revision": student.revision,
        "adapter": student.adapter,
        "image_size": student.input_size,
        "geometry": geometry,
        "patch_size": student.patch_size,
        "token_order": student.token_order,
        "normalization": student.normalization,
        "feature_space": student.feature_space,
        "feature_dim": student.feature_dim,
        "representation_metadata": feature_representation_metadata(student),
        "consumer_model_id": student.consumer_model_id,
        "consumer_revision": student.consumer_revision,
    }
    contract = feature_artifact_contract(**contract_kwargs)
    artifact_id = feature_artifact_id(**contract_kwargs)
    root = (
        Path(feature_root)
        if feature_root is not None
        else Path(artifact_root) / "cache" / "features" / artifact_id
    )
    return FeatureArtifactPath(
        root=root,
        artifact_id=artifact_id,
        contract=contract,
    )


def resolve_artifact_paths(
    *,
    pair: ValidatedModelPair,
    artifact_root: str | Path,
    geometry: str,
    feature_root: str | Path | None = None,
    affinity_root: str | Path | None = None,
    bundle_root: str | Path | None = None,
    affinity_threshold: float | None = None,
) -> ArtifactPaths:
    """Resolve separate feature, affinity, and bundle roots from one pair."""
    image_size = pair.input_size[0]
    feature = resolve_feature_artifact_path(
        student=pair.student,
        artifact_root=artifact_root,
        geometry=geometry,
        feature_root=feature_root,
    )
    affinity_contract = affinity_artifact_contract(
        teacher_key=pair.teacher.key,
        model_id=pair.teacher.model_id,
        revision=pair.teacher.revision,
        adapter=pair.teacher.adapter,
        family=pair.teacher.family,
        signal=pair.affinity_signal,
        image_size=image_size,
        geometry=geometry,
        patch_size=pair.teacher.patch_size,
        token_order=pair.teacher.token_order,
        normalization=pair.teacher.normalization,
        threshold=affinity_threshold,
    )
    affinity_id = affinity_artifact_id(
        teacher_key=pair.teacher.key,
        model_id=pair.teacher.model_id,
        revision=pair.teacher.revision,
        adapter=pair.teacher.adapter,
        family=pair.teacher.family,
        signal=pair.affinity_signal,
        image_size=image_size,
        geometry=geometry,
        patch_size=pair.teacher.patch_size,
        token_order=pair.teacher.token_order,
        normalization=pair.teacher.normalization,
        threshold=affinity_threshold,
    )
    bundle_id = bundle_artifact_id(feature.artifact_id, affinity_id)
    cache_root = Path(artifact_root) / "cache"
    resolved_affinity_root = (
        Path(affinity_root)
        if affinity_root is not None
        else cache_root / "affinities" / affinity_id
    )
    resolved_bundle_root = (
        Path(bundle_root)
        if bundle_root is not None
        else cache_root / "bundles" / bundle_id
    )
    return ArtifactPaths(
        feature_root=feature.root,
        affinity_root=resolved_affinity_root,
        bundle_root=resolved_bundle_root,
        feature_artifact_id=feature.artifact_id,
        affinity_artifact_id=affinity_id,
        bundle_artifact_id=bundle_id,
        feature_contract=feature.contract,
        affinity_contract=affinity_contract,
    )


def source_shard_records(shard_paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Return ordered path/stat records used to fingerprint source shards."""
    records: list[dict[str, Any]] = []
    for shard_path in shard_paths:
        resolved = shard_path.resolve()
        stat = resolved.stat()
        records.append(
            {
                "path": str(resolved),
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )
    return records


def build_alignment_fields(
    *,
    dataset: str,
    split: str,
    shard_fingerprint: str,
    num_images: int,
    keys: Iterable[str],
    shared_preprocessing: dict[str, Any],
    patch_grid: tuple[int, int],
    token_order: str,
) -> dict[str, Any]:
    """Build the exact fields that must match between feature and affinity caches."""
    key_list = [str(key) for key in keys]
    return {
        "dataset": dataset,
        "split": split,
        "shard_fingerprint": shard_fingerprint,
        "num_images": int(num_images),
        "ordered_keys_sha256": compute_ordered_keys_sha256(key_list),
        "shared_preprocessing": shared_preprocessing,
        "patch_grid": [int(patch_grid[0]), int(patch_grid[1])],
        "token_order": token_order,
    }


def alignment_hash(fields: dict[str, Any]) -> str:
    """Hash a complete split alignment contract."""
    return compute_alignment_hash(fields)


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """Atomically publish JSON by replacing a sibling temporary file."""
    final_path = Path(path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = final_path.with_name(f".{final_path.name}.{uuid4().hex}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    temporary_path.replace(final_path)
