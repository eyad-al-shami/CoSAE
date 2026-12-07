import hashlib
import json
from collections.abc import Iterable
from typing import Any


SHARED_PREPROCESSING_SCHEMA_VERSION = 1
SHARED_RESIZE_INTERPOLATION = "bicubic"
SHARED_RESIZE_ANTIALIAS = True


def safe_path_name(name: str) -> str:
    """Return a filesystem-safe model name."""
    return name.replace("/", "__")


def canonical_sha256(value: Any) -> str:
    """Hash a JSON-compatible value using one deterministic serialization."""
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ordered_keys_sha256(keys: Iterable[str]) -> str:
    """Hash an ordered sequence without delimiter ambiguity."""
    digest = hashlib.sha256()
    digest.update(b"spatial-sae-ordered-keys-v1\0")
    for key in keys:
        encoded = str(key).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
        digest.update(encoded)
    return digest.hexdigest()


def _artifact_id(prefix: str, readable_name: str, contract: dict[str, Any]) -> str:
    """Build a readable artifact id backed by the complete contract hash."""
    return (
        f"{prefix}__{safe_path_name(readable_name)}__{canonical_sha256(contract)[:16]}"
    )


def feature_artifact_contract(
    *,
    student_key: str,
    model_id: str,
    revision: str,
    adapter: str,
    image_size: int,
    geometry: str,
    patch_size: int,
    token_order: str,
    normalization: str,
    feature_space: str,
    feature_dim: int,
    representation_metadata: dict[str, Any] | None = None,
    consumer_model_id: str | None = None,
    consumer_revision: str | None = None,
) -> dict[str, Any]:
    """Return the complete, split-independent student feature contract."""
    student = {
        "registry_key": student_key,
        "model_id": model_id,
        "revision": revision,
        "adapter": adapter,
    }
    if (consumer_model_id is None) != (consumer_revision is None):
        raise ValueError("Consumer model id and revision must be provided together")
    if consumer_model_id is not None:
        student["consumer_model"] = {
            "model_id": consumer_model_id,
            "revision": consumer_revision,
        }

    representation = {
        "feature_space": feature_space,
        "feature_dim": int(feature_dim),
        "l2_normalized": False,
    }
    if representation_metadata:
        representation.update(representation_metadata)

    return {
        "student": student,
        "representation": representation,
        "shared_preprocessing": {
            "schema_version": SHARED_PREPROCESSING_SCHEMA_VERSION,
            "geometry": geometry,
            "interpolation": SHARED_RESIZE_INTERPOLATION,
            "antialias": SHARED_RESIZE_ANTIALIAS,
            "image_size": int(image_size),
            "pixel_range": "0_1_before_model_normalization",
            "model_normalization": normalization,
        },
        "spatial": {
            "patch_size": int(patch_size),
            "patch_grid": [
                int(image_size) // int(patch_size),
                int(image_size) // int(patch_size),
            ],
            "token_order": token_order,
        },
    }


def affinity_artifact_contract(
    *,
    teacher_key: str,
    model_id: str,
    revision: str,
    adapter: str,
    family: str,
    signal: str,
    image_size: int,
    geometry: str,
    patch_size: int,
    token_order: str,
    normalization: str,
    threshold: float | None,
) -> dict[str, Any]:
    """Return the complete, split-independent teacher affinity contract."""
    return {
        "teacher": {
            "registry_key": teacher_key,
            "model_id": model_id,
            "revision": revision,
            "adapter": adapter,
            "family": family,
        },
        "representation": {
            "signal": signal,
            "similarity": "cosine",
            "threshold": threshold,
            "symmetric": True,
        },
        "shared_preprocessing": {
            "schema_version": SHARED_PREPROCESSING_SCHEMA_VERSION,
            "geometry": geometry,
            "interpolation": SHARED_RESIZE_INTERPOLATION,
            "antialias": SHARED_RESIZE_ANTIALIAS,
            "image_size": int(image_size),
            "pixel_range": "0_1_before_model_normalization",
            "model_normalization": normalization,
        },
        "spatial": {
            "patch_size": int(patch_size),
            "patch_grid": [
                int(image_size) // int(patch_size),
                int(image_size) // int(patch_size),
            ],
            "token_order": token_order,
        },
    }


def feature_artifact_id(**contract_kwargs: Any) -> str:
    """Return the cache id for one student feature representation contract."""
    contract = feature_artifact_contract(**contract_kwargs)
    return _artifact_id(
        "features",
        str(contract["student"]["registry_key"]),
        contract,
    )


def affinity_artifact_id(**contract_kwargs: Any) -> str:
    """Return the cache id for one teacher affinity representation contract."""
    contract = affinity_artifact_contract(**contract_kwargs)
    teacher_key = str(contract["teacher"]["registry_key"])
    signal = str(contract["representation"]["signal"])
    return _artifact_id("affinity", f"{teacher_key}__{signal}", contract)


def bundle_artifact_id(feature_id: str, affinity_id: str) -> str:
    """Return a stable id for a validated feature/affinity pairing."""
    return _artifact_id(
        "bundle",
        f"{feature_id}__{affinity_id}",
        {"feature_artifact_id": feature_id, "affinity_artifact_id": affinity_id},
    )
