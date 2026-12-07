"""Validate an extraction request without loading model weights.

This command is intentionally CPU-only and safe to run on a Slurm login node.
It composes the normal Hydra configuration, applies the requested overrides,
and checks the resulting student/teacher pair against the curated registry.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from spatial_sae.data.artifacts import (
    ArtifactPaths,
    FeatureArtifactPath,
    resolve_artifact_paths,
    resolve_feature_artifact_path,
)
from spatial_sae.models.model_registry import (
    ModelRegistryError,
    StudentSpec,
    ValidatedModelPair,
    load_model_registry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
EXTRACTION_MODES = ("features", "affinities", "both")
DATA_SPLITS = ("train", "val", "all")
ARTIFACT_CHECKS = ("none", "features", "both")
OUTPUT_FORMATS = ("json", "lines")
_POSITIONAL_OVERRIDE_KEYS = ("activation_extraction.mode=", "data.split=")


def compose_extraction_config(
    mode: str,
    split: str,
    overrides: Sequence[str] = (),
) -> DictConfig:
    """Compose the project config for one extraction request."""
    if mode not in EXTRACTION_MODES:
        raise ModelRegistryError(
            f"Unknown extraction mode {mode!r}; expected one of {EXTRACTION_MODES}"
        )
    if split not in DATA_SPLITS:
        raise ModelRegistryError(
            f"Unknown data split {split!r}; expected one of {DATA_SPLITS}"
        )
    for override in overrides:
        if override.startswith(_POSITIONAL_OVERRIDE_KEYS):
            raise ModelRegistryError(
                "Pass extraction mode and data split as positional arguments, "
                f"not as the Hydra override {override!r}"
            )

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return compose(
            config_name="cc3m_clip_l14_tipsv2",
            overrides=[
                f"activation_extraction.mode={mode}",
                f"data.split={split}",
                *overrides,
            ],
        )


def validate_extraction_config(
    cfg: DictConfig,
    *,
    for_training: bool = False,
) -> StudentSpec | ValidatedModelPair:
    """Validate only the model fields needed by the selected extraction mode."""
    mode = str(cfg.activation_extraction.mode)
    split = str(cfg.data.split)
    if mode not in EXTRACTION_MODES:
        raise ModelRegistryError(
            f"Unknown extraction mode {mode!r}; expected one of {EXTRACTION_MODES}"
        )
    if split not in DATA_SPLITS:
        raise ModelRegistryError(
            f"Unknown data split {split!r}; expected one of {DATA_SPLITS}"
        )

    geometry = str(cfg.data.preprocessing.geometry)
    if geometry != "resize_shortest_edge_center_crop":
        raise ModelRegistryError(
            "Shared preprocessing geometry must be 'resize_shortest_edge_center_crop'"
        )
    forward_batch_size = OmegaConf.select(
        cfg, "activation_extraction.forward_batch_size"
    )
    if forward_batch_size is None:
        forward_batch_size = OmegaConf.select(cfg, "data.batch_size")
    if (
        isinstance(forward_batch_size, bool)
        or not isinstance(forward_batch_size, int)
        or forward_batch_size <= 0
    ):
        raise ModelRegistryError(
            "activation_extraction.forward_batch_size must be a positive integer"
        )

    registry_path = Path(str(cfg.model_registry_path))
    if not registry_path.is_absolute():
        registry_path = PROJECT_ROOT / registry_path
    registry = load_model_registry(registry_path)
    student_key = str(cfg.image_encoder.registry_key)

    if mode == "features":
        student = registry.validate_student(student_key, input_size=None)
        if student.adapter == "clip_hidden_state":
            reference_root = _optional_path(
                cfg, "activation_extraction.alignment_reference_dir"
            )
            if reference_root is None:
                raise ModelRegistryError(
                    "CLIP hidden-state extraction requires "
                    "activation_extraction.alignment_reference_dir"
                )
            shards_per_checkpoint = OmegaConf.select(
                cfg, "activation_extraction.shards_per_checkpoint"
            )
            if (
                isinstance(shards_per_checkpoint, bool)
                or not isinstance(shards_per_checkpoint, int)
                or shards_per_checkpoint <= 0
            ):
                raise ModelRegistryError(
                    "activation_extraction.shards_per_checkpoint must be "
                    "a positive integer"
                )
            splits = ("train", "val") if split == "all" else (split,)
            for selected_split in splits:
                manifest_path = Path(reference_root) / selected_split / "manifest.json"
                keys_path = Path(reference_root) / selected_split / "keys.json"
                if not manifest_path.is_file() or not keys_path.is_file():
                    raise ModelRegistryError(
                        "Alignment reference is incomplete for "
                        f"{selected_split}: {Path(reference_root) / selected_split}"
                    )
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    raise ModelRegistryError(
                        f"Could not read alignment reference {manifest_path}: {error}"
                    ) from error
                if not isinstance(manifest, dict):
                    raise ModelRegistryError(
                        f"Alignment reference must be a JSON object: {manifest_path}"
                    )
                expected = {
                    "status": "complete",
                    "artifact_type": "affinity",
                    "teacher_key": "dinov2_base",
                    "teacher_signal": "raw_last_v_cosine",
                    "patch_grid": list(student.grid_size),
                    "token_order": student.token_order,
                }
                for field, value in expected.items():
                    if manifest.get(field) != value:
                        raise ModelRegistryError(
                            f"Alignment reference has {field}="
                            f"{manifest.get(field)!r}; expected {value!r}"
                        )
        return student

    pair = registry.validate_pair(
        student_key=student_key,
        teacher_key=str(cfg.teacher_model.registry_key),
        affinity_signal=str(cfg.activation_extraction.affinity_signal),
        input_size=None,
    )
    if pair.student.adapter == "clip_hidden_state" and not for_training:
        raise ModelRegistryError(
            "CLIP hidden-state extraction must use mode=features and reuse "
            "the existing DINOv2 affinity artifact"
        )
    if OmegaConf.select(cfg, "activation_extraction.affinity_threshold") is not None:
        raise ModelRegistryError(
            "New affinity artifacts must remain raw: set "
            "activation_extraction.affinity_threshold=null and apply thresholds "
            "during SAE training"
        )
    return pair


def resolve_artifacts(
    cfg: DictConfig,
    validated: StudentSpec | ValidatedModelPair,
) -> FeatureArtifactPath | ArtifactPaths:
    """Resolve only the artifact identities needed by the selected mode."""
    if str(cfg.activation_extraction.mode) == "features":
        student = (
            validated.student
            if isinstance(validated, ValidatedModelPair)
            else validated
        )
        return resolve_feature_artifact_path(
            student=student,
            artifact_root=str(cfg.activation_extraction.artifact_root),
            geometry=str(cfg.data.preprocessing.geometry),
            feature_root=_optional_path(cfg, "activation_extraction.feature_cache_dir"),
        )
    if not isinstance(validated, ValidatedModelPair):
        raise ModelRegistryError("Affinity extraction requires a validated model pair")
    return resolve_artifact_paths(
        pair=validated,
        artifact_root=str(cfg.activation_extraction.artifact_root),
        geometry=str(cfg.data.preprocessing.geometry),
        feature_root=_optional_path(cfg, "activation_extraction.feature_cache_dir"),
        affinity_root=_optional_path(cfg, "activation_extraction.affinity_cache_dir"),
        bundle_root=_optional_path(cfg, "activation_extraction.bundle_cache_dir"),
        affinity_threshold=None,
    )


def require_training_artifacts(
    paths: FeatureArtifactPath | ArtifactPaths,
    validated: StudentSpec | ValidatedModelPair,
    requirement: str,
) -> None:
    """Require complete expected manifests for both training splits."""
    if requirement not in ARTIFACT_CHECKS:
        raise ModelRegistryError(
            f"Unknown artifact check {requirement!r}; expected one of {ARTIFACT_CHECKS}"
        )
    if requirement == "none":
        return
    if requirement == "both" and (
        not isinstance(paths, ArtifactPaths)
        or not isinstance(validated, ValidatedModelPair)
    ):
        raise ModelRegistryError(
            "Feature-only preflight cannot check spatial artifacts; "
            "use extraction mode 'both' or 'affinities'"
        )

    student = (
        validated.student if isinstance(validated, ValidatedModelPair) else validated
    )
    feature_root = (
        paths.feature_root if isinstance(paths, ArtifactPaths) else paths.root
    )
    feature_id = (
        paths.feature_artifact_id
        if isinstance(paths, ArtifactPaths)
        else paths.artifact_id
    )

    for split in ("train", "val"):
        feature_manifest = _read_expected_manifest(
            feature_root / split / "manifest.json",
            artifact_type="features",
            artifact_id=feature_id,
            split=split,
        )
        if feature_manifest.get("student_key") != student.key:
            raise ModelRegistryError(
                f"Feature manifest for {split} does not match student {student.key!r}"
            )
        if feature_manifest.get("feature_dim") != student.feature_dim:
            raise ModelRegistryError(
                f"Feature manifest for {split} does not match feature dimension "
                f"{student.feature_dim}"
            )

        if requirement != "both":
            continue
        affinity_manifest = _read_expected_manifest(
            paths.affinity_root / split / "manifest.json",
            artifact_type="affinity",
            artifact_id=paths.affinity_artifact_id,
            split=split,
        )
        if affinity_manifest.get("teacher_key") != validated.teacher.key:
            raise ModelRegistryError(
                f"Affinity manifest for {split} does not match teacher "
                f"{validated.teacher.key!r}"
            )
        if affinity_manifest.get("teacher_signal") != validated.affinity_signal:
            raise ModelRegistryError(
                f"Affinity manifest for {split} does not match signal "
                f"{validated.affinity_signal!r}"
            )
        if feature_manifest.get("alignment_hash") != affinity_manifest.get(
            "alignment_hash"
        ):
            raise ModelRegistryError(
                f"Feature and affinity manifests are not sample-aligned for {split}"
            )


def _read_expected_manifest(
    path: Path,
    *,
    artifact_type: str,
    artifact_id: str,
    split: str,
) -> dict:
    if not path.is_file():
        raise ModelRegistryError(
            f"Required {artifact_type} manifest is missing: {path}"
        )
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelRegistryError(
            f"Could not read artifact manifest {path}: {error}"
        ) from error
    if not isinstance(manifest, dict):
        raise ModelRegistryError(f"Artifact manifest must contain an object: {path}")
    expected = {
        "schema_version": 2,
        "status": "complete",
        "artifact_type": artifact_type,
        "artifact_id": artifact_id,
        "split": split,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ModelRegistryError(
                f"Artifact manifest {path} has {field}={manifest.get(field)!r}; "
                f"expected {value!r}"
            )
    return manifest


def _optional_path(cfg: DictConfig, key: str) -> str | None:
    value = OmegaConf.select(cfg, key)
    return None if value in (None, "") else str(value)


def build_parser() -> argparse.ArgumentParser:
    """Build the small wrapper CLI around Hydra composition."""
    parser = argparse.ArgumentParser(
        description="Validate a Spatial SAE extraction model pair before loading weights."
    )
    parser.add_argument("mode", choices=EXTRACTION_MODES)
    parser.add_argument("split", choices=DATA_SPLITS)
    parser.add_argument(
        "--check-artifacts",
        choices=ARTIFACT_CHECKS,
        default="none",
        help="Require train/val feature manifests, or feature and affinity manifests.",
    )
    parser.add_argument(
        "--output-format",
        choices=OUTPUT_FORMATS,
        default="json",
        help="Use fixed-order lines for safe consumption by shell launchers.",
    )
    parser.add_argument(
        "--for-training",
        action="store_true",
        help=(
            "Validate a feature/affinity pair for SAE training without allowing "
            "combined hidden-state affinity extraction."
        ),
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional Hydra overrides, for example image_encoder.registry_key=clip_l14_224",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the request and print its resolved, model-free contract."""
    args = build_parser().parse_args(argv)
    try:
        cfg = compose_extraction_config(args.mode, args.split, args.overrides)
        validated = validate_extraction_config(cfg, for_training=args.for_training)
        paths = resolve_artifacts(cfg, validated)
        require_training_artifacts(paths, validated, args.check_artifacts)
    except ModelRegistryError as error:
        print(f"Preflight rejected: {error}", file=sys.stderr)
        return 2

    student = (
        validated.student if isinstance(validated, ValidatedModelPair) else validated
    )
    payload = {
        "status": "valid",
        "mode": str(cfg.activation_extraction.mode),
        "split": str(cfg.data.split),
        "student_key": student.key,
        "student_model": student.model_id,
        "feature_dim": student.feature_dim,
        "input_size": [student.input_size, student.input_size],
        "grid_size": list(student.grid_size),
        "num_patches": student.grid_size[0] * student.grid_size[1],
    }
    if isinstance(validated, ValidatedModelPair):
        payload.update(
            {
                "teacher_key": validated.teacher.key,
                "teacher_model": validated.teacher.model_id,
                "affinity_signal": validated.affinity_signal,
                "feature_artifact_id": paths.feature_artifact_id,
                "feature_root": str(paths.feature_root),
                "affinity_artifact_id": paths.affinity_artifact_id,
                "affinity_root": str(paths.affinity_root),
                "bundle_artifact_id": paths.bundle_artifact_id,
                "bundle_root": str(paths.bundle_root),
            }
        )
        line_fields = (
            "student_key",
            "teacher_key",
            "affinity_signal",
            "feature_dim",
            "feature_artifact_id",
            "feature_root",
            "affinity_artifact_id",
            "affinity_root",
            "bundle_artifact_id",
            "bundle_root",
        )
    else:
        payload.update(
            {
                "feature_artifact_id": paths.artifact_id,
                "feature_root": str(paths.root),
            }
        )
        line_fields = (
            "student_key",
            "feature_dim",
            "feature_artifact_id",
            "feature_root",
        )

    if args.output_format == "json":
        print(json.dumps(payload, sort_keys=True))
    else:
        values = [str(payload[field]) for field in line_fields]
        if any("\n" in value or "\r" in value for value in values):
            print(
                "Preflight rejected: resolved output contains a newline",
                file=sys.stderr,
            )
            return 2
        print("\n".join(values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
