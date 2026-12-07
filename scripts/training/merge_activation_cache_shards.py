"""Merge independently extracted activation-cache shards.

Each extraction job writes a complete cache fragment with the normal
``features.dat``, ``affinity.dat``, keys, metadata, and manifest files. This
script concatenates those fragments in shard-index order and atomically
publishes one ``train`` split compatible with ``ActivationsAndAffinity``.

Usage:
    python scripts/training/merge_activation_cache_shards.py \
        STAGING_ROOT OUTPUT_CACHE_ROOT NUM_SHARDS
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from omegaconf import DictConfig


ARRAY_FILES = {
    "features": "features.dat",
    "affinity": "affinity.dat",
}
COMPATIBILITY_FIELDS = (
    "batch_size",
    "preprocessing",
    "student_model",
    "feature_space",
    "feature_dim",
    "l2_normalized",
    "teacher_model",
    "affinity_source",
    "affinity_threshold",
    "save_affinity",
    "dtype",
    "teacher_grid_size",
)
COPY_BUFFER_BYTES = 16 * 1024 * 1024


def parse_args() -> argparse.Namespace:
    """Parse staging, destination, and extraction-shard count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging_root", type=Path)
    parser.add_argument("output_cache_root", type=Path)
    parser.add_argument("num_shards", type=int)
    parser.add_argument(
        "--registered-config",
        help="Hydra configuration for separate schema-v2 feature/affinity artifacts.",
    )
    parser.add_argument("--split", choices=("train", "val"), default="train")
    return parser.parse_args()


def read_mapping(path: Path) -> dict[str, object]:
    """Read a JSON object from ``path``."""
    with path.open(encoding="utf-8") as input_file:
        value = json.load(input_file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def shard_split_dir(
    staging_root: Path,
    cache_name: str,
    shard_index: int,
) -> Path:
    """Return the normal training split written by one extraction task."""
    return (
        staging_root / f"part_{shard_index:04d}" / "activations" / cache_name / "train"
    )


def read_array_metadata(path: Path) -> tuple[tuple[int, ...], np.dtype]:
    """Read and validate one raw-array metadata file."""
    metadata = read_mapping(path)
    shape = tuple(int(value) for value in metadata["shape"])
    dtype = np.dtype(metadata["dtype"])
    if not shape or any(size < 1 for size in shape):
        raise ValueError(f"Invalid array shape in {path}: {shape}")
    return shape, dtype


def validate_array(
    split_dir: Path,
    manifest: dict[str, object],
    array_name: str,
) -> tuple[tuple[int, ...], np.dtype]:
    """Validate one shard array against its metadata and manifest."""
    file_name = ARRAY_FILES[array_name]
    data_path = split_dir / file_name
    shape, dtype = read_array_metadata(split_dir / f"{file_name}.meta")
    manifest_shape = tuple(manifest[f"{array_name}_shape"])
    if shape != manifest_shape:
        raise ValueError(f"Manifest shape differs from metadata: {data_path}")
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if data_path.stat().st_size != expected_bytes:
        raise ValueError(f"Raw array has the wrong byte size: {data_path}")
    return shape, dtype


def validate_shard(split_dir: Path) -> dict[str, object]:
    """Validate one complete extraction shard and return its manifest."""
    manifest = read_mapping(split_dir / "manifest.json")
    if manifest.get("split") != "train":
        raise ValueError(f"Expected a training shard: {split_dir}")
    if manifest.get("save_affinity") is not True:
        raise ValueError(f"Training shard has no affinity cache: {split_dir}")

    features_shape, _ = validate_array(split_dir, manifest, "features")
    affinity_shape, _ = validate_array(split_dir, manifest, "affinity")
    num_images = int(manifest["num_images"])
    if features_shape[0] != num_images or affinity_shape[0] != num_images:
        raise ValueError(f"Shard image counts disagree: {split_dir}")
    if features_shape[1] != affinity_shape[1] or affinity_shape[1] != affinity_shape[2]:
        raise ValueError(f"Shard patch dimensions disagree: {split_dir}")

    with (split_dir / "keys.json").open(encoding="utf-8") as keys_file:
        keys = json.load(keys_file)
    if not isinstance(keys, list) or len(keys) != num_images:
        raise ValueError(f"Shard keys have the wrong length: {split_dir}")
    return manifest


def require_compatible(
    reference: dict[str, object],
    candidate: dict[str, object],
) -> None:
    """Require two extraction manifests to describe the same cache."""
    for field in COMPATIBILITY_FIELDS:
        if reference.get(field) != candidate.get(field):
            raise ValueError(f"Extraction shards differ for manifest field {field!r}")
    for array_name in ARRAY_FILES:
        reference_shape = tuple(reference[f"{array_name}_shape"])
        candidate_shape = tuple(candidate[f"{array_name}_shape"])
        if reference_shape[1:] != candidate_shape[1:]:
            raise ValueError(f"Extraction shards differ for {array_name} shape")


def concatenate_files(
    shard_dirs: list[Path],
    file_name: str,
    destination: Path,
) -> None:
    """Concatenate one raw cache file from every shard in order."""
    with destination.open("wb") as output_file:
        for split_dir in shard_dirs:
            with (split_dir / file_name).open("rb") as input_file:
                shutil.copyfileobj(input_file, output_file, COPY_BUFFER_BYTES)


def merge_keys(shard_dirs: list[Path], destination: Path) -> int:
    """Concatenate shard keys and return their total count."""
    merged_keys: list[object] = []
    for split_dir in shard_dirs:
        with (split_dir / "keys.json").open(encoding="utf-8") as input_file:
            merged_keys.extend(json.load(input_file))
    with destination.open("w", encoding="utf-8") as output_file:
        json.dump(merged_keys, output_file)
    return len(merged_keys)


def build_merged_manifest(
    manifests: list[dict[str, object]],
) -> dict[str, object]:
    """Build one training manifest with globally adjusted batch offsets."""
    merged = dict(manifests[0])
    total_images = sum(int(manifest["num_images"]) for manifest in manifests)
    merged["num_images_expected"] = total_images
    merged["num_images"] = total_images
    merged["features_shape"] = [
        total_images,
        *list(manifests[0]["features_shape"])[1:],
    ]
    merged["affinity_shape"] = [
        total_images,
        *list(manifests[0]["affinity_shape"])[1:],
    ]
    merged["shard_pattern"] = [manifest["shard_pattern"] for manifest in manifests]
    merged["extraction_shards"] = [
        {
            "index": index,
            "shard_pattern": manifest["shard_pattern"],
            "num_images": int(manifest["num_images"]),
        }
        for index, manifest in enumerate(manifests)
    ]

    merged_batches = []
    image_offset = 0
    for extraction_index, manifest in enumerate(manifests):
        for batch in manifest["batches"]:
            merged_batch = dict(batch)
            merged_batch["batch_idx"] = len(merged_batches)
            merged_batch["start_idx"] = int(batch["start_idx"]) + image_offset
            merged_batch["end_idx"] = int(batch["end_idx"]) + image_offset
            merged_batch["extraction_shard"] = extraction_index
            merged_batches.append(merged_batch)
        image_offset += int(manifest["num_images"])
    merged["batches"] = merged_batches
    return merged


def write_array_metadata(
    destination: Path,
    shape: list[int],
    dtype: np.dtype,
) -> None:
    """Write metadata for one merged raw array."""
    metadata = {"shape": shape, "dtype": dtype.name}
    with destination.open("w", encoding="utf-8") as output_file:
        json.dump(metadata, output_file, indent=2)


def merge_cache_shards(
    staging_root: Path,
    output_cache_root: Path,
    num_shards: int,
) -> Path:
    """Merge staged training shards and atomically publish the final split."""
    if num_shards < 2:
        raise ValueError("num_shards must be greater than one")
    shard_dirs = [
        shard_split_dir(staging_root, output_cache_root.name, index)
        for index in range(num_shards)
    ]
    manifests = [validate_shard(split_dir) for split_dir in shard_dirs]
    for manifest in manifests[1:]:
        require_compatible(manifests[0], manifest)

    final_split_dir = output_cache_root / "train"
    temporary_dir = output_cache_root / ".train.merge_in_progress"
    if final_split_dir.exists():
        raise FileExistsError(f"Final training split already exists: {final_split_dir}")
    if temporary_dir.exists():
        raise FileExistsError(f"Incomplete merge already exists: {temporary_dir}")
    output_cache_root.mkdir(parents=True, exist_ok=True)
    temporary_dir.mkdir()

    merged_manifest = build_merged_manifest(manifests)
    for array_name, file_name in ARRAY_FILES.items():
        concatenate_files(shard_dirs, file_name, temporary_dir / file_name)
        _, dtype = read_array_metadata(shard_dirs[0] / f"{file_name}.meta")
        write_array_metadata(
            temporary_dir / f"{file_name}.meta",
            list(merged_manifest[f"{array_name}_shape"]),
            dtype,
        )
        validate_array(temporary_dir, merged_manifest, array_name)

    key_count = merge_keys(shard_dirs, temporary_dir / "keys.json")
    if key_count != merged_manifest["num_images"]:
        raise ValueError("Merged key count differs from the merged image count")
    with (temporary_dir / "manifest.json").open("w", encoding="utf-8") as output_file:
        json.dump(merged_manifest, output_file, indent=2)

    temporary_dir.rename(final_split_dir)
    print(
        f"Merged {num_shards} shards and {key_count} images into {final_split_dir}",
        flush=True,
    )
    return final_split_dir


def _copy_registered_array(
    shard_dirs: list[Path], file_name: str, destination: Path
) -> None:
    """Copy float16 fragments in row order, rejecting non-finite saved values."""
    with destination.open("xb") as output:
        for index, shard_dir in enumerate(shard_dirs):
            shape, dtype = read_array_metadata(shard_dir / f"{file_name}.meta")
            if dtype != np.dtype("float16"):
                raise ValueError(f"Expected float16 cache: {shard_dir}")
            array = np.memmap(shard_dir / file_name, mode="r", dtype=dtype, shape=shape)
            for start in range(0, shape[0], 32):
                block = np.asarray(array[start : start + 32])
                if not np.isfinite(block).all():
                    raise ValueError(f"Non-finite {file_name} values in {shard_dir}")
                block.tofile(output)
            del array
            print(
                f"Copied {file_name} fragment {index + 1}/{len(shard_dirs)}", flush=True
            )


def merge_registered_cache_shards(
    staging_root: Path, cfg: DictConfig, num_shards: int
) -> dict[str, Path]:
    """Publish aligned schema-v2 artifacts from one fragment per source tar.

    ``cfg`` selects the registered pair, full source shard pattern, one split,
    and final artifact root. Workers must use the same config and write into
    ``STAGING_ROOT/SPLIT/part_NNNN``. No files are overwritten or deleted.
    Returns the final feature and affinity roots accepted by the shared trainer.
    """
    from scripts.training.extract_registered_activations import FeatureExtractor
    from scripts.training.preflight_model_pair import (
        resolve_artifacts,
        validate_extraction_config,
    )
    from spatial_sae.data.artifacts import (
        alignment_hash,
        atomic_write_json,
        build_alignment_fields,
        resolve_artifact_paths,
        source_shard_records,
    )
    from spatial_sae.data.cc3m import expand_shard_paths
    from spatial_sae.data.registered_activations import ActivationsAndAffinity
    from spatial_sae.utils.artifact_utils import canonical_sha256

    split = str(cfg.data.split)
    if split not in {"train", "val"} or cfg.activation_extraction.mode != "both":
        raise ValueError("Registered merge requires mode=both and split=train or val")
    pair = validate_extraction_config(cfg)
    paths = resolve_artifacts(cfg, pair)
    sources = expand_shard_paths(str(cfg.data.shards[split]))
    if num_shards < 1 or len(sources) != num_shards:
        raise ValueError("Fragment count must equal the configured source shard count")
    source_records = source_shard_records(sources)
    roots = {"features": paths.feature_root, "affinity": paths.affinity_root}
    temporary = {
        name: root / f".{split}.merge_in_progress" for name, root in roots.items()
    }
    for name, root in roots.items():
        if (root / split).exists() or temporary[name].exists():
            raise FileExistsError(f"Final or incomplete merge already exists: {root}")

    manifests = {name: [] for name in roots}
    directories = {name: [] for name in roots}
    keys: list[str] = []
    for index, source_record in enumerate(source_records):
        fragment = resolve_artifact_paths(
            pair=pair,
            artifact_root=staging_root / split / f"part_{index:04d}",
            geometry=str(cfg.data.preprocessing.geometry),
        )
        dataset = ActivationsAndAffinity(
            split=split,
            feature_root=fragment.feature_root,
            affinity_root=fragment.affinity_root,
        )
        for name, manifest, root, contract, artifact_id in (
            (
                "features",
                dataset.feature_manifest,
                fragment.feature_root,
                paths.feature_contract,
                paths.feature_artifact_id,
            ),
            (
                "affinity",
                dataset.affinity_manifest,
                fragment.affinity_root,
                paths.affinity_contract,
                paths.affinity_artifact_id,
            ),
        ):
            if (
                manifest["artifact_contract"] != contract
                or manifest["artifact_id"] != artifact_id
            ):
                raise ValueError(f"Wrong {name} model contract in fragment {index}")
            if manifest["source_shards"] != [source_record]:
                raise ValueError(f"Wrong or changed source shard in fragment {index}")
            if manifests[name]:
                for field in (
                    "dataset",
                    "shared_preprocessing",
                    "batch_size",
                    "num_workers",
                    "forward_batch_size",
                    "partial_batches",
                ):
                    if manifest[field] != manifests[name][0][field]:
                        raise ValueError(f"Fragments disagree on {field}")
            manifests[name].append(manifest)
            directories[name].append(root / split)
        keys.extend(dataset.keys)
        del dataset
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate image keys across extraction fragments")

    reference = manifests["features"][0]
    alignment = build_alignment_fields(
        dataset=reference["dataset"],
        split=split,
        shard_fingerprint=canonical_sha256(source_records),
        num_images=len(keys),
        keys=keys,
        shared_preprocessing=reference["shared_preprocessing"],
        patch_grid=pair.grid_size,
        token_order=pair.student.token_order,
    )
    for name, file_name in ARRAY_FILES.items():
        temporary[name].mkdir(parents=True, exist_ok=False)
        _copy_registered_array(
            directories[name], file_name, temporary[name] / file_name
        )
        merged = dict(manifests[name][0])
        shape = [len(keys), *merged["storage"]["shape"][1:]]
        merged.update(alignment)
        merged.update(
            alignment_fields=alignment,
            alignment_hash=alignment_hash(alignment),
            source_shards=source_records,
            shard_pattern=str(cfg.data.shards[split]),
            num_images_expected=len(keys),
            num_batches=sum(m["num_batches"] for m in manifests[name]),
            num_forward_batches=sum(m["num_forward_batches"] for m in manifests[name]),
            storage=FeatureExtractor._publish_storage_metadata(
                temporary[name] / file_name, tuple(shape)
            ),
            parallel_extraction={
                "num_shards": num_shards,
                "staging_root": str(staging_root),
                "fragment_manifest_hashes": [
                    canonical_sha256(m) for m in manifests[name]
                ],
                "all_saved_values_finite": True,
            },
        )
        merged[f"{name}_shape"] = shape
        atomic_write_json(temporary[name] / "keys.json", keys)
        atomic_write_json(temporary[name] / "manifest.json", merged)
    for name, root in roots.items():
        temporary[name].rename(root / split)
    dataset = ActivationsAndAffinity(
        split=split,
        feature_root=paths.feature_root,
        affinity_root=paths.affinity_root,
    )
    if len(dataset) != len(keys):
        raise ValueError("Published cache image count does not match merged keys")
    print(f"Verified {split}: {len(keys)} images, {num_shards} shards", flush=True)
    return roots


def main() -> None:
    """Merge the cache shards selected on the command line."""
    args = parse_args()
    if args.registered_config:
        from hydra import compose, initialize_config_dir

        config_dir = Path(__file__).resolve().parents[2] / "config"
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            cfg = compose(
                config_name=args.registered_config,
                overrides=[
                    f"data.split={args.split}",
                    f"activation_extraction.artifact_root={args.output_cache_root}",
                ],
            )
        merge_registered_cache_shards(args.staging_root, cfg, args.num_shards)
    else:
        if args.split != "train":
            raise ValueError("Legacy merge supports only train")
        merge_cache_shards(args.staging_root, args.output_cache_root, args.num_shards)


if __name__ == "__main__":
    main()
