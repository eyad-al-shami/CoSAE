"""Shared checkpoint, cache and scoring functions for supervised linear probes."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import Tensor
from dictionary_learning.trainers.matryoshka_batch_top_k import MatryoshkaBatchTopKSAE
from scripts.evaluation.classification.train_linear_probe import (
    ImageNetActivationDataset,
)

MODEL_NAME = "openai/clip-vit-base-patch16"
CLIP_REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
IMAGE_COUNT = 50000
CLASS_COUNT = 1000
SAE_BATCH_SIZE = 1024
SEEDS = {42, 43, 44, 45}
FAMILIES = {
    "plain_ef8_k20_fraction_1": "Vanilla MSAE",
    "monoloss_weight_10": "MonoLoss MSAE",
    "spatial_weight_10": "CoSAE",
}
MARGIN03_FAMILY = "spatial_mneg0.3_weight10"
WEIGHT8_FAMILY = "spatial_weight_8"


def validate_study_models(records: list[dict]) -> None:
    """Require one checkpoint for each paper family and each of four seeds."""
    pairs = [(row["family"], row["seed"]) for row in records]
    required = {(family, seed) for family in FAMILIES for seed in SEEDS}
    if len(pairs) != len(set(pairs)) or set(pairs) != required:
        raise ValueError("Expected twelve distinct paper checkpoints, seeds 42-45")


def read_json(path: Path) -> dict:
    """Read a UTF-8 JSON document."""
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    """Write finite JSON, refusing to overwrite an existing result."""
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha256(path: Path) -> str:
    """Hash an input file without loading it entirely into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized_rows(values: Tensor) -> Tensor:
    """L2-normalize finite, nonzero rows without hiding undefined cosines."""
    norms = values.norm(dim=-1, keepdim=True)
    if not torch.isfinite(values).all() or not (norms > 0).all():
        raise ValueError("Classification requires finite, nonzero vectors")
    return values / norms


def reconstruct(sae: MatryoshkaBatchTopKSAE, patches: Tensor) -> Tensor:
    """Decode the full BatchTopK code across all patches in this image batch.

    The checkpoint's k is used. Threshold inference and residual add-back are
    deliberately absent. This preserves the existing R2 inference convention.
    """
    flat = patches.reshape(-1, patches.shape[-1])
    codes = sae.encode(flat, use_threshold=False)
    return sae.decode(codes).reshape_as(patches)


def classification_scores(predictions: np.ndarray, labels: np.ndarray) -> dict:
    """Compute sample-weighted top-1/top-5 fractions and per-class accuracy.

    ``predictions`` contains five class indices per image in descending score
    order. No averaging over batches or exclusion of the final batch is used.
    """
    if predictions.shape != (len(labels), 5) or len(labels) == 0:
        raise ValueError("Expected five predictions per nonempty labeled image")
    correct = predictions == labels[:, None]
    return {
        "num_images": len(labels),
        "top1": float(correct[:, 0].mean()),
        "top5": float(correct.any(axis=1).mean()),
        "per_class_top1": {
            str(int(label)): float(correct[labels == label, 0].mean())
            for label in np.unique(labels)
        },
    }


def validate_model(record: dict) -> dict:
    """Check paper settings and freeze checkpoint/config hashes in one record."""
    checkpoint = Path(record["checkpoint"])
    config_path = checkpoint.parent / "config.json"
    trainer = read_json(config_path)["trainer"]
    expected = {
        "lm_name": MODEL_NAME,
        "activation_dim": 512,
        "dict_size": 4096,
        "k": 20,
        "seed": record["seed"],
        "group_sizes": [256, 512, 1024, 2304],
        "submodule_name": "clip_post_projection",
    }
    family = record["family"]
    if family in ("spatial_weight_10", MARGIN03_FAMILY, WEIGHT8_FAMILY):
        negative_margin = 0.3 if family == MARGIN03_FAMILY else 0.1
        spatial_weight = 8 if family == WEIGHT8_FAMILY else 10
        expected.update(
            lambda_spatial=spatial_weight,
            bce_margin=0.7,
            bce_negative_margin=negative_margin,
            affinity_gamma=0.2,
            spatial_representation="post_topk_ste",
            spatial_weighting="weighted_prefixes",
        )
        if trainer.get("spatial_include_last_group", False):
            raise ValueError("The all-shell ablation is not the paper model")
    elif family == "monoloss_weight_10":
        expected.update(lambda_mono=10, mono_mode="wprefix")
    elif family == "plain_ef8_k20_fraction_1":
        expected.update(lambda_spatial=0)
    else:
        raise ValueError(f"Unexpected model family: {family}")
    for key, value in expected.items():
        if trainer.get(key) != value:
            raise ValueError(f"{checkpoint}: {key} != {value!r}")
    return {
        **record,
        "checkpoint_sha256": sha256(checkpoint),
        "config_sha256": sha256(config_path),
        "trainer": trainer,
    }


def validate_cache(cache: ImageNetActivationDataset, class_index: dict) -> None:
    """Verify full validation coverage and the canonical ImageNet synset order."""
    manifest = cache.manifest
    expected = [class_index[str(index)][0] for index in range(CLASS_COUNT)]
    if manifest["class_names"] != expected:
        raise ValueError("Cache class order differs from the canonical synset mapping")
    if manifest["model_name"] != MODEL_NAME or cache.features.shape != (
        IMAGE_COUNT,
        196,
        512,
    ):
        raise ValueError("Expected the full CLIP-B/16 ImageNet validation patch cache")
    if not np.array_equal(np.bincount(cache.labels), np.full(CLASS_COUNT, 50)):
        raise ValueError("Expected 50 validation images in each ImageNet class")
    for sample in read_json(cache.root / manifest["files"]["samples"]):
        if Path(sample["relative_path"]).parts[0] != expected[sample["label"]]:
            raise ValueError("Sample label disagrees with its synset directory")


def load_sae(record: dict, device: str) -> MatryoshkaBatchTopKSAE:
    """Load the exact frozen checkpoint on the requested device in float32."""
    checkpoint = Path(record["checkpoint"])
    if sha256(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed since preparation: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sae = MatryoshkaBatchTopKSAE(512, 4096, 20, [256, 512, 1024, 2304])
    sae.load_state_dict(state)
    return sae.to(device).eval().requires_grad_(False)
