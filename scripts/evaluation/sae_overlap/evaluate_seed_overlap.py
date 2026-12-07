"""Measure feature overlap across four matched SAE training seeds.

The Hungarian matching core is adapted from SrGonao/sae_overlap. Our only
model-specific change is loading this repository's ``W_enc`` and ``W_dec``
checkpoint tensors. Patch activations are not needed because the metric
compares the learned feature directions themselves.

Usage::

    uv run --no-sync python \
        scripts/evaluation/sae_overlap/evaluate_seed_overlap.py \
        outputs/main_paper_seed_dependency wgroup
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from torch import Tensor


UPSTREAM_REPOSITORY = "https://github.com/SrGonao/sae_overlap"
UPSTREAM_COMMIT = "b843900e7c1deaf9c3e0acc84f1f8df7d9266bd7"
ARCHETYPAL_SAE_PAPER = "https://arxiv.org/abs/2502.12892"
ARCHETYPAL_SAE_REPOSITORY = "https://github.com/KempnerInstitute/Overcomplete"
ARCHETYPAL_SAE_COMMIT = "a1781af49c6e4bbfdbfd763b9757bcf6c5dd6403"
SHARED_SIMILARITY_THRESHOLD = 0.7
EXPECTED_MODEL_COUNT = 4
FAMILY_PREFIXES = {
    "plain": "plain_msae_",
    "spatial": "bce_wgroup_",
}
DIRECT_FAMILIES = {"plain", "idx0", "idx1", "wgroup", "wprefix"}


@dataclass(frozen=True)
class ModelRun:
    """One completed seed-dependency run and its checkpoint."""

    seed: int
    directory: Path
    checkpoint: Path


@dataclass(frozen=True)
class Alignment:
    """One optimal one-to-one mapping and each pair's cosine similarity."""

    row_indices: NDArray[np.int64]
    column_indices: NDArray[np.int64]
    similarities: NDArray[np.float32]

    @property
    def score(self) -> float:
        """Return the mean cosine similarity across matched features."""
        return float(self.similarities.mean())


@dataclass(frozen=True)
class SeedOverlapResults:
    """Aggregate metrics and per-concept assignments for one seed study."""

    metrics: dict[str, object]
    matchings: dict[str, dict[str, object]]


def parse_args() -> argparse.Namespace:
    """Parse the seed experiment root and SAE family to compare."""
    parser = argparse.ArgumentParser(
        description="Hungarian feature overlap across four SAE seeds."
    )
    parser.add_argument("seed_dependency_dir", type=Path)
    parser.add_argument(
        "family",
        choices=sorted(set(FAMILY_PREFIXES) | DIRECT_FAMILIES),
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def discover_models(root: Path, family: str) -> list[ModelRun]:
    """Find one completed ``family`` run in each of four seed directories.

    The main-paper study uses stable paths such as ``seed42/wgroup``. The
    original seed study remains supported through its prefixed run names.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"Seed-dependency directory not found: {root}")

    models = []
    seed_dirs = []
    for path in root.iterdir():
        match = re.fullmatch(r"seed(\d+)", path.name)
        if path.is_dir() and match:
            seed_dirs.append((int(match.group(1)), path))

    for seed, seed_dir in sorted(seed_dirs):
        completed = []
        direct_model = seed_dir / family
        if direct_model.is_dir():
            status_paths = [direct_model / "status.json"]
        elif family in FAMILY_PREFIXES:
            prefix = FAMILY_PREFIXES[family]
            status_paths = list(seed_dir.glob(f"{prefix}*/status.json"))
        else:
            status_paths = []

        for status_path in status_paths:
            if not status_path.is_file():
                continue
            with status_path.open("r", encoding="utf-8") as file:
                status = json.load(file)
            if status["status"] == "completed":
                completed.append(status_path.parent)
        if len(completed) != 1:
            raise ValueError(
                f"Expected one completed {family} model for seed {seed}, "
                f"found {len(completed)}"
            )
        checkpoint = completed[0] / "checkpoints" / "trainer_0" / "ae.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        models.append(ModelRun(seed, completed[0].resolve(), checkpoint.resolve()))

    if len(models) != EXPECTED_MODEL_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_MODEL_COUNT} completed {family} models, "
            f"found {len(models)}"
        )
    return models


def load_feature_vectors(checkpoint: Path) -> dict[str, Tensor]:
    """Load concept vectors as ``[concept, activation_dimension]`` tensors.

    Encoder concepts are columns of ``W_enc`` and decoder concepts are rows of
    ``W_dec`` in this repository's SAE checkpoints.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder = state["W_enc"].T.contiguous().float()
    decoder = state["W_dec"].contiguous().float()
    if encoder.shape != decoder.shape:
        raise ValueError(
            f"Encoder and decoder concept shapes differ in {checkpoint}: "
            f"{tuple(encoder.shape)} vs {tuple(decoder.shape)}"
        )
    return {"encoder": encoder, "decoder": decoder}


@torch.inference_mode()
def hungarian_alignment(
    base_vectors: Tensor,
    other_vectors: Tensor,
    device: str | torch.device,
    batch_size: int = 4096,
) -> Alignment:
    """Return the cosine-maximizing bijection used by the paper's code.

    Args:
        base_vectors: Feature vectors from the first SAE, shape ``[C, D]``.
        other_vectors: Feature vectors from the second SAE, shape ``[C, D]``.
        device: Torch device used to form cosine similarities.
        batch_size: Number of base features multiplied at once.

    Returns:
        Matched row indices, column indices, and cosine similarities.
    """
    if base_vectors.shape != other_vectors.shape or base_vectors.ndim != 2:
        raise ValueError("SAE feature matrices must have the same [C, D] shape")

    base_weight = base_vectors.to(device)
    other_weight = other_vectors.to(device)
    base_weight = base_weight / base_weight.norm(dim=1, keepdim=True)
    other_weight = other_weight / other_weight.norm(dim=1, keepdim=True)

    concept_count = base_weight.shape[0]
    similarity = torch.zeros(concept_count, concept_count, device="cpu")
    for start in range(0, concept_count, batch_size):
        end = min(start + batch_size, concept_count)
        similarity[start:end] = (base_weight[start:end] @ other_weight.T).cpu()

    similarity = torch.nan_to_num(similarity, nan=0)
    rows, columns = linear_sum_assignment(similarity.numpy(), maximize=True)
    matched = similarity[rows, columns].numpy()
    return Alignment(rows.astype(np.int64), columns.astype(np.int64), matched)


def shared_feature_mask(
    encoder: Alignment,
    decoder: Alignment,
    threshold: float = SHARED_SIMILARITY_THRESHOLD,
) -> NDArray[np.bool_]:
    """Apply the paper's same-counterpart and dual-similarity shared rule."""
    concept_count = len(encoder.row_indices)
    if len(decoder.row_indices) != concept_count:
        raise ValueError("Encoder and decoder matchings have different sizes")

    encoder_columns = np.empty(concept_count, dtype=np.int64)
    decoder_columns = np.empty(concept_count, dtype=np.int64)
    encoder_scores = np.empty(concept_count, dtype=np.float32)
    decoder_scores = np.empty(concept_count, dtype=np.float32)
    encoder_columns[encoder.row_indices] = encoder.column_indices
    decoder_columns[decoder.row_indices] = decoder.column_indices
    encoder_scores[encoder.row_indices] = encoder.similarities
    decoder_scores[decoder.row_indices] = decoder.similarities
    return (
        (encoder_columns == decoder_columns)
        & (encoder_scores >= threshold)
        & (decoder_scores >= threshold)
    )


def archetypal_dictionary_stability(decoder_alignment: Alignment) -> float:
    """Return the Archetypal SAE stability of two decoder dictionaries.

    The official implementation returns the sum of matched cosine distances.
    Its normalized stability is one minus that loss divided by the dictionary
    size, which equals the mean matched cosine stored by ``Alignment``.
    """
    return decoder_alignment.score


def aggregate(values: list[float]) -> dict[str, float]:
    """Return the mean and sample standard deviation over seed pairs."""
    return {
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values),
    }


def evaluate_models(
    models: list[ModelRun],
    family: str,
    device: str | torch.device,
) -> SeedOverlapResults:
    """Compare every seed pair and return aggregate and concept-level results."""
    features = {model.seed: load_feature_vectors(model.checkpoint) for model in models}
    feature_shapes = {tuple(value["encoder"].shape) for value in features.values()}
    if len(feature_shapes) != 1:
        raise ValueError(f"SAE feature shapes differ across seeds: {feature_shapes}")

    pair_metrics = []
    matchings = {}
    for base, other in itertools.combinations(models, 2):
        print(f"Comparing {family} seeds {base.seed} and {other.seed}")
        encoder = hungarian_alignment(
            features[base.seed]["encoder"],
            features[other.seed]["encoder"],
            device,
        )
        decoder = hungarian_alignment(
            features[base.seed]["decoder"],
            features[other.seed]["decoder"],
            device,
        )
        shared = shared_feature_mask(encoder, decoder)
        pair_name = f"seed{base.seed}_seed{other.seed}"
        pair_metrics.append(
            {
                "pair": pair_name,
                "base_seed": base.seed,
                "other_seed": other.seed,
                "encoder_alignment": encoder.score,
                "decoder_alignment": decoder.score,
                "dictionary_stability": archetypal_dictionary_stability(decoder),
                "shared_features": int(shared.sum()),
                "shared_fraction": float(shared.mean()),
            }
        )
        matchings[pair_name] = {
            "encoder": (encoder.row_indices, encoder.column_indices),
            "decoder": (decoder.row_indices, decoder.column_indices),
            "encoder_similarities": encoder.similarities,
            "decoder_similarities": decoder.similarities,
            "shared_mask": shared,
        }

    metrics = {
        "metric": "sae_feature_overlap",
        "family": family,
        "concept_scope": "full_dictionary",
        "concept_count": next(iter(feature_shapes))[0],
        "similarity": "cosine",
        "matching": "hungarian_one_to_one",
        "shared_similarity_threshold": SHARED_SIMILARITY_THRESHOLD,
        "shared_definition": (
            "same counterpart in encoder and decoder matchings, with both "
            "cosine similarities at least 0.7"
        ),
        "num_models": len(models),
        "num_pairs": len(pair_metrics),
        "models": [
            {
                "seed": model.seed,
                "directory": str(model.directory),
                "checkpoint": str(model.checkpoint),
            }
            for model in models
        ],
        "aggregate": {
            key: aggregate([float(pair[key]) for pair in pair_metrics])
            for key in (
                "encoder_alignment",
                "decoder_alignment",
                "dictionary_stability",
                "shared_fraction",
            )
        },
        "pairs": pair_metrics,
        "upstream_repository": UPSTREAM_REPOSITORY,
        "upstream_commit": UPSTREAM_COMMIT,
        "adaptation": "local checkpoint loading only; matching is weight based",
        "dictionary_stability_definition": (
            "Archetypal SAE stability: mean cosine similarity after optimal "
            "one-to-one Hungarian matching of L2-normalized decoder atoms"
        ),
        "dictionary_stability_equivalence": (
            "1 - cosine_hungarian_loss / concept_count = decoder_alignment"
        ),
        "archetypal_sae_paper": ARCHETYPAL_SAE_PAPER,
        "archetypal_sae_repository": ARCHETYPAL_SAE_REPOSITORY,
        "archetypal_sae_inspected_commit": ARCHETYPAL_SAE_COMMIT,
    }
    return SeedOverlapResults(metrics, matchings)


def save_results(output_dir: Path, results: SeedOverlapResults) -> None:
    """Write one seed-overlap result without replacing existing artifacts."""
    if output_dir.exists():
        raise FileExistsError(f"SAE-overlap output already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    with (output_dir / "metrics.json").open("x", encoding="utf-8") as file:
        json.dump(results.metrics, file, indent=2)
    with (output_dir / "matchings.pkl").open("xb") as file:
        pickle.dump(results.matchings, file)


def main() -> None:
    """Compare all six seed pairs in one SAE family and save the results."""
    args = parse_args()
    root = args.seed_dependency_dir.resolve()
    output_dir = root / "evaluation" / "sae_overlap" / args.family
    models = discover_models(root, args.family)
    results = evaluate_models(models, args.family, args.device)
    save_results(output_dir, results)
    print(json.dumps(results.metrics["aggregate"], indent=2))
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
