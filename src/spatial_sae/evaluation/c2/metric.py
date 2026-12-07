"""FaCT C2 concept-consistency selection and scoring functions.

Adapted for native SAE patch maps from:
https://github.com/m-parchami/FaCT/blob/main/fact/analysis/dino_consistency.py
"""

import numpy as np
import torch
from torch import Tensor


def select_top_activating_images(
    all_presence: Tensor,
    quantile: float,
    base_image_count: int,
    minimum_image_count: int,
) -> dict[int, list[int]]:
    """Select FaCT's highly activating images for every concept.

    Selection is performed over strictly positive image-level concept
    presences. Concepts with more than ``base_image_count`` active images use
    the requested quantile while retaining approximately the highest
    ``base_image_count`` entries when the quantile would retain fewer.

    Args:
        all_presence: Image-level concept presences shaped
            ``[num_images, num_concepts]``.
        quantile: Positive-activation quantile used as the selection threshold.
            FaCT reports results with ``0.95``, corresponding to the top 5%.
        base_image_count: Approximate minimum number of selected active images
            when enough active images exist.
        minimum_image_count: Concepts selecting fewer images are ignored.

    Returns:
        A mapping from every image index to the local concept indices selected
        for that image.

    Raises:
        TypeError: If ``all_presence`` is not floating point.
        ValueError: If an input shape or selection parameter is invalid.
    """
    if all_presence.ndim != 2:
        raise ValueError("all_presence must have shape [num_images, num_concepts]")
    if not all_presence.is_floating_point():
        raise TypeError("all_presence must be floating point")
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between zero and one")
    if base_image_count < 1:
        raise ValueError("base_image_count must be positive")
    if minimum_image_count < 2:
        raise ValueError("minimum_image_count must be at least two")

    image_to_concepts = {
        image_index: [] for image_index in range(all_presence.shape[0])
    }

    for concept_index in range(all_presence.shape[1]):
        concept_presence = all_presence[:, concept_index]
        positive_presence = concept_presence[concept_presence > 0]

        if positive_presence.numel() == 0:
            continue
        if positive_presence.numel() <= base_image_count:
            threshold = 0.0
        else:
            threshold = torch.quantile(positive_presence, quantile).item()
            base_threshold = (
                torch.sort(
                    positive_presence,
                    descending=True,
                )
                .values[base_image_count]
                .item()
            )
            threshold = min(threshold, base_threshold)

        selected_images = torch.nonzero(
            concept_presence > threshold,
            as_tuple=True,
        )[0].tolist()
        if len(selected_images) < minimum_image_count:
            continue

        for image_index in selected_images:
            image_to_concepts[image_index].append(concept_index)

    return image_to_concepts


def attribution_weighted_encoding(
    attribution: Tensor,
    semantic_features: Tensor,
) -> Tensor:
    """Compute FaCT's attribution-weighted semantic feature average.

    Args:
        attribution: Nonnegative maps shaped ``[B, 1, H, W]``.
        semantic_features: Dense semantic features shaped ``[B, D, H, W]``.

    Returns:
        Attribution-weighted feature vectors shaped ``[B, D]``.

    Raises:
        ValueError: If shapes do not align or a map has zero total weight.
    """
    if attribution.ndim != 4 or attribution.shape[1] != 1:
        raise ValueError("attribution must have shape [B, 1, H, W]")
    if semantic_features.ndim != 4:
        raise ValueError("semantic_features must have shape [B, D, H, W]")
    if attribution.shape[0] != semantic_features.shape[0]:
        raise ValueError("attribution and semantic_features batch sizes differ")
    if attribution.shape[-2:] != semantic_features.shape[-2:]:
        raise ValueError("attribution and semantic feature spatial sizes differ")
    if torch.any(attribution < 0):
        raise ValueError("attribution maps must be nonnegative")

    spatial_weight = attribution.sum(dim=(-2, -1))
    if torch.any(spatial_weight <= 0):
        raise ValueError("every attribution map must have positive total weight")

    return (attribution * semantic_features).sum(dim=(-2, -1)) / spatial_weight


def weighted_pairwise_cosine_similarity(
    vectors: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Compute FaCT's weighted pairwise cosine without an ``N x N`` matrix.

    This uses the exact identity
    ``sum_{i != j} w_i w_j <u_i, u_j> = ||sum_i w_i u_i||^2
    - sum_i w_i^2 ||u_i||^2``, where ``u_i`` is a normalized vector.
    It is algebraically identical to explicitly averaging all ordered
    off-diagonal pairs, but uses linear rather than quadratic memory.

    Args:
        vectors: Semantic vectors shaped ``[N, D]``.
        weights: Positive concept presences shaped ``[N]``.

    Returns:
        Weighted mean cosine similarity over every ordered non-self pair.

    Raises:
        ValueError: If shapes, weights, vectors, or sample counts are invalid.
    """
    if vectors.ndim != 2 or weights.ndim != 1:
        raise ValueError("vectors must be [N, D] and weights must be [N]")
    if vectors.shape[0] != weights.shape[0]:
        raise ValueError("vectors and weights must have the same sample count")
    if vectors.shape[0] < 2:
        raise ValueError("at least two vectors are required")
    if not np.isfinite(vectors).all() or not np.isfinite(weights).all():
        raise ValueError("vectors and weights must contain only finite values")
    if np.any(weights <= 0):
        raise ValueError("weights must be strictly positive")

    vector_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(vector_norms == 0):
        raise ValueError("semantic vectors must have nonzero norms")
    normalized_vectors = (vectors / vector_norms).astype(np.float64, copy=False)
    normalized_weights = (weights / weights.sum()).astype(np.float64, copy=False)

    weighted_sum = np.sum(
        normalized_weights[:, None] * normalized_vectors,
        axis=0,
    )
    squared_weights = normalized_weights**2
    squared_vector_norms = np.einsum(
        "ij,ij->i",
        normalized_vectors,
        normalized_vectors,
    )
    numerator = np.dot(weighted_sum, weighted_sum) - np.dot(
        squared_weights, squared_vector_norms
    )
    denominator = normalized_weights.sum() ** 2 - squared_weights.sum()
    return float(numerator / denominator)


def compute_c2_score(
    raw_encodings: np.ndarray,
    num_images: int,
    minimum_image_count: int,
) -> dict[str, object]:
    """Compute the full FaCT C2 score from collected raw encodings.

    Rows must follow the FaCT layout
    ``[concept_id, presence, image_index, label, attribution_pixels, ...encoding]``.
    Concept ``-1`` stores one mean semantic encoding per dataset image and
    concept ``-2`` stores the random-attribution baseline. Nonnegative IDs are
    evaluated concepts.

    Args:
        raw_encodings: Collected rows shaped ``[num_rows, 5 + semantic_dim]``.
        num_images: Expected number of mean and random-baseline rows.
        minimum_image_count: Minimum selected images required for a concept to
            contribute to the reported mean.

    Returns:
        JSON-compatible C2 summary and per-concept statistics.

    Raises:
        ValueError: If the raw data is malformed or contains no eligible
            concepts.
    """
    if raw_encodings.ndim != 2 or raw_encodings.shape[1] < 6:
        raise ValueError("raw_encodings must have shape [num_rows, 5 + semantic_dim]")
    if num_images < 2:
        raise ValueError("num_images must be at least two")
    if minimum_image_count < 2:
        raise ValueError("minimum_image_count must be at least two")

    rows = raw_encodings.astype(np.float64, copy=False)
    if not np.isfinite(rows).all():
        raise ValueError("raw_encodings must contain only finite values")

    keys = rows[:, 0].astype(np.int64)
    presences = rows[:, 1]
    attribution_pixels = rows[:, 4]
    encodings = rows[:, 5:]

    mean_encodings = encodings[keys == -1]
    random_encodings = encodings[keys == -2]
    random_presences = presences[keys == -2]
    if len(mean_encodings) != num_images:
        raise ValueError(
            f"Expected {num_images} dataset-mean rows, found {len(mean_encodings)}"
        )
    if len(random_encodings) != num_images:
        raise ValueError(
            f"Expected {num_images} random-baseline rows, found {len(random_encodings)}"
        )

    dataset_mean = mean_encodings.mean(axis=0, keepdims=True)
    random_score = weighted_pairwise_cosine_similarity(
        random_encodings - dataset_mean,
        random_presences,
    )

    concept_scores = []
    ignored_concepts = 0
    for concept_id in np.unique(keys[keys >= 0]):
        concept_rows = keys == concept_id
        count = int(concept_rows.sum())
        if count < minimum_image_count:
            ignored_concepts += 1
            continue

        score = weighted_pairwise_cosine_similarity(
            encodings[concept_rows] - dataset_mean,
            presences[concept_rows],
        )
        concept_scores.append(
            {
                "concept_index": int(concept_id),
                "num_images": count,
                "consistency": score,
                "mean_attribution_pixels": float(
                    attribution_pixels[concept_rows].mean()
                ),
            }
        )

    if not concept_scores:
        raise ValueError("No concepts satisfy minimum_image_count")

    mean_consistency = float(
        np.mean([entry["consistency"] for entry in concept_scores])
    )
    return {
        "c2_score": mean_consistency - random_score,
        "mean_concept_consistency": mean_consistency,
        "random_baseline": random_score,
        "num_scored_concepts": len(concept_scores),
        "num_ignored_concepts": ignored_concepts,
        "concepts": concept_scores,
    }
