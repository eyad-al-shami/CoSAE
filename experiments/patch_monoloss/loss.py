"""Exact cross-image Patch-MonoLoss without a patch-pair matrix.

The implementation follows the activation-weighted cosine score used by
MonoScore/MonoLoss, but treats aligned image patches as samples and excludes
pairs from the same image. For every unordered image pair, all patch pairs are
included. Per-image sufficient statistics make this exact without allocating
the quadratic ``[B * P, B * P]`` similarity matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


EPSILON = 1e-8


@dataclass(frozen=True)
class PatchMonoScoreResult:
    """Per-concept cross-image MonoScore values.

    Attributes:
        scores: One score per concept. Concepts without a positively weighted
            cross-image pair contain ``NaN``.
        pair_weights: Sum of activation-product weights over all unordered
            cross-image patch pairs, once per concept.
        valid: Boolean mask identifying concepts with a defined score.
    """

    scores: Tensor
    pair_weights: Tensor
    valid: Tensor


def cross_image_patch_monoscores(
    activations: Tensor,
    embeddings: Tensor,
    image_chunk_size: int = 4,
) -> PatchMonoScoreResult:
    """Compute one exact cross-image Patch-MonoScore per concept.

    Concept activations are min-max normalized independently over the current
    image batch, matching MonoLoss. DINO vectors are L2-normalized. For each
    concept, the score is the activation-weighted mean DINO cosine similarity
    over every patch combination from every unordered pair of distinct images.

    The post-BatchTopK codes are sparse. Processing a few images at a time
    limits temporary memory while preserving the exact score and gradients.

    Args:
        activations: Nonnegative post-BatchTopK codes shaped
            ``[images, patches, concepts]``.
        embeddings: Matching DINO patch vectors shaped
            ``[images, patches, embedding_dim]``.
        image_chunk_size: Images used in one sparse accumulation chunk. This
            controls memory only and does not change the metric.

    Returns:
        Per-concept scores, pair weights, and validity mask.

    Raises:
        ValueError: If tensor shapes do not describe aligned patches, fewer
            than two images are supplied, or ``image_chunk_size`` is invalid.
    """
    if activations.ndim != 3 or embeddings.ndim != 3:
        raise ValueError(
            "activations and embeddings must have shape [images, patches, dim]"
        )
    if activations.shape[:2] != embeddings.shape[:2]:
        raise ValueError("SAE activations and DINO embeddings are not patch-aligned")
    if activations.shape[0] < 2:
        raise ValueError("Patch-MonoLoss requires at least two images")
    if activations.shape[2] < 1 or embeddings.shape[2] < 1:
        raise ValueError("Concept and embedding dimensions must be positive")
    if image_chunk_size < 1:
        raise ValueError("image_chunk_size must be positive")

    device_type = "cuda" if activations.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        codes = activations.float()
        reference = F.normalize(
            embeddings.detach().to(device=codes.device, dtype=torch.float32),
            p=2,
            dim=-1,
            eps=EPSILON,
        )

        num_images, _, num_concepts = codes.shape
        embedding_dim = reference.shape[-1]
        flat_codes = codes.reshape(-1, num_concepts)
        minimum = flat_codes.amin(dim=0)
        activation_range = flat_codes.amax(dim=0) - minimum

        total_mass = codes.new_zeros(num_concepts)
        same_image_mass_square = codes.new_zeros(num_concepts)
        total_weighted_embedding = codes.new_zeros((num_concepts, embedding_dim))
        same_image_embedding_square = codes.new_zeros(num_concepts)

        for start in range(0, num_images, image_chunk_size):
            end = min(start + image_chunk_size, num_images)
            chunk_codes = codes[start:end]
            chunk_embeddings = reference[start:end]
            chunk_images = end - start

            locations = torch.nonzero(chunk_codes > 0, as_tuple=False)
            image_indices, patch_indices, concept_indices = locations.unbind(1)
            values = chunk_codes[
                image_indices,
                patch_indices,
                concept_indices,
            ]
            ranges = activation_range[concept_indices]
            values = torch.where(
                ranges > EPSILON,
                (values - minimum[concept_indices]) / ranges.clamp_min(EPSILON),
                torch.zeros_like(values),
            )

            image_concept_indices = image_indices * num_concepts + concept_indices
            mass_by_image = codes.new_zeros(chunk_images * num_concepts)
            mass_by_image = mass_by_image.index_add(
                0,
                image_concept_indices,
                values,
            ).reshape(chunk_images, num_concepts)

            contributions = (
                values[:, None]
                * chunk_embeddings[
                    image_indices,
                    patch_indices,
                ]
            )
            weighted_by_image = codes.new_zeros(
                (chunk_images * num_concepts, embedding_dim)
            )
            weighted_by_image = weighted_by_image.index_add(
                0,
                image_concept_indices,
                contributions,
            ).reshape(chunk_images, num_concepts, embedding_dim)

            total_mass = total_mass + mass_by_image.sum(dim=0)
            same_image_mass_square = same_image_mass_square + (
                mass_by_image.square().sum(dim=0)
            )
            total_weighted_embedding = total_weighted_embedding + (
                weighted_by_image.sum(dim=0)
            )
            same_image_embedding_square = same_image_embedding_square + (
                weighted_by_image.square().sum(dim=(0, 2))
            )

        pair_weights = 0.5 * (total_mass.square() - same_image_mass_square)
        numerator = 0.5 * (
            total_weighted_embedding.square().sum(dim=1) - same_image_embedding_square
        )
        valid = pair_weights > EPSILON
        scores = numerator / pair_weights.clamp_min(EPSILON)
        scores = scores.masked_fill(~valid, torch.nan)

    return PatchMonoScoreResult(
        scores=scores,
        pair_weights=pair_weights,
        valid=valid,
    )
