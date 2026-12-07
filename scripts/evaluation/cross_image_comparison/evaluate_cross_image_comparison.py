"""Compare SAE patch representations within and across semantic labels.

For every semantic label in an image, this evaluator selects CLIP patches for
which the label covers at least 50 percent of the patch. It computes three
metrics for every cumulative Matryoshka prefix:

``intra_image_patch_similarity``
    Mean cosine similarity over distinct patch pairs of the same label and
    image.
``cross_image_patch_comparison``
    Mean cosine similarity over all same-label patch pairs from two different
    images, averaged equally over image pairs and then labels.
``cross_image_label_means_comparison``
    Cosine similarity between the mean patch-code directions of the same label
    in two different images, averaged equally over image pairs and labels.

Additionally, ``target_vs_rest`` compares target-label patches with every patch
not assigned that label, including unassigned patches. It reports within-image
and across-image patch-pair means without changing the different-label controls.

The pairwise means are computed exactly from vector sums. No pairwise patch
matrix or patch activations are saved. Sliding-window overlap is corrected by
weighting each patch observation by the inverse number of windows covering its
center.

Usage from the repository root::

    uv run --no-sync python \
      scripts/evaluation/cross_image_comparison/evaluate_cross_image_comparison.py \
      MODEL_DIR --dataset voc20
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
)
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import AutoImageProcessor, CLIPVisionModelWithProjection

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.locality.evaluate_locality import (  # noqa: E402
    DATASETS,
    WINDOW_SIZE,
    WINDOW_STRIDE,
    build_semantic_dataset,
    image_labels,
    resolve_clip_revision,
    window_offsets,
)

MIN_LABEL_COVERAGE = 0.5
ZERO_EPS = 1e-12


def patch_labels_by_coverage(
    semantic_mask: torch.Tensor,
    patch_size: int,
    num_classes: int,
    min_coverage: float = MIN_LABEL_COVERAGE,
) -> torch.Tensor:
    """Assign a semantic label to each patch that meets a coverage threshold.

    Args:
        semantic_mask: Integer semantic mask shaped ``[height, width]``.
        patch_size: Width and height of each square patch in pixels.
        num_classes: Number of valid labels, indexed from zero.
        min_coverage: Required fraction of all patch pixels occupied by the
            winning valid label.

    Returns:
        Labels in row-major patch order. ``-1`` marks patches for which no
        valid label reaches ``min_coverage``.

    Raises:
        ValueError: If dimensions or arguments are invalid.
    """
    if semantic_mask.ndim != 2:
        raise ValueError("semantic_mask must have shape [height, width]")
    if semantic_mask.shape[0] % patch_size or semantic_mask.shape[1] % patch_size:
        raise ValueError("semantic mask dimensions must be divisible by patch_size")
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must lie in (0, 1]")

    patches = (
        semantic_mask.unfold(0, patch_size, patch_size)
        .unfold(1, patch_size, patch_size)
        .contiguous()
        .view(-1, patch_size * patch_size)
    )
    valid = (patches >= 0) & (patches < num_classes)
    safe_labels = patches.clamp(min=0, max=num_classes - 1)
    class_counts = torch.zeros((patches.shape[0], num_classes), dtype=torch.int32)
    class_counts.scatter_add_(1, safe_labels, valid.to(class_counts.dtype))

    winning_counts, labels = class_counts.max(dim=1)
    required_pixels = math.ceil(min_coverage * patch_size * patch_size)
    labels[winning_counts < required_pixels] = -1
    return labels


def weighted_intra_pair_similarity(
    weighted_vector_sum: torch.Tensor,
    total_weight: float,
    squared_weight_sum: float,
    weighted_squared_norm_sum: float,
) -> float | None:
    """Return the exact weighted cosine mean over distinct patch pairs.

    The input vectors must already be unit-normalized, with a zero vector used
    for a silent SAE code. If vectors are ``u_p`` and overlap-correction
    weights are ``w_p``, the returned quantity is

    ``sum_{p != q} w_p w_q (u_p dot u_q) / sum_{p != q} w_p w_q``.

    Args:
        weighted_vector_sum: ``sum_p w_p u_p``.
        total_weight: ``sum_p w_p``.
        squared_weight_sum: ``sum_p w_p^2``.
        weighted_squared_norm_sum: ``sum_p w_p^2 ||u_p||^2``.

    Returns:
        Pairwise mean, or ``None`` when fewer than two weighted observations
        are available.
    """
    denominator = total_weight * total_weight - squared_weight_sum
    if denominator <= ZERO_EPS:
        return None
    numerator = float(weighted_vector_sum.square().sum())
    numerator -= weighted_squared_norm_sum
    return max(-1.0, min(1.0, numerator / denominator))


def cross_image_pair_mean(
    vector_sum: torch.Tensor,
    squared_norm_sum: float,
    count: int,
) -> float | None:
    """Return the exact mean dot product over unordered image-region pairs.

    Args:
        vector_sum: Sum of one vector per represented image-label region.
        squared_norm_sum: Sum of squared norms of those vectors.
        count: Number of represented image-label regions.

    Returns:
        Mean pairwise dot product, or ``None`` when ``count < 2``.
    """
    if count < 2:
        return None
    numerator = float(vector_sum.square().sum()) - squared_norm_sum
    denominator = count * (count - 1)
    return max(-1.0, min(1.0, numerator / denominator))


def moment_summary(total: float, squared_total: float, count: int) -> dict:
    """Build a JSON-compatible mean and population-standard-deviation record.

    Args:
        total: Sum of observations.
        squared_total: Sum of squared observations.
        count: Number of observations.

    Returns:
        A mapping with ``mean``, ``std``, and ``count``. Mean and standard
        deviation are ``None`` when no observations are present.
    """
    if count == 0:
        return {"mean": None, "std": None, "count": 0}
    mean = total / count
    variance = max(0.0, squared_total / count - mean * mean)
    return {"mean": mean, "std": math.sqrt(variance), "count": count}


def macro_summary(values: list[float | None]) -> dict:
    """Summarize available label-level values with equal label weighting."""
    available = [value for value in values if value is not None]
    if not available:
        return {"mean": None, "std": None, "num_labels": 0}
    mean = sum(available) / len(available)
    variance = sum((value - mean) ** 2 for value in available) / len(available)
    return {
        "mean": mean,
        "std": math.sqrt(max(0.0, variance)),
        "num_labels": len(available),
    }


class TargetRestAccumulator:
    """Accumulate exact target-versus-rest patch cosines for one SAE prefix.

    Args:
        num_labels: Number of valid semantic labels.
        feature_dim: Number of SAE concepts in this prefix.

    Inputs to ``update`` are overlap-weighted sums of unit patch codes, with
    zero codes retained as zeros. Region means are never renormalized. Only
    vector sums and scalar counts are retained, not patches or image pairs.
    """

    def __init__(self, num_labels: int, feature_dim: int) -> None:
        self.num_images = 0
        self.image_mean_sum = torch.zeros(feature_dim, dtype=torch.float64)
        self.target_mean_sums = torch.zeros(
            (num_labels, feature_dim), dtype=torch.float64
        )
        self.rest_mean_adjustments = torch.zeros_like(self.target_mean_sums)
        self.target_counts = torch.zeros(num_labels, dtype=torch.long)
        self.empty_rest_counts = torch.zeros_like(self.target_counts)
        self.within_counts = torch.zeros_like(self.target_counts)
        self.within_sums = torch.zeros(num_labels, dtype=torch.float64)
        self.within_squared_sums = torch.zeros_like(self.within_sums)

    def update(
        self, vector_sums: torch.Tensor, weights: torch.Tensor
    ) -> list[float | None]:
        """Add one image and return its within-image score for each label.

        Args:
            vector_sums: ``[num_labels + 1, feature_dim]`` weighted sums of
                unit codes. The final row contains all unassigned patches.
            weights: ``[num_labels + 1]`` total patch weights in the same rows.

        Returns:
            One optional score per label. Empty target/rest sets yield ``None``.

        Raises:
            ValueError: If shapes differ, values are nonfinite, weights are
                negative, or the image has no positive patch weight.
        """
        num_labels, feature_dim = self.target_mean_sums.shape
        if vector_sums.shape != (num_labels + 1, feature_dim) or weights.shape != (
            num_labels + 1,
        ):
            raise ValueError(
                "Target/rest inputs require label rows plus one unassigned row"
            )
        vector_sums = vector_sums.detach().to(device="cpu", dtype=torch.float64)
        weights = weights.detach().to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(vector_sums).all() or not torch.isfinite(weights).all():
            raise ValueError("Target/rest inputs must be finite")
        total_weight = weights.sum()
        if torch.any(weights < 0) or total_weight <= 0:
            raise ValueError(
                "Target/rest weights must be nonnegative with a positive total"
            )

        total_vector = vector_sums.sum(dim=0)
        image_mean = total_vector / total_weight
        self.num_images += 1
        self.image_mean_sum += image_mean
        selected = torch.nonzero(weights[:-1] > 0, as_tuple=True)[0]
        target_means = vector_sums[selected] / weights[selected, None]
        self.target_mean_sums[selected] += target_means
        self.target_counts[selected] += 1

        # Without a target in this image, its rest mean is the whole-image mean.
        # Store only corrections for present targets to avoid a labels x images loop.
        self.rest_mean_adjustments[selected] -= image_mean
        rest_weights = total_weight - weights[selected]
        has_rest = rest_weights > 0
        self.empty_rest_counts[selected[~has_rest]] += 1
        paired_labels = selected[has_rest]
        rest_means = (total_vector - vector_sums[paired_labels]) / rest_weights[
            has_rest, None
        ]
        self.rest_mean_adjustments[paired_labels] += rest_means
        scores = (target_means[has_rest] * rest_means).sum(dim=1).clamp(-1, 1)
        self.within_sums[paired_labels] += scores
        self.within_squared_sums[paired_labels] += scores.square()
        self.within_counts[paired_labels] += 1

        values: list[float | None] = [None] * num_labels
        for label, score in zip(paired_labels.tolist(), scores.tolist(), strict=True):
            values[label] = score
        return values

    def summary(self, label: int) -> dict:
        """Return within-image moments and the across-image mean for one label.

        Across-image pairs are ordered: a target in image A versus the rest in
        image B. All B images with nonempty rest participate, including those
        without the target label. A=B pairs are removed. Eligible pairs and
        then labels receive equal weight. An empty pair set yields ``None``.
        """
        target_count = int(self.target_counts[label])
        rest_count = self.num_images - int(self.empty_rest_counts[label])
        within_count = int(self.within_counts[label])
        pair_count = target_count * rest_count - within_count
        across_mean = None
        if pair_count > 0:
            rest_sum = self.image_mean_sum + self.rest_mean_adjustments[label]
            total = float(self.target_mean_sums[label] @ rest_sum)
            total -= float(self.within_sums[label])
            across_mean = max(-1.0, min(1.0, total / pair_count))
        return {
            "within_image": moment_summary(
                float(self.within_sums[label]),
                float(self.within_squared_sums[label]),
                within_count,
            ),
            "across_images": {
                "mean": across_mean,
                "count": pair_count,
                "num_target_images": target_count,
                "num_rest_images": rest_count,
            },
        }


@torch.inference_mode()
def encode_patch_codes(
    clip_model: CLIPVisionModelWithProjection,
    sae: MatryoshkaBatchTopKSAE,
    pixel_values: torch.Tensor,
) -> torch.Tensor:
    """Encode one CLIP window into thresholded SAE patch codes.

    This follows ``NativeAttributer`` exactly through CLIP's post-layernorm and
    visual projection, but returns patch codes instead of upsampled maps.

    Args:
        clip_model: CLIP vision model used to train the SAE.
        sae: Loaded Matryoshka SAE.
        pixel_values: One preprocessed image window shaped ``[1, 3, H, W]``.

    Returns:
        Thresholded SAE codes shaped ``[number_of_patches, dictionary_size]``.
    """
    outputs = clip_model.vision_model(
        pixel_values=pixel_values,
        interpolate_pos_encoding=True,
    )
    features = outputs.last_hidden_state[:, 1:, :]
    features = clip_model.vision_model.post_layernorm(features)
    features = clip_model.visual_projection(features).reshape(features.shape[1], -1)
    return sae.encode(features, use_threshold=True)


def coverage_map(
    height: int,
    width: int,
    top_offsets: list[int],
    left_offsets: list[int],
) -> torch.Tensor:
    """Return the number of sliding windows covering each image pixel."""
    coverage = torch.zeros((height, width), dtype=torch.uint8)
    for top in top_offsets:
        for left in left_offsets:
            coverage[top : top + WINDOW_SIZE, left : left + WINDOW_SIZE] += 1
    if not torch.all(coverage > 0):
        raise RuntimeError("sliding windows did not cover the full image")
    return coverage


def patch_overlap_weights(
    coverage: torch.Tensor,
    top: int,
    left: int,
    patch_size: int,
    device: str,
) -> torch.Tensor:
    """Return inverse window-coverage weights at local patch centers."""
    center_offset = patch_size // 2
    rows = top + torch.arange(center_offset, WINDOW_SIZE, patch_size)
    columns = left + torch.arange(center_offset, WINDOW_SIZE, patch_size)
    local_coverage = coverage[rows[:, None], columns[None, :]].float()
    return local_coverage.reciprocal().flatten().to(device)


def _optional_difference(first: float | None, second: float | None) -> float | None:
    """Subtract two optional metric values when both are available."""
    if first is None or second is None:
        return None
    return first - second


def _mean_optional(values: list[float | None]) -> float | None:
    """Return the mean of available values, or ``None`` when none exist."""
    available = [value for value in values if value is not None]
    return sum(available) / len(available) if available else None


def is_different_label_control(
    label_a: int,
    label_b: int,
    label_metadata: list[dict],
    scope: str,
) -> bool:
    """Return whether two distinct labels form a control pair.

    ``all_labels`` preserves the existing semantic-dataset control. The
    PartImageNet part protocol uses ``same_object`` so a wheel is compared
    with other car parts, rather than unrelated parts from other objects.

    Args:
        label_a: First contiguous semantic label.
        label_b: Second contiguous semantic label.
        label_metadata: Ordered metadata for all labels.
        scope: ``all_labels`` or ``same_object``.

    Returns:
        Whether the labels should contribute to the different-label control.
    """
    if label_a == label_b:
        return False
    if scope == "all_labels":
        return True
    if scope == "same_object":
        return (
            label_metadata[label_a]["object_id"] == label_metadata[label_b]["object_id"]
        )
    raise ValueError(f"Unknown different-label control scope: {scope}")


def cross_image_comparison(
    model_dir: Path,
    dataset_name: str,
    device: str,
) -> dict:
    """Compute semantic patch comparisons and target-versus-rest scores.

    Args:
        model_dir: Trained plain or spatial Matryoshka SAE run directory.
        dataset_name: One of the locality pipeline's supported datasets.
        device: Torch device on which CLIP and SAE inference run.

    Returns:
        Complete JSON-compatible aggregate, per-label, and per-image-label
        results. Patch vectors themselves are not retained.
    """
    spec, dataset, class_names, label_metadata = build_semantic_dataset(dataset_name)
    num_classes = len(class_names)
    control_scope = spec.get("different_label_control", "all_labels")
    if control_scope == "same_object" and any(
        "object_id" not in metadata for metadata in label_metadata
    ):
        raise ValueError("same_object controls require object_id metadata")

    training_config = OmegaConf.load(model_dir / ".hydra/config.yaml")
    clip_name = str(training_config.image_encoder.model_name)
    sae = MatryoshkaBatchTopKSAE.from_pretrained(
        model_dir / "checkpoints/trainer_0/ae.pt", device=device
    ).eval()
    if sae.threshold.item() < 0:
        raise ValueError("SAE must have a learned inference threshold")

    group_sizes = [int(size) for size in sae.group_sizes]
    boundaries = [int(index) for index in sae.group_indices[1:]]
    prefixes = [
        {"name": f"idx{index}", "num_concepts": boundary}
        for index, boundary in enumerate(boundaries)
    ]
    num_prefixes = len(prefixes)
    target_rest = [
        TargetRestAccumulator(num_classes, boundary) for boundary in boundaries
    ]

    clip_revision = resolve_clip_revision(training_config)
    clip_model = CLIPVisionModelWithProjection.from_pretrained(
        clip_name, revision=clip_revision
    )
    clip_model = clip_model.eval().to(device)
    processor = AutoImageProcessor.from_pretrained(
        clip_name, revision=clip_revision, use_fast=False
    )
    patch_size = int(clip_model.config.patch_size)
    if WINDOW_SIZE % patch_size:
        raise ValueError("window size must be divisible by CLIP patch size")
    expected_patches = (WINDOW_SIZE // patch_size) ** 2

    represented_images = torch.zeros(num_classes, dtype=torch.long)
    ground_truth_images = torch.zeros(num_classes, dtype=torch.long)
    missing_patch_images = torch.zeros(num_classes, dtype=torch.long)
    patch_observations = torch.zeros(num_classes, dtype=torch.long)
    effective_patch_weights = torch.zeros(num_classes, dtype=torch.float64)
    zero_observations = torch.zeros((num_prefixes, num_classes), dtype=torch.long)
    zero_weights = torch.zeros((num_prefixes, num_classes), dtype=torch.float64)
    zero_mean_regions = torch.zeros((num_prefixes, num_classes), dtype=torch.long)

    region_vector_sums = [
        torch.zeros((num_classes, boundary), dtype=torch.float64)
        for boundary in boundaries
    ]
    region_squared_norm_sums = torch.zeros(
        (num_prefixes, num_classes), dtype=torch.float64
    )
    direction_sums = [
        torch.zeros((num_classes, boundary), dtype=torch.float64)
        for boundary in boundaries
    ]
    direction_squared_norm_sums = torch.zeros(
        (num_prefixes, num_classes), dtype=torch.float64
    )

    intra_sums = torch.zeros((num_prefixes, num_classes), dtype=torch.float64)
    intra_squared_sums = torch.zeros_like(intra_sums)
    intra_counts = torch.zeros((num_prefixes, num_classes), dtype=torch.long)
    intra_control_sums = torch.zeros_like(intra_sums)
    intra_control_squared_sums = torch.zeros_like(intra_sums)
    intra_control_counts = torch.zeros_like(intra_counts)
    intra_gap_sums = torch.zeros_like(intra_sums)
    intra_gap_squared_sums = torch.zeros_like(intra_sums)
    intra_gap_counts = torch.zeros_like(intra_counts)

    same_image_patch_sums = [
        torch.zeros((num_classes, num_classes), dtype=torch.float64) for _ in boundaries
    ]
    same_image_direction_sums = [
        torch.zeros((num_classes, num_classes), dtype=torch.float64) for _ in boundaries
    ]
    cooccurring_images = torch.zeros((num_classes, num_classes), dtype=torch.long)
    image_label_results: list[dict] = []

    with torch.inference_mode():
        for image_index in tqdm(
            range(len(dataset)), desc="Comparing patches", unit="image"
        ):
            image, semantic_mask = dataset[image_index]
            image_name = dataset.image_names[image_index]
            gt_labels = image_labels(semantic_mask, num_classes)
            for label in gt_labels:
                ground_truth_images[label] += 1

            width, height = image.size
            if tuple(semantic_mask.shape) != (height, width):
                raise ValueError("image and semantic mask dimensions do not match")
            top_offsets = window_offsets(height, WINDOW_SIZE, WINDOW_STRIDE)
            left_offsets = window_offsets(width, WINDOW_SIZE, WINDOW_STRIDE)
            overlap_coverage = coverage_map(height, width, top_offsets, left_offsets)
            image_tensor = processor(
                images=image,
                return_tensors="pt",
                do_resize=False,
                do_center_crop=False,
            )["pixel_values"].to(device)

            image_vector_sums = [
                torch.zeros((num_classes, boundary), device=device, dtype=torch.float32)
                for boundary in boundaries
            ]
            image_weighted_squared_norms = torch.zeros(
                (num_prefixes, num_classes), device=device
            )
            image_zero_observations = torch.zeros(
                (num_prefixes, num_classes), device=device, dtype=torch.long
            )
            image_zero_weights = torch.zeros((num_prefixes, num_classes), device=device)
            image_patch_observations = torch.zeros(
                num_classes, device=device, dtype=torch.long
            )
            image_patch_weights = torch.zeros(num_classes, device=device)
            image_squared_patch_weights = torch.zeros(num_classes, device=device)
            unassigned_vector_sums = [
                torch.zeros(boundary, dtype=torch.float64, device=device)
                for boundary in boundaries
            ]
            unassigned_patch_weight = torch.zeros(
                (), dtype=torch.float64, device=device
            )

            for top in top_offsets:
                for left in left_offsets:
                    crop = image_tensor[
                        :, :, top : top + WINDOW_SIZE, left : left + WINDOW_SIZE
                    ]
                    codes = encode_patch_codes(clip_model, sae, crop)
                    if codes.shape != (expected_patches, boundaries[-1]):
                        raise ValueError(
                            f"unexpected SAE code shape: {tuple(codes.shape)}"
                        )

                    mask_crop = semantic_mask[
                        top : top + WINDOW_SIZE, left : left + WINDOW_SIZE
                    ]
                    labels = patch_labels_by_coverage(
                        mask_crop,
                        patch_size=patch_size,
                        num_classes=num_classes,
                    ).to(device)
                    weights = patch_overlap_weights(
                        overlap_coverage, top, left, patch_size, device
                    )
                    valid = labels >= 0
                    if torch.any(~valid):
                        unassigned_weights = weights[~valid].double()
                        unassigned_patch_weight += unassigned_weights.sum()
                        for prefix_index, boundary in enumerate(boundaries):
                            unassigned_codes = codes[~valid, :boundary]
                            norms = torch.linalg.vector_norm(unassigned_codes, dim=1)
                            unit_codes = (
                                unassigned_codes / norms.clamp_min(ZERO_EPS)[:, None]
                            )
                            unassigned_vector_sums[prefix_index] += (
                                unit_codes.double() * unassigned_weights[:, None]
                            ).sum(dim=0)
                    if not torch.any(valid):
                        continue
                    labels = labels[valid]
                    weights = weights[valid]
                    codes = codes[valid]

                    image_patch_observations += torch.bincount(
                        labels, minlength=num_classes
                    )
                    image_patch_weights.scatter_add_(0, labels, weights)
                    image_squared_patch_weights.scatter_add_(
                        0, labels, weights.square()
                    )

                    for prefix_index, boundary in enumerate(boundaries):
                        prefix_codes = codes[:, :boundary]
                        norms = torch.linalg.vector_norm(prefix_codes, dim=1)
                        nonzero = norms > ZERO_EPS
                        unit_codes = prefix_codes / norms.clamp_min(ZERO_EPS)[:, None]
                        image_vector_sums[prefix_index].index_add_(
                            0, labels, unit_codes * weights[:, None]
                        )
                        image_weighted_squared_norms[prefix_index].scatter_add_(
                            0, labels, weights.square() * nonzero
                        )
                        zero = ~nonzero
                        if torch.any(zero):
                            image_zero_observations[prefix_index] += torch.bincount(
                                labels[zero], minlength=num_classes
                            )
                            image_zero_weights[prefix_index].scatter_add_(
                                0, labels[zero], weights[zero]
                            )

            target_rest_weights = torch.cat(
                [image_patch_weights.double(), unassigned_patch_weight[None]]
            )
            target_rest_by_prefix = [
                accumulator.update(
                    torch.cat(
                        [
                            image_vector_sums[prefix].double(),
                            unassigned_vector_sums[prefix][None],
                        ],
                        dim=0,
                    ),
                    target_rest_weights,
                )
                for prefix, accumulator in enumerate(target_rest)
            ]

            selected_labels = (
                torch.nonzero(image_patch_weights > 0, as_tuple=False).flatten().cpu()
            )
            selected_set = set(selected_labels.tolist())
            for label in gt_labels:
                if label not in selected_set:
                    missing_patch_images[label] += 1
                    image_label_results.append(
                        {
                            "image": image_name,
                            "label": label,
                            "class_name": class_names[label],
                            **{
                                key: value
                                for key, value in label_metadata[label].items()
                                if key not in {"label", "class_name"}
                            },
                            "mask_pixels": int((semantic_mask == label).sum()),
                            "patch_observations": 0,
                            "effective_patch_weight": 0.0,
                            "intra_image_patch_similarity": [None for _ in prefixes],
                            "different_label_control": [None for _ in prefixes],
                            "target_vs_rest": [None for _ in prefixes],
                            "same_minus_different": [None for _ in prefixes],
                            "zero_activation_rate": [None for _ in prefixes],
                            "mean_vector_norm": [None for _ in prefixes],
                        }
                    )

            if not len(selected_labels):
                continue

            represented_images[selected_labels] += 1
            patch_observations[selected_labels] += image_patch_observations[
                selected_labels.to(device)
            ].cpu()
            effective_patch_weights[selected_labels] += (
                image_patch_weights[selected_labels.to(device)].double().cpu()
            )

            selected_device = selected_labels.to(device)
            selected_weights = image_patch_weights[selected_device].double().cpu()
            selected_squared_weights = (
                image_squared_patch_weights[selected_device].double().cpu()
            )
            cooccurring_images[selected_labels[:, None], selected_labels[None, :]] += 1

            means_by_prefix: list[torch.Tensor] = []
            directions_by_prefix: list[torch.Tensor] = []
            intra_by_prefix: list[list[float | None]] = []
            control_by_prefix: list[list[float | None]] = []

            for prefix_index in range(num_prefixes):
                weighted_sums = (
                    image_vector_sums[prefix_index][selected_device].double().cpu()
                )
                means = weighted_sums / selected_weights[:, None]
                directions = F.normalize(means, dim=1, eps=ZERO_EPS)
                means_by_prefix.append(means)
                directions_by_prefix.append(directions)

                region_vector_sums[prefix_index][selected_labels] += means
                mean_squared_norms = means.square().sum(dim=1)
                region_squared_norm_sums[prefix_index, selected_labels] += (
                    mean_squared_norms
                )
                direction_sums[prefix_index][selected_labels] += directions
                direction_squared_norm_sums[prefix_index, selected_labels] += (
                    directions.square().sum(dim=1)
                )
                zero_mean_regions[prefix_index, selected_labels] += (
                    mean_squared_norms <= ZERO_EPS
                )

                zero_observations[prefix_index, selected_labels] += (
                    image_zero_observations[prefix_index, selected_device].cpu()
                )
                zero_weights[prefix_index, selected_labels] += (
                    image_zero_weights[prefix_index, selected_device].double().cpu()
                )

                weighted_norms = (
                    image_weighted_squared_norms[prefix_index, selected_device]
                    .double()
                    .cpu()
                )
                intra_values = []
                for position in range(len(selected_labels)):
                    value = weighted_intra_pair_similarity(
                        weighted_sums[position],
                        float(selected_weights[position]),
                        float(selected_squared_weights[position]),
                        float(weighted_norms[position]),
                    )
                    intra_values.append(value)
                    if value is not None:
                        label = int(selected_labels[position])
                        intra_sums[prefix_index, label] += value
                        intra_squared_sums[prefix_index, label] += value * value
                        intra_counts[prefix_index, label] += 1
                intra_by_prefix.append(intra_values)

                patch_matrix = means @ means.T
                direction_matrix = directions @ directions.T
                same_image_patch_sums[prefix_index][
                    selected_labels[:, None], selected_labels[None, :]
                ] += patch_matrix
                same_image_direction_sums[prefix_index][
                    selected_labels[:, None], selected_labels[None, :]
                ] += direction_matrix

                controls: list[float | None] = []
                for position, label_tensor in enumerate(selected_labels):
                    label = int(label_tensor)
                    peer_positions = [
                        peer_position
                        for peer_position, peer_tensor in enumerate(selected_labels)
                        if is_different_label_control(
                            label,
                            int(peer_tensor),
                            label_metadata,
                            control_scope,
                        )
                    ]
                    value = (
                        float(patch_matrix[position, peer_positions].mean())
                        if peer_positions
                        else None
                    )
                    controls.append(value)
                    if value is not None:
                        label = int(selected_labels[position])
                        intra_control_sums[prefix_index, label] += value
                        intra_control_squared_sums[prefix_index, label] += value * value
                        intra_control_counts[prefix_index, label] += 1
                        same = intra_values[position]
                        if same is not None:
                            gap = same - value
                            intra_gap_sums[prefix_index, label] += gap
                            intra_gap_squared_sums[prefix_index, label] += gap * gap
                            intra_gap_counts[prefix_index, label] += 1
                control_by_prefix.append(controls)

            for position, label_tensor in enumerate(selected_labels):
                label = int(label_tensor)
                raw_count = int(image_patch_observations[label].cpu())
                total_weight = float(image_patch_weights[label].cpu())
                record = {
                    "image": image_name,
                    "label": label,
                    "class_name": class_names[label],
                    **{
                        key: value
                        for key, value in label_metadata[label].items()
                        if key not in {"label", "class_name"}
                    },
                    "mask_pixels": int((semantic_mask == label).sum()),
                    "patch_observations": raw_count,
                    "effective_patch_weight": total_weight,
                    "intra_image_pair_weight": float(
                        selected_weights[position] ** 2
                        - selected_squared_weights[position]
                    ),
                    "intra_image_patch_similarity": [
                        intra_by_prefix[prefix][position]
                        for prefix in range(num_prefixes)
                    ],
                    "different_label_control": [
                        control_by_prefix[prefix][position]
                        for prefix in range(num_prefixes)
                    ],
                    "target_vs_rest": [
                        values[label] for values in target_rest_by_prefix
                    ],
                    "same_minus_different": [
                        _optional_difference(
                            intra_by_prefix[prefix][position],
                            control_by_prefix[prefix][position],
                        )
                        for prefix in range(num_prefixes)
                    ],
                    "zero_activation_rate": [
                        float(
                            image_zero_weights[prefix, label].cpu()
                            / image_patch_weights[label].cpu()
                        )
                        for prefix in range(num_prefixes)
                    ],
                    "mean_vector_norm": [
                        float(means_by_prefix[prefix][position].norm())
                        for prefix in range(num_prefixes)
                    ],
                }
                image_label_results.append(record)

            del image_tensor, image_vector_sums

    cross_patch_same: list[list[float | None]] = [
        [None for _ in range(num_classes)] for _ in boundaries
    ]
    cross_direction_same: list[list[float | None]] = [
        [None for _ in range(num_classes)] for _ in boundaries
    ]
    for prefix_index in range(num_prefixes):
        for label in range(num_classes):
            count = int(represented_images[label])
            cross_patch_same[prefix_index][label] = cross_image_pair_mean(
                region_vector_sums[prefix_index][label],
                float(region_squared_norm_sums[prefix_index, label]),
                count,
            )
            cross_direction_same[prefix_index][label] = cross_image_pair_mean(
                direction_sums[prefix_index][label],
                float(direction_squared_norm_sums[prefix_index, label]),
                count,
            )

    cross_patch_control: list[list[float | None]] = [
        [None for _ in range(num_classes)] for _ in boundaries
    ]
    cross_direction_control: list[list[float | None]] = [
        [None for _ in range(num_classes)] for _ in boundaries
    ]
    control_label_counts = torch.zeros(num_classes, dtype=torch.long)
    for label_a in range(num_classes):
        for label_b in range(label_a + 1, num_classes):
            if not is_different_label_control(
                label_a,
                label_b,
                label_metadata,
                control_scope,
            ):
                continue
            pair_count = int(represented_images[label_a]) * int(
                represented_images[label_b]
            ) - int(cooccurring_images[label_a, label_b])
            if pair_count <= 0:
                continue
            control_label_counts[label_a] += 1
            control_label_counts[label_b] += 1
            for prefix_index in range(num_prefixes):
                patch_total = float(
                    region_vector_sums[prefix_index][label_a]
                    @ region_vector_sums[prefix_index][label_b]
                ) - float(same_image_patch_sums[prefix_index][label_a, label_b])
                direction_total = float(
                    direction_sums[prefix_index][label_a]
                    @ direction_sums[prefix_index][label_b]
                ) - float(same_image_direction_sums[prefix_index][label_a, label_b])
                patch_value = max(-1.0, min(1.0, patch_total / pair_count))
                direction_value = max(-1.0, min(1.0, direction_total / pair_count))
                for label, value, destination in (
                    (label_a, patch_value, cross_patch_control),
                    (label_b, patch_value, cross_patch_control),
                    (label_a, direction_value, cross_direction_control),
                    (label_b, direction_value, cross_direction_control),
                ):
                    current = destination[prefix_index][label]
                    destination[prefix_index][label] = (current or 0.0) + value

    for label in range(num_classes):
        count = int(control_label_counts[label])
        if count == 0:
            continue
        for prefix_index in range(num_prefixes):
            cross_patch_control[prefix_index][label] /= count
            cross_direction_control[prefix_index][label] /= count

    per_label = []
    for label, class_name in enumerate(class_names):
        if int(ground_truth_images[label]) == 0:
            continue
        intra_same_summaries = [
            moment_summary(
                float(intra_sums[prefix, label]),
                float(intra_squared_sums[prefix, label]),
                int(intra_counts[prefix, label]),
            )
            for prefix in range(num_prefixes)
        ]
        intra_control_summaries = [
            moment_summary(
                float(intra_control_sums[prefix, label]),
                float(intra_control_squared_sums[prefix, label]),
                int(intra_control_counts[prefix, label]),
            )
            for prefix in range(num_prefixes)
        ]
        intra_gap_summaries = [
            moment_summary(
                float(intra_gap_sums[prefix, label]),
                float(intra_gap_squared_sums[prefix, label]),
                int(intra_gap_counts[prefix, label]),
            )
            for prefix in range(num_prefixes)
        ]
        patch_same = [cross_patch_same[prefix][label] for prefix in range(num_prefixes)]
        patch_control = [
            cross_patch_control[prefix][label] for prefix in range(num_prefixes)
        ]
        direction_same = [
            cross_direction_same[prefix][label] for prefix in range(num_prefixes)
        ]
        direction_control = [
            cross_direction_control[prefix][label] for prefix in range(num_prefixes)
        ]
        target_rest_summaries = [
            accumulator.summary(label) for accumulator in target_rest
        ]
        per_label.append(
            {
                "label": label,
                "class_name": class_name,
                **{
                    key: value
                    for key, value in label_metadata[label].items()
                    if key not in {"label", "class_name"}
                },
                "ground_truth_images": int(ground_truth_images[label]),
                "represented_images": int(represented_images[label]),
                "missing_patch_images": int(missing_patch_images[label]),
                "same_label_image_pairs": int(represented_images[label])
                * (int(represented_images[label]) - 1)
                // 2,
                "patch_observations": int(patch_observations[label]),
                "effective_patch_weight": float(effective_patch_weights[label]),
                "raw_zero_activation_rate": [
                    (
                        float(zero_observations[prefix, label])
                        / int(patch_observations[label])
                        if int(patch_observations[label])
                        else None
                    )
                    for prefix in range(num_prefixes)
                ],
                "weighted_zero_activation_rate": [
                    (
                        float(zero_weights[prefix, label])
                        / float(effective_patch_weights[label])
                        if float(effective_patch_weights[label]) > 0
                        else None
                    )
                    for prefix in range(num_prefixes)
                ],
                "zero_mean_regions": [
                    int(zero_mean_regions[prefix, label])
                    for prefix in range(num_prefixes)
                ],
                "intra_image_patch_similarity": {
                    "same_label": intra_same_summaries,
                    "different_label_control": intra_control_summaries,
                    "same_minus_different": intra_gap_summaries,
                },
                "cross_image_patch_comparison": {
                    "same_label": patch_same,
                    "different_label_control": patch_control,
                    "same_minus_different": [
                        _optional_difference(same, control)
                        for same, control in zip(patch_same, patch_control, strict=True)
                    ],
                    "num_control_labels": int(control_label_counts[label]),
                },
                "cross_image_label_means_comparison": {
                    "same_label": direction_same,
                    "different_label_control": direction_control,
                    "same_minus_different": [
                        _optional_difference(same, control)
                        for same, control in zip(
                            direction_same, direction_control, strict=True
                        )
                    ],
                    "num_control_labels": int(control_label_counts[label]),
                },
                "target_vs_rest": {
                    metric: [summary[metric] for summary in target_rest_summaries]
                    for metric in ("within_image", "across_images")
                },
            }
        )

    def overall_for(metric: str) -> dict:
        """Macro-average one per-label metric block over semantic labels."""
        if metric == "intra_image_patch_similarity":
            same = [
                [entry[metric]["same_label"][p]["mean"] for entry in per_label]
                for p in range(num_prefixes)
            ]
            control = [
                [
                    entry[metric]["different_label_control"][p]["mean"]
                    for entry in per_label
                ]
                for p in range(num_prefixes)
            ]
            gap = [
                [
                    entry[metric]["same_minus_different"][p]["mean"]
                    for entry in per_label
                ]
                for p in range(num_prefixes)
            ]
        else:
            same = [
                [entry[metric]["same_label"][p] for entry in per_label]
                for p in range(num_prefixes)
            ]
            control = [
                [entry[metric]["different_label_control"][p] for entry in per_label]
                for p in range(num_prefixes)
            ]
            gap = [
                [entry[metric]["same_minus_different"][p] for entry in per_label]
                for p in range(num_prefixes)
            ]
        return {
            "same_label": [macro_summary(values) for values in same],
            "different_label_control": [macro_summary(values) for values in control],
            "same_minus_different": [macro_summary(values) for values in gap],
        }

    total_observations = int(patch_observations.sum())
    total_effective_weight = float(effective_patch_weights.sum())
    results = {
        "metric": "cross_image_comparison",
        "model_dir": str(model_dir),
        "dataset": dataset_name,
        "image_encoder": clip_name,
        "use_spatial_loss": bool(training_config.sae.use_spatial_loss),
        "dictionary_size": boundaries[-1],
        "group_sizes": group_sizes,
        "prefixes": prefixes,
        "patch_selection": {
            "minimum_label_coverage": MIN_LABEL_COVERAGE,
            "patch_size": patch_size,
            "window_size": WINDOW_SIZE,
            "window_stride": WINDOW_STRIDE,
            "resize_scale": list(spec["resize_scale"]),
            "overlap_weighting": "inverse_window_coverage_at_patch_center",
        },
        "averaging": {
            "intra_image_patch_similarity": (
                "patch pairs -> image-label regions -> labels"
            ),
            "cross_image_patch_comparison": (
                "cross-image patch pairs -> image pairs -> labels"
            ),
            "cross_image_label_means_comparison": (
                "image-label mean directions -> image pairs -> labels"
            ),
            "label_weighting": "equal",
            "image_pair_weighting": "equal",
            "zero_vector_policy": "include as cosine zero",
            "different_label_control": control_scope,
            "target_vs_rest": {
                "rest_selection": (
                    "all patches not assigned the target label, including unassigned patches"
                ),
                "within_image": (
                    "overlap-weighted patch pairs -> image-label regions -> labels"
                ),
                "across_images": (
                    "overlap-weighted patch pairs -> ordered distinct image pairs -> labels"
                ),
                "comparison_images": (
                    "all dataset images with nonempty rest, including target-absent images"
                ),
                "region_means": "means of unit patch codes, without renormalization",
                "empty_set_policy": (
                    "null for an empty target or rest; excluded from the corresponding mean"
                ),
            },
        },
        "counts": {
            "dataset_images": len(dataset),
            "evaluated_labels": len(per_label),
            "image_label_records": len(image_label_results),
            "represented_image_label_regions": int(represented_images.sum()),
            "missing_patch_image_label_regions": int(missing_patch_images.sum()),
            "patch_observations": total_observations,
            "effective_patch_weight": total_effective_weight,
        },
        "overall": {
            "intra_image_patch_similarity": overall_for("intra_image_patch_similarity"),
            "cross_image_patch_comparison": overall_for("cross_image_patch_comparison"),
            "cross_image_label_means_comparison": overall_for(
                "cross_image_label_means_comparison"
            ),
            "target_vs_rest": {
                metric: [
                    macro_summary(
                        [
                            entry["target_vs_rest"][metric][prefix]["mean"]
                            for entry in per_label
                        ]
                    )
                    for prefix in range(num_prefixes)
                ]
                for metric in ("within_image", "across_images")
            },
            "raw_zero_activation_rate": [
                (
                    float(zero_observations[prefix].sum()) / total_observations
                    if total_observations
                    else None
                )
                for prefix in range(num_prefixes)
            ],
            "weighted_zero_activation_rate": [
                (
                    float(zero_weights[prefix].sum()) / total_effective_weight
                    if total_effective_weight > 0
                    else None
                )
                for prefix in range(num_prefixes)
            ],
            "zero_mean_regions": [
                int(zero_mean_regions[prefix].sum()) for prefix in range(num_prefixes)
            ],
        },
        "per_label": per_label,
        "per_image_label": image_label_results,
    }
    if spec.get("classes_from_dataset", False):
        results.update(
            {
                "split": spec["builder_kwargs"]["split"],
                "label_level": spec["builder_kwargs"]["label_level"],
                "label_metadata": label_metadata,
            }
        )
    return results


def main() -> None:
    """Parse arguments, evaluate one model-dataset pair, and save JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Dataset result directory containing metrics.json; "
            "never overwrites existing results"
        ),
    )
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else model_dir / "evaluation/cross_image_comparison" / args.dataset
    )
    output_path = output_dir / "metrics.json"
    if output_path.exists():
        raise FileExistsError(f"results already exist: {output_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = cross_image_comparison(model_dir, args.dataset, args.device)
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    prefix = -1
    overall = results["overall"]
    intra = overall["intra_image_patch_similarity"]["same_label"][prefix]["mean"]
    cross_patch = overall["cross_image_patch_comparison"]["same_label"][prefix]["mean"]
    cross_mean = overall["cross_image_label_means_comparison"]["same_label"][prefix][
        "mean"
    ]
    print(
        "Full dictionary: "
        f"intra={intra}, cross-patch={cross_patch}, "
        f"cross-mean={cross_mean} -> {output_path}"
    )


if __name__ == "__main__":
    main()
