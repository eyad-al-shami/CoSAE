"""Shared ImageNet, native-attribution, and raw-storage helpers for C2."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
)
from torch import Tensor
from torchvision.transforms import v2
from torchvision.transforms.functional import normalize
from tqdm import tqdm


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ConceptScope = Literal["regularized", "all"]
CONCEPT_SCOPES = ("regularized", "all")
C2_REFERENCE_MODELS = ("dinov2", "tipsv2_b14")


def c2_reference_root(c2_root: Path, reference_model: str) -> Path:
    """Keep legacy DINO paths and isolate TIPSv2 results below its model key.

    Args:
        c2_root: A run's ``evaluation/c2`` directory.
        reference_model: ``dinov2`` or ``tipsv2_b14``.

    Returns:
        Root to pass to ``c2_scope_dir``. Unknown references raise ValueError.
    """
    if reference_model not in C2_REFERENCE_MODELS:
        raise ValueError(f"C2 reference_model must be one of {C2_REFERENCE_MODELS}")
    if reference_model == "dinov2":
        return c2_root
    return c2_root / reference_model


def require_concept_scope(value: object) -> ConceptScope:
    """Validate and return a C2 concept scope.

    Args:
        value: Configuration or command-line value to validate.

    Returns:
        ``"regularized"`` or ``"all"``.
    """
    scope = str(value)
    if scope not in CONCEPT_SCOPES:
        raise ValueError("concept_scope must be 'regularized' or 'all'")
    return cast(ConceptScope, scope)


def resolve_concept_range(
    sae: MatryoshkaBatchTopKSAE,
    concept_scope: ConceptScope,
    regularized_last_group_idx: int | None,
) -> tuple[int, int, int]:
    """Resolve the cumulative SAE concept range selected for C2.

    Args:
        sae: Loaded Matryoshka SAE.
        concept_scope: Whether to evaluate the regularized prefix or all
            concepts.
        regularized_last_group_idx: Model- or family-derived regularized group
            index. Required only for ``regularized``.

    Returns:
        Inclusive start, exclusive end, and last evaluated group index.
    """
    if concept_scope == "all":
        return 0, int(sae.dict_size), int(sae.active_groups) - 1
    if regularized_last_group_idx is None:
        raise ValueError("regularized scope requires a saved group index")
    if not 0 <= regularized_last_group_idx < sae.active_groups:
        raise ValueError(
            "Saved regularized group index must be in "
            f"[0, {sae.active_groups - 1}], found {regularized_last_group_idx}"
        )
    return (
        0,
        int(sae.group_indices[regularized_last_group_idx + 1]),
        regularized_last_group_idx,
    )


def standalone_regularized_group_idx(
    use_spatial_loss: bool,
    concept_scope: ConceptScope,
    saved_group_idx: int,
) -> int | None:
    """Resolve the path/range index for a standalone C2 evaluation."""
    if use_spatial_loss:
        return saved_group_idx
    if concept_scope == "regularized":
        raise ValueError("Standalone plain SAEs support only concept_scope=all")
    return None


def c2_scope_dir(
    c2_root: Path,
    concept_scope: ConceptScope,
    use_spatial_loss: bool,
    regularized_last_group_idx: int | None,
) -> Path:
    """Return the canonical C2 result or log directory for one model.

    Full-dictionary (``all``) results are stored once under ``c2/all`` for
    every model. Regularized-scope results (and matched plain baselines)
    are stored under ``c2/idxN``.
    """
    if concept_scope == "all":
        return c2_root / "all"
    if regularized_last_group_idx is None:
        raise ValueError("This C2 layout requires a saved group index")
    return c2_root / f"idx{regularized_last_group_idx}"


class ImageNetRgbCollator:
    """Apply the saved CLIP geometry and return RGB in [0, 1], as TIPS expects.

    Args:
        resize_size: Shortest-edge resize used for the cached CLIP features.
        crop_size: Height and width used for the cached CLIP features.
    """

    def __init__(self, resize_size: int, crop_size: tuple[int, int]) -> None:
        self.transform = v2.Compose(
            [
                v2.Resize(
                    resize_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                v2.CenterCrop(crop_size),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    def __call__(self, batch: list[tuple[object, int]]) -> tuple[Tensor, Tensor]:
        """Transform and stack one ``ImageFolder`` batch."""
        images, labels = zip(*batch, strict=True)
        return (
            torch.stack([self.transform(image) for image in images]),
            torch.tensor(labels, dtype=torch.long),
        )


class ImageNetDinoCollator(ImageNetRgbCollator):
    """Apply the same crop with the original DINO/AnyUp ImageNet normalization."""

    def __init__(self, resize_size: int, crop_size: tuple[int, int]) -> None:
        super().__init__(resize_size, crop_size)
        self.transform = v2.Compose(
            [*self.transform.transforms, v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        )


@torch.inference_mode()
def collect_group_presence(
    clip_features: np.memmap,
    sae: MatryoshkaBatchTopKSAE,
    group_start: int,
    group_end: int,
    batch_size: int,
    device: str,
) -> Tensor:
    """Sum a selected range of patch activations into image-level presences.

    Args:
        clip_features: Cached CLIP features shaped ``[images, patches, dim]``.
        sae: Loaded trained Matryoshka SAE.
        group_start: Inclusive feature index of the selected group range.
        group_end: Exclusive feature index of the selected group range.
        batch_size: Number of images encoded per SAE batch.
        device: Device used for SAE inference.

    Returns:
        Float32 presences shaped ``[images, selected_group_features]``.
    """
    num_images, num_patches, activation_dim = clip_features.shape
    all_presence = torch.empty(
        (num_images, group_end - group_start),
        dtype=torch.float32,
    )

    for start in tqdm(
        range(0, num_images, batch_size),
        desc="Collecting concept presences",
        unit="batch",
    ):
        end = min(start + batch_size, num_images)
        inputs = torch.from_numpy(np.array(clip_features[start:end], copy=True)).to(
            device=device, dtype=sae.W_enc.dtype
        )
        encoded = sae.encode(
            inputs.reshape(-1, activation_dim),
            use_threshold=True,
        ).reshape(end - start, num_patches, sae.dict_size)
        all_presence[start:end] = (
            encoded[:, :, group_start:group_end].sum(dim=1).cpu().float()
        )

    if not torch.isfinite(all_presence).all():
        raise ValueError("SAE concept presences contain non-finite values")
    if torch.any(all_presence < 0):
        raise ValueError("SAE concept presences must be nonnegative")
    return all_presence


@torch.inference_mode()
def get_dense_semantic_features(
    semantic_model: torch.nn.Module,
    upsampler: torch.nn.Module,
    images: Tensor,
) -> Tensor:
    """Extract DINOv2 patch features and upsample them with AnyUp."""
    patch_tokens = semantic_model.forward_features(images)["x_norm_patchtokens"]
    return _upsample_semantic_tokens(patch_tokens, upsampler, images)


@torch.inference_mode()
def get_dense_tips_features(
    semantic_model: torch.nn.Module,
    upsampler: torch.nn.Module,
    images: Tensor,
) -> Tensor:
    """Extract ordinary TIPSv2 patch embeddings, then apply the same AnyUp.

    Args:
        semantic_model: Official pinned TIPSv2 model exposing ``encode_image``.
        upsampler: The same AnyUp checkpoint used for DINO C2.
        images: Float RGB crops in [0, 1], shaped [B, 3, H, W].

    Returns:
        Dense features [B, D, H, W], without per-patch L2 normalization.
        Only AnyUp receives ImageNet-normalized images. Invalid image ranges,
        grids, or token shapes raise ValueError rather than changing geometry.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("TIPSv2 images must have shape [B, 3, H, W]")
    if not images.is_floating_point() or not torch.isfinite(images).all():
        raise ValueError("TIPSv2 images must be finite floating-point RGB")
    if torch.any(images < 0) or torch.any(images > 1):
        raise ValueError("TIPSv2 images must be in [0, 1], without normalization")
    height, width = images.shape[-2:]
    patch_size = int(semantic_model.config.patch_size)
    if height != width or height % patch_size:
        raise ValueError("TIPSv2 C2 crops must be square and divisible by patch size")
    patch_tokens = semantic_model.encode_image(images).patch_tokens
    expected_shape = (
        len(images),
        (height // patch_size) ** 2,
        semantic_model.vision_encoder.embed_dim,
    )
    if tuple(patch_tokens.shape) != expected_shape:
        raise ValueError(f"TIPSv2 patch tokens must have shape {expected_shape}")
    guide_images = normalize(images, IMAGENET_MEAN, IMAGENET_STD)
    return _upsample_semantic_tokens(patch_tokens, upsampler, guide_images)


def _upsample_semantic_tokens(
    patch_tokens: Tensor,
    upsampler: torch.nn.Module,
    images: Tensor,
) -> Tensor:
    """Reshape a square patch grid and apply AnyUp with its normalized RGB guide."""
    grid_size = math.isqrt(patch_tokens.shape[1])
    if grid_size * grid_size != patch_tokens.shape[1]:
        raise ValueError("Semantic patch tokens do not form a square grid")

    low_resolution = patch_tokens.reshape(
        len(images),
        grid_size,
        grid_size,
        patch_tokens.shape[-1],
    ).permute(0, 3, 1, 2)
    high_resolution = upsampler(images, low_resolution)
    if high_resolution.ndim != 4:
        raise ValueError("AnyUp output must have shape [B, D, H, W]")
    if high_resolution.shape[0] != len(images):
        raise ValueError("AnyUp output batch size does not match the images")
    if high_resolution.shape[1] != patch_tokens.shape[-1]:
        raise ValueError("AnyUp output feature dimension does not match the tokens")
    if high_resolution.shape[-2:] != images.shape[-2:]:
        raise ValueError("AnyUp output spatial size does not match the images")
    return high_resolution


def attribution_pixel_counts(attribution: Tensor) -> Tensor:
    """Count pixels containing the first 80% of each map's mass."""
    sorted_values = torch.sort(
        attribution.flatten(start_dim=1),
        descending=True,
    ).values
    cumulative_mass = sorted_values.cumsum(dim=1) / sorted_values.sum(
        dim=1,
        keepdim=True,
    )
    return (cumulative_mass >= 0.8).to(torch.int64).argmax(dim=1) + 1


def make_raw_rows(
    concept_ids: Tensor,
    presences: Tensor,
    image_indices: Tensor,
    labels: Tensor,
    attribution_pixels: Tensor,
    encodings: Tensor,
) -> np.ndarray:
    """Create rows in FaCT's raw C2 storage layout.

    The first five columns contain concept ID, presence, image index, class
    label, and attribution-pixel count. Remaining columns store the semantic
    encoding.
    """
    count = len(concept_ids)
    metadata_vectors = (
        concept_ids,
        presences,
        image_indices,
        labels,
        attribution_pixels,
    )
    if any(len(vector) != count for vector in metadata_vectors):
        raise ValueError("Raw-encoding metadata columns have different lengths")
    if encodings.ndim != 2 or encodings.shape[0] != count:
        raise ValueError("Raw encodings do not align with their metadata")

    metadata = torch.stack(metadata_vectors, dim=1).cpu().double().numpy()
    return np.concatenate(
        [metadata, encodings.cpu().double().numpy()],
        axis=1,
    )


def flush_raw_rows(
    buffered_rows: list[np.ndarray],
    output_dir: Path,
    part_index: int,
) -> Path:
    """Write one raw-encoding chunk and clear its in-memory rows."""
    if not buffered_rows:
        raise ValueError("Cannot flush an empty raw-encoding buffer")
    output_path = output_dir / f"part_{part_index:05d}.npy"
    if output_path.exists():
        raise FileExistsError(f"Raw-encoding chunk already exists: {output_path}")
    np.save(output_path, np.concatenate(buffered_rows, axis=0), allow_pickle=False)
    buffered_rows.clear()
    return output_path
