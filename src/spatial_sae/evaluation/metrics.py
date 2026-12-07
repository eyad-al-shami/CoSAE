"""General metrics for evaluating SAE activations."""

import torch
import torch.nn.functional as F
from torch import Tensor

LOCALITY_ENERGY_FRACTION = 0.9
LOCALITY_IOU_EPSILON = 1e-08


def binarize_concept_activation_maps(
    activation_maps: Tensor, energy_fraction: float = LOCALITY_ENERGY_FRACTION
) -> Tensor:
    """Convert soft concept activation maps into binary locality masks.

    Following CFM, pixels are sorted from strongest to weakest and the
    smallest set containing ``energy_fraction`` of the total activation
    (90 percent by default) is retained.
    Ties at the cutoff are all retained. An all-zero concept map produces an
    empty mask.

    Args:
        activation_maps: Non-negative concept maps shaped ``[C, H, W]``.
        energy_fraction: Fraction of each map's total activation to retain.

    Returns:
        Boolean concept masks shaped ``[C, H, W]``.

    Example:
        ``masks = binarize_concept_activation_maps(concept_maps)``
    """
    if activation_maps.ndim != 3:
        raise ValueError("activation_maps must have shape [C, H, W]")
    if not activation_maps.is_floating_point():
        raise ValueError("activation_maps must be a floating-point tensor")
    if torch.any(activation_maps < 0):
        raise ValueError("activation_maps must be non-negative")
    masks = torch.zeros_like(activation_maps, dtype=torch.bool)
    for concept_index, concept_map in enumerate(activation_maps):
        total_activation = concept_map.sum()
        if total_activation == 0:
            continue
        sorted_values = torch.sort(concept_map.flatten(), descending=True).values
        cumulative_energy = torch.cumsum(sorted_values, dim=0)
        cutoff_index = torch.searchsorted(
            cumulative_energy, energy_fraction * total_activation
        )
        threshold = sorted_values[cutoff_index]
        masks[concept_index] = (concept_map > 0) & (concept_map >= threshold)
    return masks


def compute_concept_ious(concept_masks: Tensor, label_mask: Tensor) -> Tensor:
    """Compute CFM IoU between every concept and one semantic label mask.

    Args:
        concept_masks: Boolean concept masks shaped ``[C, H, W]``.
        label_mask: Boolean semantic mask shaped ``[H, W]``.

    Returns:
        IoU values shaped ``[C]`` in the same concept order.
    """
    if concept_masks.ndim != 3:
        raise ValueError("concept_masks must have shape [C, H, W]")
    if label_mask.ndim != 2:
        raise ValueError("label_mask must have shape [H, W]")
    if concept_masks.dtype != torch.bool or label_mask.dtype != torch.bool:
        raise ValueError("concept_masks and label_mask must be boolean tensors")
    if concept_masks.shape[1:] != label_mask.shape:
        raise ValueError("concept masks and label mask must have the same size")
    if not torch.any(label_mask):
        raise ValueError("label_mask must contain at least one positive pixel")
    intersection = (concept_masks & label_mask).sum(dim=(1, 2)).float()
    union = (concept_masks | label_mask).sum(dim=(1, 2)).float()
    return intersection / (union + LOCALITY_IOU_EPSILON)


def dilate_label_mask(label_mask: Tensor) -> Tensor:
    """Dilate a binary semantic-label mask with CFM's 3x3 kernel.

    Args:
        label_mask: Nonempty Boolean label mask shaped ``[H, W]``.

    Returns:
        Boolean mask shaped ``[H, W]`` after one-pixel dilation.
    """
    if label_mask.ndim != 2 or label_mask.dtype != torch.bool:
        raise ValueError("label_mask must be a boolean [H, W] tensor")
    if not torch.any(label_mask):
        raise ValueError("label_mask must contain at least one positive pixel")
    return F.max_pool2d(
        label_mask[None, None].float(), kernel_size=3, stride=1, padding=1
    )[0, 0].bool()
