"""Patch-pair targets shared by spatial supervision sources."""

from typing import NamedTuple

import torch
from torch import Tensor


class PairMasks(NamedTuple):
    """Boolean masks identifying positive and negative ordered patch pairs."""

    positive: Tensor
    negative: Tensor


def semantic_pair_masks(
    patch_labels: Tensor,
    ignore_index: int = -1,
) -> PairMasks:
    """Build within-image pair targets from semantic patch labels.

    Two valid patches form a positive pair when their labels match and a
    negative pair when their labels differ. Self-pairs and every pair touching
    ``ignore_index`` are excluded from both masks.

    Args:
        patch_labels: Integer labels shaped ``[batch, patches]``.
        ignore_index: Label used for ambiguous or unlabeled patches.

    Returns:
        Positive and negative boolean masks shaped ``[batch, patches, patches]``.

    Raises:
        ValueError: If labels are not a two-dimensional integer tensor or use
            values below ``ignore_index``.
    """
    if patch_labels.ndim != 2:
        raise ValueError("patch_labels must have shape [batch, patches]")
    if patch_labels.dtype == torch.bool or patch_labels.is_floating_point():
        raise ValueError("patch_labels must use an integer dtype")
    if (patch_labels < ignore_index).any():
        raise ValueError(f"patch_labels cannot be smaller than {ignore_index}")

    valid = patch_labels != ignore_index
    valid_pairs = valid.unsqueeze(-1) & valid.unsqueeze(-2)
    same_label = patch_labels.unsqueeze(-1) == patch_labels.unsqueeze(-2)
    self_pairs = torch.eye(
        patch_labels.shape[1],
        device=patch_labels.device,
        dtype=torch.bool,
    ).unsqueeze(0)
    valid_pairs = valid_pairs & ~self_pairs

    return PairMasks(
        positive=valid_pairs & same_label,
        negative=valid_pairs & ~same_label,
    )
