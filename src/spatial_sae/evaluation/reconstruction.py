"""Reconstruction metrics shared by training and offline evaluation."""

from __future__ import annotations

from torch import Tensor


def reconstruction_r2(
    activations: Tensor,
    reconstruction: Tensor,
) -> Tensor:
    """Measure reconstruction quality against the feature-wise mean baseline.

    Args:
        activations: Original activation vectors shaped ``[samples, features]``.
        reconstruction: SAE reconstruction with the same shape.

    Returns:
        Scalar coefficient of determination. One is exact reconstruction, zero
        matches reconstruction by the feature-wise sample mean, and negative
        values are worse than that baseline.

    Raises:
        ValueError: If the tensors are not aligned matrices or the original
            activations have no variation.
    """
    if activations.shape != reconstruction.shape:
        raise ValueError("R-squared requires aligned activation matrices")
    if activations.ndim != 2 or activations.numel() == 0:
        raise ValueError("R-squared requires nonempty [samples, features] matrices")

    original = activations.float()
    reconstructed = reconstruction.float()
    feature_mean = original.mean(dim=0, keepdim=True)
    residual_sum_of_squares = (original - reconstructed).square().sum()
    total_sum_of_squares = (original - feature_mean).square().sum()
    if total_sum_of_squares.item() <= 0:
        raise ValueError("R-squared is undefined for zero total variation")
    return 1 - residual_sum_of_squares / total_sum_of_squares


__all__ = ["reconstruction_r2"]
