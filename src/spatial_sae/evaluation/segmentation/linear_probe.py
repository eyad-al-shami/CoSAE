"""Frozen visual features and semantic-mask metrics for linear segmentation.

The backbone returns one non-normalized feature map, not class scores. A
separate MMSeg FCNHead with zero hidden convolutions provides the affine
readout. See DEVELOPMENT.md for the protocol and commands.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from mmengine.evaluator import BaseMetric
from mmseg.registry import MODELS
from torch import Tensor, nn

IGNORE_LABEL = 255
BOUNDARY_RATIO = 0.02


@MODELS.register_module()
class FrozenClipPatchBackbone(nn.Module):
    """Extract [B,D,H/patch,W/patch] features from normalized RGB inputs.

    ``encoder`` is CLIPVisionModelWithProjection, without a text encoder.
    ``sae`` is either None (original features) or a frozen full-dictionary
    SAE. Reconstruction uses its saved threshold and includes decoder bias,
    without a residual bypass or feature normalization after decoding.
    """

    def __init__(self, encoder: nn.Module, sae: nn.Module | None = None) -> None:
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.sae = None if sae is None else sae.eval().requires_grad_(False)
        self.patch_size = int(encoder.vision_model.config.patch_size)
        if self.sae is not None:
            if not torch.isfinite(self.sae.threshold) or self.sae.threshold < 0:
                raise ValueError("SAE requires a finite, learned inference threshold")
            if self.sae.activation_dim != encoder.visual_projection.out_features:
                raise ValueError("SAE and CLIP feature dimensions differ")

    def train(self, mode: bool = True) -> FrozenClipPatchBackbone:
        """Keep frozen modules in evaluation mode when the head is trained."""
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, inputs: Tensor) -> tuple[Tensor]:
        """Project patches, optionally reconstruct, and preserve their grid."""
        height, width = inputs.shape[-2:]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("Image dimensions must be divisible by the patch size")
        tokens = self.encoder.vision_model(
            pixel_values=inputs,
            interpolate_pos_encoding=True,
        ).last_hidden_state[:, 1:]
        features = self.encoder.visual_projection(
            self.encoder.vision_model.post_layernorm(tokens)
        )
        if self.sae is not None:
            flat = features.reshape(-1, features.shape[-1])
            features = self.sae.decode(
                self.sae.encode(flat, use_threshold=True)
            ).reshape_as(features)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite patch features")
        grid = features.reshape(
            inputs.shape[0],
            height // self.patch_size,
            width // self.patch_size,
            features.shape[-1],
        )
        return (grid.permute(0, 3, 1, 2).contiguous(),)


def boundary_width(shape: tuple[int, int], ratio: float) -> int:
    """Return the official Boundary IoU band width in pixels."""
    return max(1, int(round(ratio * np.hypot(*shape))))


def mask_boundary(mask: np.ndarray, width: int) -> np.ndarray:
    """Return the interior boundary band of a binary [H,W] mask.

    Matches the zero-padding and 3x3 erosion in the authors' implementation:
    github.com/bowenc0221/boundary-iou-api, utils/boundary_utils.py.
    """
    padded = np.pad(mask.astype(np.uint8), 1)
    eroded = cv2.erode(padded, np.ones((3, 3), np.uint8), iterations=width)
    return mask.astype(bool) & ~eroded[1:-1, 1:-1].astype(bool)


class SemanticProbeMetric(BaseMetric):
    """Accumulate dataset-level mask and boundary IoUs, including absent classes.

    MMSeg samples contain integer ``pred_sem_seg`` and ``gt_sem_seg`` maps.
    Ignore label 255 is excluded. Boundary scoring also excludes the band
    around ignored pixels, so annotation holes do not create scored edges.
    ``report`` holds native-scale aggregate and per-class results after
    evaluation. Logged mIoU and mBoundaryIoU are percentages.
    """

    def __init__(
        self, class_count: int, boundary_ratio: float = BOUNDARY_RATIO
    ) -> None:
        super().__init__(collect_device="cpu")
        if class_count < 1 or not 0 < boundary_ratio < 1:
            raise ValueError(
                "Positive class count and boundary ratio in (0,1) required"
            )
        self.class_count = class_count
        self.boundary_ratio = boundary_ratio
        self.report: dict = {}

    def image_counts(self, prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Return [4,C] mask intersection/union and boundary intersection/union."""
        if prediction.shape != target.shape or target.ndim != 2:
            raise ValueError("Prediction and target must be matching 2D maps")
        valid = target != IGNORE_LABEL
        if ((target[valid] < 0) | (target[valid] >= self.class_count)).any():
            raise ValueError("Target contains invalid class IDs")
        if ((prediction < 0) | (prediction >= self.class_count)).any():
            raise ValueError("Prediction contains invalid class IDs")
        counts = np.zeros((4, self.class_count), dtype=np.int64)
        width = boundary_width(target.shape, self.boundary_ratio)
        boundary_valid = cv2.erode(
            valid.astype(np.uint8),
            np.ones((3, 3), np.uint8),
            iterations=width,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=1,
        ).astype(bool)
        classes = np.union1d(target[valid], prediction[valid])
        for class_id in classes:
            actual = (target == class_id) & valid
            predicted = (prediction == class_id) & valid
            actual_boundary = mask_boundary(actual, width) & boundary_valid
            predicted_boundary = mask_boundary(predicted, width) & boundary_valid
            counts[:, class_id] = (
                np.count_nonzero(actual & predicted),
                np.count_nonzero(actual | predicted),
                np.count_nonzero(actual_boundary & predicted_boundary),
                np.count_nonzero(actual_boundary | predicted_boundary),
            )
        return counts

    def process(self, data_batch: dict, data_samples: list[dict]) -> None:
        """Collect image counts from MMSeg's original-resolution predictions."""
        for sample in data_samples:
            prediction = sample["pred_sem_seg"]["data"].squeeze(0).cpu().numpy()
            target = sample["gt_sem_seg"]["data"].squeeze(0).cpu().numpy()
            self.results.append(self.image_counts(prediction, target))

    def compute_metrics(self, results: list[np.ndarray]) -> dict[str, float]:
        """Sum counts before class averaging, never average per-image IoUs."""
        if not results:
            raise ValueError("No segmentation predictions to evaluate")
        totals = np.sum(results, axis=0)
        report = {"num_images": len(results), "boundary_ratio": self.boundary_ratio}
        for name, offset in (("iou", 0), ("boundary_iou", 2)):
            intersections, unions = totals[offset : offset + 2]
            supported = unions > 0
            if not supported.any():
                raise ValueError(f"No evaluable pixels for {name}")
            scores = np.divide(
                intersections,
                unions,
                out=np.zeros(self.class_count, dtype=float),
                where=supported,
            )
            report[f"mean_{name}"] = float(scores[supported].mean())
            report[f"per_class_{name}"] = [
                float(value) if present else None
                for value, present in zip(scores, supported)
            ]
            report[f"{name}_intersection"] = intersections.tolist()
            report[f"{name}_union"] = unions.tolist()
        self.report = report
        return {
            "mIoU": 100 * report["mean_iou"],
            "mBoundaryIoU": 100 * report["mean_boundary_iou"],
        }
