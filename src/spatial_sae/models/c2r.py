"""Ordinary C2R and the teacher-neighborhood variant for sparse patch codes.

Decoder directions are rows, matching MatryoshkaBatchTopKSAE.W_dec. Both
losses act once on the full dictionary. See DEVELOPMENT.md for commands.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from spatial_sae.models.matryoshka_batch_top_k import SpatialMatryoshkaBatchTopKTrainer

NEIGHBOR_SCAN_WIDTH = 64


def decoder_cosines(decoder: Tensor) -> Tensor:
    """Return [concepts, concepts] cosine similarity, excluding self matches."""
    directions = F.normalize(decoder, dim=1)
    similarities = directions @ directions.T
    diagonal = torch.eye(len(decoder), device=decoder.device, dtype=torch.bool)
    return similarities.masked_fill(diagonal, -2.0)


def ordinary_c2r(codes: Tensor, decoder: Tensor) -> Tensor:
    """Original full-dictionary C2R on codes [images, patches, concepts].

    Each concept's L2 norm spans all patches in the batch, without size
    normalization. Average the gated nearest-neighbor penalty over concepts.
    """
    similarities = decoder_cosines(decoder)
    nearest_cosines, neighbors = similarities.max(dim=1)
    norms = codes.flatten(0, 1).norm(p=2, dim=0)
    return (nearest_cosines.clamp_min(0).square() * (norms + norms[neighbors])).mean()


def teacher_neighborhoods(affinity: Tensor, threshold: float) -> Tensor:
    """Threshold each [image, anchor, patch] pair and include the anchor itself."""
    diagonal = torch.eye(affinity.shape[-1], dtype=torch.bool, device=affinity.device)
    return (affinity > threshold) | diagonal


def neighborhood_rms(codes: Tensor, neighborhoods: Tensor) -> Tensor:
    """Per-anchor RMS [patches, concepts], with an exact zero subgradient at zero."""
    weights = neighborhoods.to(codes.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True)
    mean_squares = weights @ codes.square()
    positive = mean_squares > 0
    # Evaluate sqrt only on positive values; no epsilon changes the objective.
    roots = torch.where(positive, mean_squares, torch.ones_like(mean_squares)).sqrt()
    return torch.where(positive, roots, torch.zeros_like(roots))


@torch.no_grad()
def nearest_active_pairs(
    active: Tensor, ranked_neighbors: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact nearest decoder neighbor inside each anchor's active-concept union.

    Scan sorted candidates in blocks, continuing until every eligible pair is
    resolved. This is not a top-N approximation. Empty/singleton unions return
    no pairs. Output tensors hold anchor, source-concept, and neighbor indices.
    """
    eligible = active & (active.sum(dim=1, keepdim=True) >= 2)
    anchors, concepts = eligible.nonzero(as_tuple=True)
    neighbors = torch.empty_like(concepts)
    unresolved = torch.arange(len(concepts), device=concepts.device)
    for start in range(0, ranked_neighbors.shape[1], NEIGHBOR_SCAN_WIDTH):
        if unresolved.numel() == 0:
            break
        candidates = ranked_neighbors[
            concepts[unresolved], start : start + NEIGHBOR_SCAN_WIDTH
        ]
        present = active[anchors[unresolved, None], candidates]
        found = present.any(dim=1)
        first = present.to(torch.int32).argmax(dim=1)
        neighbors[unresolved[found]] = candidates[found, first[found]]
        unresolved = unresolved[~found]
    if unresolved.numel():
        raise RuntimeError("An eligible neighborhood has no non-self neighbor")
    return anchors, concepts, neighbors


@dataclass(frozen=True)
class DecoderNeighbors:
    """Live cosine graph and detached exact neighbor ordering for one update."""

    similarities: Tensor
    ranking: Tensor

    def image_loss(self, codes: Tensor, neighborhoods: Tensor) -> Tensor:
        """Average over active concepts per anchor, then all anchors of one image."""
        norms = neighborhood_rms(codes, neighborhoods)
        active = norms.detach() > 0
        anchors, concepts, neighbors = nearest_active_pairs(active, self.ranking)
        gates = self.similarities[concepts, neighbors].clamp_min(0).square()
        penalties = gates * (norms[anchors, concepts] + norms[anchors, neighbors])
        sums = norms.new_zeros(len(codes)).scatter_add(0, anchors, penalties)
        counts = torch.bincount(anchors, minlength=len(codes)).clamp_min(1)
        return (sums / counts).mean()


def local_c2r(codes: Tensor, decoder: Tensor, neighborhoods: Tensor) -> Tensor:
    """Teacher-local C2R with RMS norms and neighborhood-active neighbor search.

    Inputs: codes [B,P,D], decoder [D,C], boolean neighborhoods [B,P,P], including
    self. All concepts active anywhere in each neighborhood are candidates.
    Empty/singleton unions contribute zero. Images receive equal weight.
    Checkpointing recomputes each image's intermediates in backward to bound
    memory without changing the loss or sampling anchors/concepts.
    """
    similarities = decoder_cosines(decoder)
    ranking = similarities.detach().argsort(dim=1, descending=True, stable=True)[:, :-1]
    geometry = DecoderNeighbors(similarities, ranking)
    image_losses = [
        checkpoint(geometry.image_loss, image_codes, related, use_reentrant=False)
        for image_codes, related in zip(codes, neighborhoods, strict=True)
    ]
    return torch.stack(image_losses).mean()


@dataclass(frozen=True)
class C2RSettings:
    """Loss variant, coefficient, and update cadence; zero weight disables C2R."""

    variant: Literal["ordinary", "local"]
    weight: float
    every_steps: int = 5

    def __post_init__(self) -> None:
        if self.variant not in ("ordinary", "local"):
            raise ValueError(f"Unknown C2R variant: {self.variant}")
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("C2R weight must be finite and nonnegative")
        if not isinstance(self.every_steps, int) or self.every_steps < 1:
            raise ValueError("C2R cadence must be a positive integer")


class C2RMatryoshkaTrainer(SpatialMatryoshkaBatchTopKTrainer):
    """Add C2R through the existing hook, preserving reconstruction and CoSAE.

    Pass c2r=C2RSettings(...) alongside the existing trainer keyword arguments.
    At steps divisible by every_steps, multiply the coefficient by every_steps.
    The added loss always uses actual sparse post-BatchTopK codes, without STE.
    """

    def __init__(self, *, c2r: C2RSettings, **kwargs):
        super().__init__(**kwargs)
        if c2r.variant == "local" and (
            self.spatial_supervision_source != "dino_affinity"
            or self.affinity_masking_method != "global"
        ):
            raise ValueError(
                "Local C2R requires globally thresholded teacher affinities"
            )
        self.c2r = c2r
        self._c2r_step = 0
        self.last_c2r_metrics: dict[str, float] = {}

    def loss(self, batch, step=None, logging=False):
        """Keep the parent's loss API; its hook sees the current update index."""
        if step is None:
            raise ValueError("C2R requires an explicit training step")
        self._c2r_step = step
        return super().loss(batch, step=step, logging=logging)

    def compute_additional_loss(self, batch: dict, f: Tensor) -> tuple[Tensor, dict]:
        """Return weighted C2R plus detached logging values, or zero when skipped."""
        applied = self.c2r.weight > 0 and self._c2r_step % self.c2r.every_steps == 0
        raw = f.new_zeros(())
        if applied:
            if self.c2r.variant == "ordinary":
                raw = ordinary_c2r(f, self.ae.W_dec)
            else:
                if not batch["spatial_supervised"].all():
                    raise ValueError(
                        "Local C2R requires teacher affinities for every image"
                    )
                neighborhoods = teacher_neighborhoods(
                    batch["affinity"].to(f.device), self.affinity_gamma
                )
                raw = local_c2r(f, self.ae.W_dec, neighborhoods)
        weighted = self.c2r.weight * self.c2r.every_steps * raw
        self.last_c2r_metrics = {
            "c2r_raw": raw.detach().item(),
            "c2r_weighted": weighted.detach().item(),
            "c2r_applied": int(applied),
        }
        return weighted, self.last_c2r_metrics

    @property
    def config(self) -> dict:
        """Record the added loss without changing the SAE checkpoint format."""
        return {
            **super().config,
            "trainer_class": type(self).__name__,
            "c2r": asdict(self.c2r),
        }
