"""Matryoshka BatchTopK trainer with the isolated Patch-MonoLoss objective."""

from __future__ import annotations

import torch
from torch import Tensor

from spatial_sae.models import SpatialMatryoshkaBatchTopKTrainer

from .loss import cross_image_patch_monoscores


class PatchMonoLossTrainer(SpatialMatryoshkaBatchTopKTrainer):
    """Train a plain MSAE with cross-image Patch-MonoLoss.

    The base MSAE reconstruction and auxiliary losses are unchanged. This
    trainer adds MonoLoss to one cumulative prefix (``idx0`` or ``idx1``),
    to all cumulative prefixes except the full dictionary (``wprefix``), or
    to every disjoint group except the final reconstruction group (``wgroup``).

    Args:
        lambda_mono: Weight multiplying the hierarchy-aggregated MonoLoss.
        mono_mode: One of ``"idx0"``, ``"idx1"``, ``"wprefix"``, or
            ``"wgroup"``.
        mono_weight_decay: Geometric target weighting for ``"wprefix"`` and
            ``"wgroup"``.
        **kwargs: Standard ``SpatialMatryoshkaBatchTopKTrainer`` arguments.
            ``use_spatial_loss`` must be false; Patch-MonoLoss is a separate
            baseline and does not use the existing spatial objective.
    """

    def __init__(
        self,
        *args,
        lambda_mono: float,
        mono_mode: str,
        mono_weight_decay: float = 0.5,
        **kwargs,
    ) -> None:
        use_spatial_loss = kwargs.pop("use_spatial_loss", False)
        if use_spatial_loss:
            raise ValueError("Patch-MonoLoss cannot be combined with spatial loss")
        if lambda_mono <= 0:
            raise ValueError("lambda_mono must be positive")
        if mono_mode not in ("idx0", "idx1", "wprefix", "wgroup"):
            raise ValueError("mono_mode must be 'idx0', 'idx1', 'wprefix', or 'wgroup'")
        if not 0.0 < mono_weight_decay <= 1.0:
            raise ValueError("mono_weight_decay must be in (0, 1]")

        super().__init__(*args, use_spatial_loss=False, **kwargs)
        self.lambda_mono = lambda_mono
        self.mono_mode = mono_mode
        self.mono_weight_decay = mono_weight_decay
        self._configure_mono_targets()

    def _configure_mono_targets(self) -> None:
        """Derive dictionary targets and their normalized weights."""
        boundaries = [int(index) for index in self.ae.group_indices]
        if self.mono_mode == "idx0":
            targets = [(0, boundaries[1])]
        elif self.mono_mode == "idx1":
            if self.ae.active_groups < 2:
                raise ValueError("idx1 requires at least two active groups")
            targets = [(0, boundaries[2])]
        elif self.mono_mode == "wprefix":
            if self.ae.active_groups < 2:
                raise ValueError("wprefix requires at least two active groups")
            targets = [
                (0, boundaries[group + 1]) for group in range(self.ae.active_groups - 1)
            ]
        else:
            if self.ae.active_groups < 2:
                raise ValueError("wgroup requires at least two active groups")
            targets = [
                (boundaries[group], boundaries[group + 1])
                for group in range(self.ae.active_groups - 1)
            ]

        raw_weights = [self.mono_weight_decay**index for index in range(len(targets))]
        weight_sum = sum(raw_weights)
        self._mono_targets = targets
        self._mono_weights = [weight / weight_sum for weight in raw_weights]
        self._mono_end = targets[-1][1]

    def compute_additional_loss(
        self,
        batch: dict,
        f: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute weighted Patch-MonoLoss from aligned DINO patch vectors."""
        if "dino_patch_embedding" not in batch:
            raise ValueError("Patch-MonoLoss requires dino_patch_embedding")

        embeddings = batch["dino_patch_embedding"].to(
            device=f.device,
            dtype=torch.float32,
            non_blocking=True,
        )
        result = cross_image_patch_monoscores(
            f[:, :, : self._mono_end],
            embeddings,
        )

        target_losses = []
        target_scores = []
        target_active_counts = []
        target_pair_weights = []
        for start, end in self._mono_targets:
            valid = result.valid[start:end]
            active_count = valid.sum()
            score_sum = torch.nan_to_num(
                result.scores[start:end],
                nan=0.0,
            ).sum()
            score = score_sum / active_count.clamp_min(1)
            score = torch.where(
                active_count > 0,
                score,
                score * 0.0,
            )
            target_scores.append(score)
            target_losses.append(1.0 - score)
            target_active_counts.append(active_count)
            target_pair_weights.append(
                result.pair_weights[start:end].sum() / active_count.clamp_min(1)
            )

        mono_loss = sum(
            weight * target_loss
            for weight, target_loss in zip(self._mono_weights, target_losses)
        )
        mono_score = sum(
            weight * target_score
            for weight, target_score in zip(self._mono_weights, target_scores)
        )
        metrics = {
            "patch_monoloss": mono_loss.detach(),
            "patch_monoscore": mono_score.detach(),
            "lambda_mono": torch.as_tensor(
                self.lambda_mono,
                device=f.device,
            ),
        }
        for index, ((start, end), target_loss, target_score) in enumerate(
            zip(self._mono_targets, target_losses, target_scores)
        ):
            metrics[f"patch_monoloss_target_{index}"] = target_loss.detach()
            metrics[f"patch_monoscore_target_{index}"] = target_score.detach()
            metrics[f"patch_mono_active_concepts_target_{index}"] = (
                target_active_counts[index].detach()
            )
            metrics[f"patch_mono_active_fraction_target_{index}"] = (
                target_active_counts[index].float() / (end - start)
            ).detach()
            metrics[f"patch_mono_mean_pair_weight_target_{index}"] = (
                target_pair_weights[index].detach()
            )

        return self.lambda_mono * mono_loss, metrics

    @property
    def config(self) -> dict:
        """Return the saved trainer configuration including MonoLoss fields."""
        config = super().config
        config.update(
            {
                "trainer_class": "PatchMonoLossTrainer",
                "lambda_mono": self.lambda_mono,
                "mono_mode": self.mono_mode,
                "mono_weight_decay": self.mono_weight_decay,
                "mono_targets": self._mono_targets,
                "mono_weights": self._mono_weights,
                "mono_pair_scope": "cross_image_all_patch_pairs",
                "mono_activation_normalization": "batch_min_max_per_concept",
                "mono_reference_normalization": "l2_per_patch",
            }
        )
        return config
