"""Matryoshka BatchTopK training with optional patch-level spatial losses."""

from collections import namedtuple
from pathlib import Path

import torch as t
import torch.nn.functional as F
from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKTrainer,
)
from dictionary_learning.trainers.trainer import (
    remove_gradient_parallel_to_decoder_directions,
    set_decoder_norm_to_unit_norm,
)

from spatial_sae.training.pair_targets import PairMasks, semantic_pair_masks
from spatial_sae.training.spatial_weight_schedule import SpatialWeightSchedule


class SpatialMatryoshkaBatchTopKTrainer(MatryoshkaBatchTopKTrainer):
    """Train an MSAE with optional patch-relation supervision."""

    def __init__(
        self,
        *args,
        initial_checkpoint: str | None = None,
        use_spatial_loss: bool = True,
        lambda_spatial: float = 0.5,
        spatial_weight_schedule: dict[str, object] | None = None,
        spatial_tau: float = 0.1,
        spatial_supervision_source: str = "dino_affinity",
        spatial_representation: str = "post_topk",
        spatial_similarity: str = "cosine",
        spatial_jaccard_tau: float = 0.1,
        affinity_tau: float = 0.1,
        affinity_gamma: float = 0.2,
        affinity_masking_method: str = "global",
        energy_fraction: float | None = None,
        bce_margin: float | None = None,
        bce_negative_margin: float | None = None,
        circle_margin: float | None = None,
        circle_gamma: float | None = None,
        spatial_last_group_idx: int = 0,
        spatial_target: str = "hard",
        spatial_weighting: str = "last_group_idx",
        spatial_include_last_group: bool = False,
        spatial_weight_decay: float = 0.5,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.initial_checkpoint = initial_checkpoint
        self._initialize_decoder_bias = initial_checkpoint is None
        if initial_checkpoint is not None:
            self._load_initial_checkpoint(Path(initial_checkpoint))

        self.use_spatial_loss = use_spatial_loss
        self.lambda_spatial = lambda_spatial
        self.spatial_weight_schedule = SpatialWeightSchedule.from_config(
            spatial_weight_schedule
        )
        self.spatial_weight_schedule.validate_final_weight(self.lambda_spatial)
        self.spatial_tau = spatial_tau
        self.spatial_supervision_source = spatial_supervision_source
        self.spatial_representation = spatial_representation
        self.spatial_similarity = spatial_similarity
        self.spatial_jaccard_tau = spatial_jaccard_tau
        self.affinity_tau = affinity_tau
        self.affinity_gamma = affinity_gamma
        self.affinity_masking_method = affinity_masking_method
        self.energy_fraction = energy_fraction
        self.bce_margin = bce_margin
        self.bce_negative_margin = bce_negative_margin
        self.circle_margin = circle_margin
        self.circle_gamma = circle_gamma
        self.spatial_last_group_idx = spatial_last_group_idx
        self.spatial_target = spatial_target
        self.spatial_weighting = spatial_weighting
        self.spatial_include_last_group = spatial_include_last_group
        self.spatial_weight_decay = spatial_weight_decay

        self._validate_spatial_supervision()
        self._validate_spatial_similarity()
        if self.spatial_supervision_source in ("dino_affinity", "joint"):
            self._validate_affinity_masking()

        if self.spatial_weighting not in (
            "last_group_idx",
            "weighted_prefixes",
            "weighted_groups",
        ):
            raise ValueError(
                "spatial_weighting must be 'last_group_idx', "
                "'weighted_prefixes', or 'weighted_groups'"
            )
        if not 0.0 < self.spatial_weight_decay <= 1.0:
            raise ValueError(
                "spatial_weight_decay must be in (0, 1]; larger values would "
                "invert the documented descending weighting"
            )

        if self.spatial_target == "bce":
            if self.bce_margin is None:
                raise ValueError("spatial_target='bce' requires an explicit bce_margin")
            if not 0.0 <= self.bce_margin <= 1.0:
                raise ValueError("bce_margin must be between 0 and 1")
            if self.bce_negative_margin is not None:
                if not 0.0 <= self.bce_negative_margin <= 1.0:
                    raise ValueError("bce_negative_margin must be between 0 and 1")
                if self.bce_negative_margin > self.bce_margin:
                    raise ValueError("bce_negative_margin must not exceed bce_margin")

        if self.spatial_target == "circle_loss":
            if self.circle_margin is None or self.circle_gamma is None:
                raise ValueError(
                    "spatial_target='circle_loss' requires circle_margin "
                    "and circle_gamma"
                )
            if not 0.0 <= self.circle_margin <= 1.0:
                raise ValueError("circle_margin must be between 0 and 1")
            if self.circle_gamma <= 0.0:
                raise ValueError("circle_gamma must be positive")

        if not 0 <= self.spatial_last_group_idx < self.ae.active_groups:
            raise ValueError("spatial_last_group_idx must identify an active SAE group")

        if (
            self.spatial_weighting == "last_group_idx"
            and self.spatial_include_last_group
        ):
            raise ValueError(
                "spatial_include_last_group requires weighted_prefixes or "
                "weighted_groups; use spatial_last_group_idx for a single prefix"
            )
        if self.spatial_weighting != "last_group_idx":
            if self.ae.active_groups < 2:
                raise ValueError(
                    "the weighted spatial_weighting modes need at least two groups"
                )
            if self.spatial_last_group_idx != 0:
                raise ValueError(
                    "spatial_last_group_idx has no effect in the weighted "
                    "spatial_weighting modes; set it to 0"
                )

        self._configure_spatial_targets()

    def _load_initial_checkpoint(self, checkpoint_path: Path) -> None:
        """Load a compatible MSAE state without restoring optimizer state.

        Args:
            checkpoint_path: ``ae.pt`` containing a complete
                ``MatryoshkaBatchTopKSAE`` state dictionary.

        Raises:
            ValueError: If ``k`` or the exact Matryoshka group layout differs
                from the configured model.
            RuntimeError: If parameter names or tensor shapes are incompatible.
        """
        state = t.load(checkpoint_path, map_location="cpu", weights_only=True)

        checkpoint_k = int(state["k"].item())
        if checkpoint_k != self.k:
            raise ValueError(
                f"Checkpoint k={checkpoint_k} does not match configured k={self.k}"
            )

        checkpoint_group_sizes = [int(size) for size in state["group_sizes"]]
        if checkpoint_group_sizes != self.group_sizes:
            raise ValueError(
                "Checkpoint group sizes do not match the configured MSAE: "
                f"{checkpoint_group_sizes} != {self.group_sizes}"
            )

        self.ae.load_state_dict(state, strict=True)

    def _validate_spatial_supervision(self) -> None:
        """Validate the selected target source and supported objective."""
        valid_sources = ("dino_affinity", "semantic_labels", "joint")
        if self.spatial_supervision_source not in valid_sources:
            raise ValueError(
                "spatial_supervision_source must be 'dino_affinity' or "
                "'semantic_labels', or 'joint'"
            )
        if (
            self.spatial_supervision_source in ("semantic_labels", "joint")
            and self.spatial_target != "bce"
        ):
            raise ValueError(
                "semantic-label supervision currently requires spatial_target='bce'"
            )

    def _validate_spatial_similarity(self) -> None:
        """Validate the student-similarity and gradient-path combination."""
        valid_representations = ("post_topk", "post_topk_ste", "pre_topk")
        if self.spatial_representation not in valid_representations:
            raise ValueError(
                "spatial_representation must be 'post_topk', "
                "'post_topk_ste', or 'pre_topk'"
            )
        if self.spatial_similarity not in ("cosine", "jaccard"):
            raise ValueError("spatial_similarity must be 'cosine' or 'jaccard'")
        if (
            self.spatial_similarity == "jaccard"
            and self.spatial_representation != "post_topk_ste"
        ):
            raise ValueError(
                "spatial_similarity='jaccard' requires "
                "spatial_representation='post_topk_ste'"
            )
        if self.spatial_jaccard_tau <= 0.0:
            raise ValueError("spatial_jaccard_tau must be positive")
        if (
            self.spatial_target == "weighted_cosine"
            and self.spatial_similarity != "cosine"
        ):
            raise ValueError(
                "spatial_target='weighted_cosine' only supports "
                "spatial_similarity='cosine'"
            )

    def _validate_affinity_masking(self) -> None:
        """Validate how teacher affinities become pair labels."""
        if self.affinity_masking_method not in ("global", "energy", "otsu"):
            raise ValueError(
                "affinity_masking_method must be 'global', 'energy', or 'otsu'"
            )
        if self.affinity_masking_method == "energy" and (
            self.energy_fraction is None or not 0.0 < self.energy_fraction < 1.0
        ):
            raise ValueError(
                "affinity_masking_method='energy' requires an energy_fraction in (0, 1)"
            )
        if (
            self.use_spatial_loss
            and self.affinity_masking_method == "otsu"
            and self.spatial_target != "bce"
        ):
            raise ValueError(
                "affinity_masking_method='otsu' currently supports only "
                "spatial_target='bce'"
            )

    def unpack_batch(
        self,
        batch: dict,
    ) -> tuple[t.Tensor, t.Tensor | None, t.Tensor]:
        """Extract activations, selected supervision, and supervision flags."""
        x = batch["activation"]
        spatial_supervised = batch["spatial_supervised"]

        if self.use_spatial_loss:
            supervision_keys = {
                "dino_affinity": "affinity",
                "semantic_labels": "patch_labels",
            }
            present_sources = [
                source for source, key in supervision_keys.items() if key in batch
            ]
            if len(present_sources) != 1:
                raise ValueError(
                    "A spatial training batch must contain exactly one of "
                    "'affinity' or 'patch_labels'"
                )

            batch_source = present_sources[0]
            if self.spatial_supervision_source not in ("joint", batch_source):
                expected_key = supervision_keys[self.spatial_supervision_source]
                raise ValueError(
                    "use_spatial_loss=True with "
                    f"spatial_supervision_source='{self.spatial_supervision_source}' "
                    f"requires batch['{expected_key}']"
                )
            return x, batch[supervision_keys[batch_source]], spatial_supervised

        return x, None, spatial_supervised

    def _configure_spatial_targets(self) -> None:
        """Derive the spatial-loss targets and their normalized weights.

        Targets are ``(start, end)`` column ranges over the SAE dictionary,
        fixed by the configuration: the single cumulative prefix through
        ``spatial_last_group_idx`` in the default mode, every nested prefix
        in ``weighted_prefixes``, or disjoint groups in ``weighted_groups``.
        Weighted modes exclude the final group unless the boolean
        ``spatial_include_last_group`` is true (default: false). Target ``g``
        gets weight ``spatial_weight_decay ** g``, normalized to sum to 1.
        """
        boundaries = [int(index) for index in self.ae.group_indices]
        num_targets = self.ae.active_groups
        if not self.spatial_include_last_group:
            num_targets -= 1
        if self.spatial_weighting == "last_group_idx":
            self._spatial_targets = [(0, boundaries[self.spatial_last_group_idx + 1])]
        elif self.spatial_weighting == "weighted_prefixes":
            self._spatial_targets = [(0, boundaries[g + 1]) for g in range(num_targets)]
        else:  # weighted_groups
            self._spatial_targets = [
                (boundaries[g], boundaries[g + 1]) for g in range(num_targets)
            ]
        raw_weights = [
            self.spatial_weight_decay**g for g in range(len(self._spatial_targets))
        ]
        self._spatial_weights = [weight / sum(raw_weights) for weight in raw_weights]
        self._spatial_end = max(end for _, end in self._spatial_targets)

    def compute_otsu_thresholds(
        self,
        affinity: t.Tensor,
        eye: t.Tensor,
    ) -> t.Tensor:
        """Compute one exact Otsu threshold per image and anchor patch.

        Args:
            affinity: Detached teacher affinities shaped ``[B, N, N]``.
            eye: Boolean self-pair mask shaped ``[1, N, N]``.

        Returns:
            Thresholds shaped ``[B, N, 1]``. Constant rows use their common
            off-diagonal value, yielding no positives under a strict ``>``.
        """
        batch_size, num_patches, _ = affinity.shape
        if num_patches < 3:
            raise ValueError("Otsu masking requires at least three patches")

        values = affinity.masked_select((~eye).expand_as(affinity)).reshape(
            batch_size, num_patches, num_patches - 1
        )
        sorted_values = t.sort(values, dim=-1).values
        cumulative_sum = t.cumsum(sorted_values, dim=-1)

        left_count = t.arange(
            1,
            num_patches - 1,
            device=affinity.device,
            dtype=affinity.dtype,
        )
        right_count = (num_patches - 1) - left_count
        left_mean = cumulative_sum[..., :-1] / left_count
        right_mean = (cumulative_sum[..., -1:] - cumulative_sum[..., :-1]) / right_count
        between_class_variance = (
            left_count * right_count * (left_mean - right_mean).square()
        )

        valid_split = sorted_values[..., 1:] > sorted_values[..., :-1]
        split_index = between_class_variance.masked_fill(
            ~valid_split,
            -t.inf,
        ).argmax(dim=-1, keepdim=True)
        lower = sorted_values.gather(-1, split_index)
        upper = sorted_values.gather(-1, split_index + 1)
        thresholds = 0.5 * (lower + upper)
        return t.where(
            valid_split.any(dim=-1, keepdim=True),
            thresholds,
            sorted_values[..., :1],
        )

    def compute_positive_negative(self, affinity, eye):
        """Split every anchor's patches into positives and negatives.

        The method is selected by ``self.affinity_masking_method``:

        - ``"global"``: positives are patches whose teacher affinity exceeds
          ``self.affinity_gamma``; everything else off-diagonal is negative.
        - ``"energy"``: per anchor, positives are the smallest set of patches
          holding ``self.energy_fraction`` of the anchor's positive affinity
          mass (the patch crossing the threshold is kept); everything else
          off-diagonal is negative.
          TODO: negatives are currently the plain complement, so patches just
          below the energy prefix become hard negatives; consider a neutral
          band between positives and negatives.
        - ``"otsu"``: each anchor row receives an independent Otsu threshold.
          A pair is positive or negative only when both directions agree;
          directional disagreements are excluded from both masks.

        Self-pairs are excluded from both masks.

        Args:
            affinity: Teacher affinities shaped ``[B, N, N]``.
            eye: Boolean self-pair mask shaped ``[1, N, N]``.

        Returns:
            ``(positive, negative)`` boolean masks shaped ``[B, N, N]``.
        """
        affinity = affinity.detach().float()

        if self.affinity_masking_method == "global":
            positive_patches = (affinity > self.affinity_gamma) & (~eye)
            negative_patches = ~positive_patches & ~eye
        elif self.affinity_masking_method == "energy":
            # Positive cosine-similarity mass, excluding self-pairs.
            energy = affinity.clamp(min=0).masked_fill(eye, 0.0)

            # Sort each row from largest energy to smallest.
            sorted_energy, indices = t.sort(energy, dim=-1, descending=True)

            # Cumulative fraction of row energy.
            total = sorted_energy.sum(dim=-1, keepdim=True)
            normalized = t.where(
                total > 0,
                sorted_energy / total,
                t.zeros_like(sorted_energy),
            )
            cumsum = t.cumsum(normalized, dim=-1)

            # Smallest prefix that reaches/exceeds the energy fraction.
            sorted_mask = (cumsum - normalized < self.energy_fraction) & (
                sorted_energy > 0
            )

            # Restore the mask to original column positions.
            positive_patches = t.zeros_like(sorted_mask)
            positive_patches.scatter_(dim=-1, index=indices, src=sorted_mask)
            negative_patches = ~positive_patches & ~eye
        else:  # "otsu" (validated in __init__)
            thresholds = self.compute_otsu_thresholds(affinity, eye)
            directed_positive = (affinity > thresholds) & (~eye)
            reverse_positive = directed_positive.transpose(-1, -2)
            positive_patches = directed_positive & reverse_positive
            negative_patches = ~directed_positive & ~reverse_positive & ~eye

        return PairMasks(positive_patches, negative_patches)

    def compute_pair_masks(
        self,
        supervision: t.Tensor,
        eye: t.Tensor,
    ) -> PairMasks:
        """Convert one affinity matrix or semantic-label tensor into pair masks.

        Args:
            supervision: DINO affinities ``[B, N, N]`` or semantic labels
                ``[B, N]``.
            eye: Boolean self-pair mask shaped ``[1, N, N]``.

        Returns:
            Positive and negative ordered patch-pair masks.
        """
        if supervision.ndim == 2:
            if self.spatial_supervision_source == "dino_affinity":
                raise ValueError("DINO supervision requires affinity matrices")
            return semantic_pair_masks(supervision)
        if supervision.ndim == 3:
            if self.spatial_supervision_source == "semantic_labels":
                raise ValueError("Semantic supervision requires patch labels")
            return self.compute_positive_negative(supervision, eye)
        raise ValueError("Spatial supervision must have shape [B, N] or [B, N, N]")

    def compute_spatial_similarity(
        self,
        post_topk: t.Tensor,
        pre_topk: t.Tensor | None = None,
        topk_threshold: t.Tensor | None = None,
    ) -> t.Tensor:
        """Compute patch similarity using the configured student representation.

        ``post_topk`` uses continuous sparse BatchTopK codes. ``post_topk_ste``
        preserves those forward values while routing gradients through the
        post-ReLU, pre-BatchTopK activations. ``pre_topk`` uses those dense
        activations in both passes. Empty sparse pairs are detached only for
        the STE path to avoid the singular cosine gradient at zero.

        Jaccard uses binary post-TopK support in the forward pass. Its backward
        pass uses soft support around the detached BatchTopK threshold, which
        keeps gradients bounded even when a patch has empty hard support.

        Args:
            post_topk: Sparse SAE codes shaped ``[B, N, D]``.
            pre_topk: Continuous post-ReLU activations with the same shape.
                Required for ``post_topk_ste`` and ``pre_topk``.
            topk_threshold: Detached scalar cutoff used by BatchTopK. Required
                for Jaccard to construct its soft-support backward surrogate.

        Returns:
            Pairwise patch similarities shaped ``[B, N, N]``.
        """
        post_topk = post_topk.float()
        uses_pre_topk = self.spatial_representation != "post_topk"
        if uses_pre_topk:
            if pre_topk is None:
                raise ValueError(
                    f"spatial_representation='{self.spatial_representation}' "
                    "requires pre-TopK activations"
                )
            if pre_topk.shape != post_topk.shape:
                raise ValueError(
                    "pre- and post-TopK spatial activations must have the same shape"
                )
            pre_topk = pre_topk.float()

        if self.spatial_similarity == "cosine":
            representation = post_topk
            if self.spatial_representation == "post_topk_ste":
                representation = post_topk.detach() + (pre_topk - pre_topk.detach())
            elif self.spatial_representation == "pre_topk":
                representation = pre_topk
            normalized = F.normalize(representation, dim=-1)
            similarity = normalized @ normalized.transpose(-1, -2)
            if self.spatial_representation == "post_topk_ste":
                nonempty = (post_topk != 0).any(dim=-1)
                valid_pairs = nonempty.unsqueeze(-1) & nonempty.unsqueeze(-2)
                similarity = t.where(
                    valid_pairs,
                    similarity,
                    similarity.detach(),
                )
            return similarity

        if topk_threshold is None:
            raise ValueError("Jaccard similarity requires the BatchTopK threshold")

        hard_support = (post_topk > 0).float()
        hard_intersection = hard_support @ hard_support.transpose(-1, -2)
        hard_size = hard_support.sum(dim=-1)
        hard_union = (
            hard_size.unsqueeze(-1) + hard_size.unsqueeze(-2) - hard_intersection
        )
        hard_similarity = hard_intersection / hard_union.clamp_min(1.0)

        soft_support = t.sigmoid((pre_topk - topk_threshold) / self.spatial_jaccard_tau)
        soft_intersection = soft_support @ soft_support.transpose(-1, -2)
        soft_size = soft_support.sum(dim=-1)
        soft_union = (
            soft_size.unsqueeze(-1) + soft_size.unsqueeze(-2) - soft_intersection
        )
        soft_similarity = soft_intersection / soft_union.clamp_min(1e-6)

        return hard_similarity.detach() + soft_similarity - soft_similarity.detach()

    def _spatial_zero_support_rates(self, f: t.Tensor) -> list[t.Tensor]:
        """Return the empty-patch fraction for each configured SAE target."""
        return [
            (~(f[:, :, start:end] != 0).any(dim=-1)).float().mean()
            for start, end in self._spatial_targets
        ]

    @t.no_grad()
    def update_threshold(self, f: t.Tensor) -> None:
        """Update the inference threshold, including an all-zero first batch."""
        if self.ae.threshold.item() < 0 and not (f > 0).any():
            self.ae.threshold.zero_()
            return
        super().update_threshold(f)

    def spatial_loss(
        self,
        f_spatial,
        supervision,
        pre_topk_spatial=None,
        topk_threshold=None,
        pair_masks=None,
    ):
        """Compute the configured spatial objective for one hierarchy target.

        Args:
            f_spatial: Post-BatchTopK codes shaped ``[B, N, D_spatial]``.
            supervision: DINO affinities ``[B, N, N]`` or semantic patch
                labels ``[B, N]``.
            pre_topk_spatial: Matching post-ReLU, pre-BatchTopK activations.
                Required for ``post_topk_ste`` and ``pre_topk``.
            topk_threshold: Detached scalar BatchTopK cutoff. Required only
                for Jaccard similarity.
            pair_masks: Optional precomputed ``(positive, negative)`` masks.
                BCE weighted modes use this to share one Otsu computation
                across hierarchy targets.

        Returns:
            Scalar spatial loss.
        """
        num_patches = f_spatial.shape[1]

        supervision = supervision.to(f_spatial.device)

        eye = t.eye(
            num_patches,
            device=f_spatial.device,
            dtype=t.bool,
        )[None]

        similarity = self.compute_spatial_similarity(
            f_spatial,
            pre_topk_spatial,
            topk_threshold,
        )  # [B, N, N]
        # Scale student similarities to control confidence.
        logits = similarity / self.spatial_tau  # [B, N, N]
        logits = logits.masked_fill(eye, -1e9)  # [B, N, N]

        if self.spatial_target == "soft":
            # Use DINO affinity as soft teacher distribution.
            teacher_logits = (
                supervision.detach()
                .float()
                .masked_fill(
                    eye,
                    -1e9,
                )
            )
            target = F.softmax(teacher_logits / self.affinity_tau, dim=-1)

            log_probs = F.log_softmax(logits, dim=-1)  # [B, N, N]
            loss = -(target * log_probs).sum(dim=-1).mean()  # scalar
            return loss

        if self.spatial_target == "hard":
            # Binarize DINO affinity into positives / negatives.
            positive_patches, _ = self.compute_positive_negative(supervision, eye)
            target = positive_patches.float()  # [B, N, N]

            row_sum = target.sum(dim=-1, keepdim=True)  # [B, N, 1]
            valid = row_sum.squeeze(-1) > 0  # [B, N]

            if valid.sum() == 0:
                return f_spatial.sum() * 0.0

            # converting target into probabilities
            # Normalizing makes each anchor contribute roughly equally
            # although we can ommit this step
            target = target / row_sum.clamp_min(1.0)  # [B, N, N]

            log_probs = F.log_softmax(logits, dim=-1)  # [B, N, N]
            loss_per_patch = -(target * log_probs).sum(dim=-1)  # [B, N]

            return loss_per_patch[valid].mean()  # scalar

        if self.spatial_target == "bce":
            if pair_masks is None:
                pair_masks = self.compute_pair_masks(supervision, eye)
            positive_pairs, negative_pairs = pair_masks

            positive_count = positive_pairs.sum(dim=-1)  # [B, N]
            negative_count = negative_pairs.sum(dim=-1)  # [B, N]
            valid = (positive_count > 0) & (negative_count > 0)  # [B, N]

            if not valid.any():
                return f_spatial.sum() * 0.0

            negative_margin = (
                self.bce_margin
                if self.bce_negative_margin is None
                else self.bce_negative_margin
            )
            positive_pair_loss = F.softplus(
                (self.bce_margin - similarity) / self.spatial_tau
            )
            negative_pair_loss = F.softplus(
                (similarity - negative_margin) / self.spatial_tau
            )

            positive_loss = (positive_pair_loss * positive_pairs).sum(
                dim=-1
            ) / positive_count.clamp_min(1)
            negative_loss = (negative_pair_loss * negative_pairs).sum(
                dim=-1
            ) / negative_count.clamp_min(1)
            loss_per_patch = 0.5 * (positive_loss + negative_loss)

            return loss_per_patch[valid].mean()

        if self.spatial_target == "weighted_cosine":
            teacher_affinity = supervision.detach().float()
            off_diagonal = (~eye).expand_as(similarity)
            weighted_similarity = teacher_affinity * similarity

            return -weighted_similarity[off_diagonal].mean()

        if self.spatial_target == "circle_loss":
            positive_pairs, negative_pairs = self.compute_positive_negative(
                supervision, eye
            )

            # Circle loss (Sun et al., 2020), applied per anchor patch: a
            # pair's weight grows with how far it violates its target
            # (delta_p for positives, delta_n for negatives).
            alpha_p = t.clamp(-similarity.detach() + 1 + self.circle_margin, min=0.0)
            alpha_n = t.clamp(similarity.detach() + self.circle_margin, min=0.0)
            delta_p = 1 - self.circle_margin
            delta_n = self.circle_margin

            positive_logits = (
                -alpha_p * (similarity - delta_p) * self.circle_gamma
            ).masked_fill(~positive_pairs, -1e9)  # [B, N, N]
            negative_logits = (
                alpha_n * (similarity - delta_n) * self.circle_gamma
            ).masked_fill(~negative_pairs, -1e9)  # [B, N, N]

            valid = positive_pairs.any(dim=-1) & negative_pairs.any(dim=-1)  # [B, N]
            if not valid.any():
                return f_spatial.sum() * 0.0

            loss_per_patch = F.softplus(
                t.logsumexp(negative_logits, dim=-1)
                + t.logsumexp(positive_logits, dim=-1)
            )  # [B, N]
            return loss_per_patch[valid].mean()

        raise ValueError(f"Unknown spatial_target: {self.spatial_target}")

    def weighted_spatial_loss(
        self,
        f,
        supervision,
        pre_topk=None,
        topk_threshold=None,
        pair_masks=None,
    ):
        """Apply the spatial loss across the hierarchy per ``spatial_weighting``.

        Weighted modes leave the final group free of direct spatial loss
        unless ``spatial_include_last_group`` is true. The default mode
        covers whichever prefix ``spatial_last_group_idx`` selects:

        - ``last_group_idx``: one target, the cumulative prefix through
          ``spatial_last_group_idx`` (the original behavior).
        - ``weighted_prefixes``: one target per nested cumulative prefix,
          optionally including the full dictionary.
        - ``weighted_groups``: one target per disjoint group slice,
          optionally including the last group.

        Weighted-mode targets get geometric weights
        ``spatial_weight_decay ** g`` (decay 1.0 = uniform), normalized to
        sum to 1 so ``lambda_spatial`` keeps its meaning. Targets and
        weights come precomputed from ``_configure_spatial_targets``.

        Args:
            f: Codes covering at least the widest target's columns,
                ``[B, N, >= _spatial_end]``.
            supervision: DINO affinities ``[B, N, N]`` or semantic patch
                labels ``[B, N]``.
            pre_topk: Continuous pre-BatchTopK activations matching ``f``.
                Required for ``post_topk_ste`` and ``pre_topk``.
            topk_threshold: Detached scalar BatchTopK cutoff. Required only
                for Jaccard similarity.
            pair_masks: Optional precomputed BCE positive and negative masks.

        Returns:
            Tuple of the weighted total (scalar) and the list of each
            target's raw spatial loss, in target order.
        """
        if pair_masks is None and self.spatial_target == "bce":
            num_patches = supervision.shape[1]
            eye = t.eye(
                num_patches,
                device=supervision.device,
                dtype=t.bool,
            )[None]
            pair_masks = self.compute_pair_masks(supervision, eye)

        per_target = [
            self.spatial_loss(
                f[:, :, start:end],
                supervision,
                None if pre_topk is None else pre_topk[:, :, start:end],
                topk_threshold,
                pair_masks,
            )
            for start, end in self._spatial_targets
        ]
        total = sum(
            weight * loss for weight, loss in zip(self._spatial_weights, per_target)
        )
        return total, per_target

    def compute_additional_loss(
        self,
        batch: dict,
        f: t.Tensor,
    ) -> tuple[t.Tensor, dict[str, t.Tensor]] | None:
        """Return an optional experiment-specific loss and logging values.

        Subclasses can override this hook without copying the MSAE
        reconstruction and BatchTopK training logic. The default is ``None``,
        so existing trainers and experiments are unchanged.

        Args:
            batch: Original training batch.
            f: Post-BatchTopK codes shaped ``[B, N, dictionary_size]``.

        Returns:
            ``(weighted_loss, metrics)`` for an added objective, or ``None``.
        """
        return None

    def loss(self, batch, step=None, logging=False):
        """Compute reconstruction, auxiliary, and configured spatial losses.

        Prefix reconstruction errors are multiplied by ``group_weights`` and
        summed, so normalized group weights produce a weighted average.
        Logging calls return detailed metrics without updating the inference
        threshold or dead-feature counters. Normal training calls update both
        pieces of state exactly once before computing the auxiliary loss.
        """
        x, supervision, spatial_supervised = self.unpack_batch(batch)
        updates_training_state = not logging

        batch_size, num_patches, _ = x.shape

        x_flat = x.reshape(-1, x.shape[-1]).to(self.device)
        f, active_indices, post_relu_activations = self.ae.encode(
            x_flat, return_active=True, use_threshold=False
        )

        if updates_training_state and step > self.threshold_start_step:
            self.update_threshold(f)

        x_reconstruct = t.zeros_like(x_flat) + self.ae.b_dec
        weighted_l2_losses = t.tensor([]).to(self.device)

        # Decode each nested group so every prefix contributes reconstruction loss.
        decoder_chunks = t.split(
            self.ae.W_dec,
            self.ae.group_sizes.tolist(),
            dim=0,
        )
        f_chunks = t.split(f, self.ae.group_sizes.tolist(), dim=1)

        for group_index in range(self.ae.active_groups):
            decoder_slice = decoder_chunks[group_index]
            acts_slice = f_chunks[group_index]
            x_reconstruct = x_reconstruct + acts_slice @ decoder_slice

            weighted_l2_loss = (x_flat - x_reconstruct).pow(2).sum(
                dim=-1
            ).mean() * self.group_weights[group_index]
            weighted_l2_losses = t.cat(
                [weighted_l2_losses, weighted_l2_loss.unsqueeze(0)]
            )

        reconstruction_loss = weighted_l2_losses.sum()

        self.effective_l0 = self.k

        if updates_training_state:
            num_tokens_in_step = x_flat.size(0)
            did_fire = t.zeros_like(self.num_tokens_since_fired, dtype=t.bool)
            did_fire[active_indices] = True
            self.num_tokens_since_fired += num_tokens_in_step
            self.num_tokens_since_fired[did_fire] = 0

        auxk_loss = self.get_auxiliary_loss(
            (x_flat - x_reconstruct).detach(),
            post_relu_activations,
        )

        loss = reconstruction_loss + self.auxk_alpha * auxk_loss

        if self.use_spatial_loss:
            # Only the columns up to the widest target are ever used; slice
            # before the boolean gather so the copy stays that narrow.
            f_spatial = f.reshape(batch_size, num_patches, -1)[
                :, :, : self._spatial_end
            ]
            pre_topk_spatial = None
            topk_threshold = None
            if self.spatial_representation != "post_topk":
                pre_topk_spatial = post_relu_activations.reshape(
                    batch_size,
                    num_patches,
                    -1,
                )[:, :, : self._spatial_end]
            if self.spatial_similarity == "jaccard":
                positive_min = f.masked_fill(f <= 0, t.inf).min()
                expected_positive_count = self.k * x_flat.size(0)
                topk_threshold = t.where(
                    (f > 0).sum() < expected_positive_count,
                    t.zeros_like(positive_min),
                    positive_min,
                ).detach()
            spatial_supervised = spatial_supervised.to(f_spatial.device)
            supervision = supervision.to(f_spatial.device)
            spatial_target_losses = []
            reports_ignored_pairs = (
                supervision.ndim == 2 or self.affinity_masking_method == "otsu"
            )
            spatial_ignored_pair_rate = None
            spatial_positive_pair_rate = None
            spatial_negative_pair_rate = None
            support_activations = (
                pre_topk_spatial
                if self.spatial_representation == "pre_topk"
                else f_spatial
            )
            spatial_zero_support_rates = (
                self._spatial_zero_support_rates(support_activations) if logging else []
            )
            if spatial_supervised.sum() == 0:
                spatial_loss = t.tensor(0.0, device=f_spatial.device)
            else:
                supervised_targets = supervision[spatial_supervised]
                pair_masks = None
                if self.spatial_target == "bce":
                    eye = t.eye(
                        num_patches,
                        device=f_spatial.device,
                        dtype=t.bool,
                    )[None]
                    pair_masks = self.compute_pair_masks(
                        supervised_targets,
                        eye,
                    )
                    positive_pairs, negative_pairs = pair_masks
                    off_diagonal = (~eye).expand_as(positive_pairs)
                    spatial_positive_pair_rate = (
                        positive_pairs.sum() / off_diagonal.sum()
                    )
                    spatial_negative_pair_rate = (
                        negative_pairs.sum() / off_diagonal.sum()
                    )
                    if reports_ignored_pairs:
                        ignored_pairs = ~positive_pairs & ~negative_pairs & off_diagonal
                        spatial_ignored_pair_rate = (
                            ignored_pairs.sum() / off_diagonal.sum()
                        )
                spatial_loss, spatial_target_losses = self.weighted_spatial_loss(
                    f_spatial[spatial_supervised],
                    supervised_targets,
                    (
                        pre_topk_spatial[spatial_supervised]
                        if pre_topk_spatial is not None
                        else None
                    ),
                    topk_threshold,
                    pair_masks,
                )
            effective_spatial_weight = self.spatial_weight_schedule.weight(
                step,
                self.steps,
                self.lambda_spatial,
            )
            loss += effective_spatial_weight * spatial_loss
        else:
            effective_spatial_weight = self.lambda_spatial

        additional_metrics = {}
        additional = self.compute_additional_loss(
            batch,
            f.reshape(batch_size, num_patches, -1),
        )
        if additional is not None:
            additional_loss, additional_metrics = additional
            loss += additional_loss

        if not logging:
            return loss
        losses = {
            "l2_loss": reconstruction_loss.item(),
            "auxk_loss": auxk_loss.item(),
            "loss": loss.item(),
            "lambda_spatial": effective_spatial_weight,
            "lambda_spatial_final": self.lambda_spatial,
        }

        if self.use_spatial_loss:
            losses["spatial_loss"] = spatial_loss.item()
            if spatial_positive_pair_rate is not None:
                losses["spatial_positive_pair_rate"] = spatial_positive_pair_rate.item()
            if spatial_negative_pair_rate is not None:
                losses["spatial_negative_pair_rate"] = spatial_negative_pair_rate.item()
            if spatial_ignored_pair_rate is not None:
                losses["spatial_ignored_pair_rate"] = spatial_ignored_pair_rate.item()
            for target_index, zero_rate in enumerate(spatial_zero_support_rates):
                losses[f"spatial_zero_support_rate_target_{target_index}"] = (
                    zero_rate.item()
                )
            if len(self._spatial_targets) > 1:
                for target_index in range(len(self._spatial_targets)):
                    losses[f"spatial_loss_target_{target_index}"] = (
                        spatial_target_losses[target_index].item()
                        if spatial_target_losses
                        else 0.0
                    )

        losses.update(
            {
                name: value.item() if isinstance(value, t.Tensor) else value
                for name, value in additional_metrics.items()
            }
        )

        return namedtuple("LossLog", ["x", "x_hat", "f", "losses"])(
            x_flat,
            x_reconstruct,
            f,
            losses,
        )

    def update(self, step, batch):
        """Run one optimizer step and restore unit-norm decoder columns."""
        x, _, _ = self.unpack_batch(batch)

        if step == 0 and self._initialize_decoder_bias:
            x_flat = x.reshape(-1, x.shape[-1]).to(self.device)
            median = self.geometric_median(x_flat)
            self.ae.b_dec.data = median

        loss = self.loss(batch, step=step)
        loss.backward()

        self.ae.W_dec.grad = remove_gradient_parallel_to_decoder_directions(
            self.ae.W_dec.T,
            self.ae.W_dec.grad.T,
            self.ae.activation_dim,
            self.ae.dict_size,
        ).T

        t.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)

        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()

        self.ae.W_dec.data = set_decoder_norm_to_unit_norm(
            self.ae.W_dec.T,
            self.ae.activation_dim,
            self.ae.dict_size,
        ).T

        return loss.item()

    @property
    def config(self) -> dict:
        """Return the base trainer config plus spatial-loss settings."""
        cfg = super().config
        cfg.update(
            {
                "trainer_class": "SpatialMatryoshkaBatchTopKTrainer",
                "initial_checkpoint": self.initial_checkpoint,
                "lambda_spatial": self.lambda_spatial,
                "spatial_weight_schedule": (self.spatial_weight_schedule.to_config()),
                "spatial_tau": self.spatial_tau,
                "spatial_supervision_source": self.spatial_supervision_source,
                "spatial_representation": self.spatial_representation,
                "spatial_similarity": self.spatial_similarity,
                "spatial_ste": self.spatial_representation == "post_topk_ste",
                "spatial_jaccard_tau": self.spatial_jaccard_tau,
                "affinity_tau": self.affinity_tau,
                "affinity_gamma": self.affinity_gamma,
                "affinity_masking_method": self.affinity_masking_method,
                "energy_fraction": self.energy_fraction,
                "bce_margin": self.bce_margin,
                "bce_negative_margin": self.bce_negative_margin,
                "circle_margin": self.circle_margin,
                "circle_gamma": self.circle_gamma,
                "spatial_last_group_idx": self.spatial_last_group_idx,
                "spatial_target": self.spatial_target,
                "spatial_weighting": self.spatial_weighting,
                "spatial_include_last_group": self.spatial_include_last_group,
                "spatial_weight_decay": self.spatial_weight_decay,
            }
        )
        return cfg
