"""Native attribution maps from CLIP patch-level SAE activations.

Example:
    >>> attributer = NativeAttributer(clip_model, sae)
    >>> result = attributer.attribute(pixel_values)
    >>> result["concept_indices"].shape
    torch.Size([number_of_active_concepts])
    >>> result["attribution_maps"].shape
    torch.Size([number_of_active_concepts, 224, 224])

``pixel_values`` must already be preprocessed for the CLIP model. The returned
maps contain raw SAE activations; normalization for a metric or visualization
is intentionally left to the caller.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
)
from torch import Tensor, nn
from transformers import CLIPVisionModelWithProjection


class NativeAttributer(nn.Module):
    """Generate spatial maps directly from high-level SAE concept activations.

    The class runs an already-loaded CLIP vision model, removes the CLS token,
    applies CLIP's final LayerNorm and visual projection, and encodes every
    patch embedding with the trained SAE. A
    concept is active when its thresholded activation is positive for at least
    one patch. Its patch scores are reshaped to the CLIP patch grid and
    bilinearly upsampled to the input image size.

    Args:
        clip_model: The loaded Hugging Face CLIP vision model with projection
            used to produce the SAE training activations.
        sae: The loaded Matryoshka SAE trained on that model's patch features.
    """

    def __init__(
        self,
        clip_model: CLIPVisionModelWithProjection,
        sae: MatryoshkaBatchTopKSAE,
        high_level_size: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()

        if clip_model.visual_projection.out_features != sae.activation_dim:
            raise ValueError(
                "Model projection size must match the SAE activation dimension"
            )
        if sae.threshold.item() < 0:
            raise ValueError("sae must have a learned inference threshold")
        self.device = device or "cuda"
        self.high_level_size = high_level_size or int(sae.group_sizes[0].item())
        self.clip_model = clip_model.eval().to(self.device)
        self.sae = sae.eval().to(self.device)

        self.image_size = self.clip_model.config.image_size
        self.patch_size = self.clip_model.config.patch_size

    @torch.inference_mode()
    def attribute(
        self,
        pixel_values: Tensor,
        interpolate_pos_encoding: bool = False,
    ) -> dict[str, Tensor]:
        """Compute native attribution maps for all active high-level concepts.

        Args:
            pixel_values: One CLIP-preprocessed image with shape
                ``[1, 3, height, width]``.
            interpolate_pos_encoding: Interpolate CLIP's position embeddings
                for inputs larger than the model's native image size (as the
                sliding-window segmentation protocol does for 448 crops).

        Returns:
            A dictionary containing:

            - ``concept_indices``: SAE indices of active high-level concepts.
            - ``max_activations``: Maximum patch activation for each concept.
            - ``attribution_maps``: Raw upsampled maps with shape
              ``[active_concepts, height, width]``.

        Raises:
            ValueError: If the input does not contain exactly one image.
            RuntimeError: If CLIP does not produce a square patch grid.
        """

        if pixel_values.ndim != 4 or pixel_values.shape[0] != 1:
            raise ValueError("pixel_values must have shape [1, 3, height, width]")

        # TODO we need to change this to adapt to any vision model.
        outputs = self.clip_model.vision_model(
            pixel_values=pixel_values,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )
        patch_embeddings = outputs.last_hidden_state[:, 1:, :]
        patch_embeddings = self.clip_model.vision_model.post_layernorm(patch_embeddings)
        patch_embeddings = self.clip_model.visual_projection(patch_embeddings)

        num_patches = patch_embeddings.shape[1]
        # TODO this works only when the image is square.
        grid_size = math.isqrt(num_patches)
        if grid_size * grid_size != num_patches:
            raise RuntimeError("The model patch embeddings do not form a square grid")

        patch_embeddings = patch_embeddings.reshape(num_patches, -1)
        sae_features = self.sae.encode(patch_embeddings, use_threshold=True)
        high_level_features = sae_features[:, : self.high_level_size]

        max_activations = high_level_features.max(dim=0).values
        concept_indices = torch.nonzero(
            max_activations > 0,
            as_tuple=False,
        ).flatten()
        max_activations = max_activations[concept_indices]

        attribution_maps = high_level_features[:, concept_indices].T
        attribution_maps = attribution_maps.reshape(-1, 1, grid_size, grid_size)
        attribution_maps = F.interpolate(
            attribution_maps,
            size=pixel_values.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[:, 0]

        return {
            "concept_indices": concept_indices,
            "max_activations": max_activations,
            "attribution_maps": attribution_maps,
        }
