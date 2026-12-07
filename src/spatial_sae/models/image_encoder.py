"""Frozen vision encoders for patch features and teacher affinities."""

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoImageProcessor, AutoModel, CLIPVisionModelWithProjection


class ImageEncoder:
    """Load frozen image features or final-attention affinity signals."""

    def __init__(
        self,
        model_name: str = "",
        is_teacher: bool = False,
        affinity_source: str = "v",
        revision: str = "main",
    ) -> None:
        if not model_name:
            raise ValueError("model_name must not be empty")
        self.model_name = model_name
        self.revision = revision
        self.model = self._load_model(model_name, revision)
        self.processor = AutoImageProcessor.from_pretrained(
            model_name,
            revision=revision,
        )

        self.is_teacher = is_teacher
        if affinity_source not in {"q", "k", "v"}:
            raise ValueError("affinity_source must be one of 'q', 'k', or 'v'")
        self.affinity_source = affinity_source
        self.freeze_model()
        if self.is_teacher:
            self.register_hooks()
        self.prefix_tokens = 1 + getattr(
            self.model.config,
            "num_register_tokens",
            0,
        )

    def _load_model(self, model_name: str, revision: str):
        """Load the vision encoder for a Hugging Face image model.

        Args:
            model_name: Hugging Face model id.
            revision: Hugging Face branch, tag, or commit to load.

        Returns:
            A frozen-ready vision model. CLIP ids include the pretrained visual
            projection; other ids use ``AutoModel``.
        """
        if "clip" in model_name.lower():
            return CLIPVisionModelWithProjection.from_pretrained(
                model_name,
                revision=revision,
                device_map="auto",
            )
        return AutoModel.from_pretrained(
            model_name,
            revision=revision,
            device_map="auto",
        )

    def register_hooks(self) -> None:
        """Capture last-layer q/k/v tensors.

        Stores:
            self.hook_features["q"]: Tensor shaped [B, num_heads, T, head_dim]
            self.hook_features["k"]: Tensor shaped [B, num_heads, T, head_dim]
            self.hook_features["v"]: Tensor shaped [B, num_heads, T, head_dim]

        where T includes CLS/register/patch tokens.
        """
        self.hook_features = {}
        last_attention_layer = self._get_last_attention_layer()
        projection_names = self._get_projection_names(last_attention_layer)

        def save_projection(name: str):
            def hook(_module, _inputs, output):
                self.hook_features[name] = self._reshape_attention_projection(
                    output,
                    last_attention_layer,
                )

            return hook

        for projection in ("q", "k", "v"):
            projection_layer = getattr(
                last_attention_layer,
                projection_names[projection],
            )
            projection_layer.register_forward_hook(save_projection(projection))

    def _get_last_attention_layer(self):
        """Return the final self-attention module for supported HF ViT models."""
        if hasattr(self.model, "layer"):
            return self.model.layer[-1].attention
        if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "layer"):
            return self.model.encoder.layer[-1].attention.attention
        if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "layers"):
            return self.model.encoder.layers[-1].attention.attention
        raise AttributeError("Unsupported vision transformer attention layout")

    def _get_projection_names(self, attention_layer) -> dict[str, str]:
        """Return q/k/v projection attribute names for an attention module."""
        if all(
            hasattr(attention_layer, name) for name in ("q_proj", "k_proj", "v_proj")
        ):
            return {"q": "q_proj", "k": "k_proj", "v": "v_proj"}
        if all(hasattr(attention_layer, name) for name in ("query", "key", "value")):
            return {"q": "query", "k": "key", "v": "value"}
        raise AttributeError("Attention module has no recognized q/k/v projections")

    def _reshape_attention_projection(
        self,
        projection: Tensor,
        attention_layer,
    ) -> Tensor:
        """Reshape a q/k/v projection to [B, heads, tokens, head_dim]."""
        if hasattr(attention_layer, "transpose_for_scores"):
            return attention_layer.transpose_for_scores(projection)

        num_heads = getattr(
            attention_layer,
            "num_heads",
            self.model.config.num_attention_heads,
        )
        head_dim = getattr(
            attention_layer,
            "head_dim",
            self.model.config.hidden_size // num_heads,
        )
        batch_size, num_tokens, _ = projection.shape
        return projection.view(
            batch_size,
            num_tokens,
            num_heads,
            head_dim,
        ).transpose(1, 2)

    def freeze_model(self) -> None:
        """Disable gradients for every image-encoder parameter."""
        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @torch.inference_mode()
    def get_features(self, input: Tensor) -> Tensor:
        """Return non-normalized, post-projection CLIP patch features.

        The CLS token is removed before applying CLIP's pretrained final
        LayerNorm and visual projection. No L2 normalization is applied.

        Args:
            input: Images shaped ``[B, C, H, W]``.

        Returns:
            A tensor shaped ``[B, P, projection_dim]``.
        """
        if self.is_teacher:
            raise ValueError("Teacher encoders produce affinities, not CLIP features")

        outputs = self.model.vision_model(pixel_values=input)
        features = outputs.last_hidden_state[:, self.prefix_tokens :, :]
        features = self.model.vision_model.post_layernorm(features)
        return self.model.visual_projection(features)

    @torch.inference_mode()
    def get_affinity(
        self,
        input: Tensor,
        threshold: float | None = 0.2,
    ) -> tuple[Tensor, tuple[int, int]]:
        """Compute cosine affinity between teacher q/k/v patch features.

        Args:
            input: Float images shaped ``[B, 3, H, W]`` in ``[0, 1]``.
                Height and width must be divisible by the teacher patch size.
            threshold: Set affinities below this value to zero. Use ``None``
                to retain the raw affinity matrix.

        Returns:
            Affinity matrices shaped ``[B, P, P]`` and patch-grid dimensions.
        """
        if not self.is_teacher:
            raise ValueError("Affinity can only be computed for teacher models")
        if input.ndim != 4 or input.shape[1] != 3:
            raise ValueError("input must have shape [B, 3, H, W]")

        patch_size = self.model.config.patch_size
        height, width = input.shape[-2:]

        if height % patch_size or width % patch_size:
            raise ValueError("Image dimensions must be divisible by patch size")

        self.model(pixel_values=input)
        raw_features = self.hook_features[self.affinity_source]

        features = raw_features.transpose(1, 2)
        features = features[:, self.prefix_tokens :, :, :]
        features = features.flatten(-2, -1)
        features = features.permute(0, 2, 1)
        features = F.normalize(features, dim=1)

        affinity = features.transpose(1, 2) @ features

        if threshold is not None:
            affinity = affinity.masked_fill(affinity < threshold, 0)

        return affinity, (height // patch_size, width // patch_size)
