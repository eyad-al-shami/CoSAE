"""Registry-backed image-model adapters for Spatial SAE extraction.

All adapter methods accept the same geometrically transformed RGB raster: a
floating-point tensor in ``[0, 1]`` shaped ``[B, 3, H, W]``. Adapters, rather
than the extraction loop, own model-specific photometric preprocessing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AutoImageProcessor, AutoModel, CLIPVisionModelWithProjection

from spatial_sae.models.model_registry import (
    DINO_AFFINITY_SIGNALS,
    TIPS_V2_AFFINITY_SIGNALS,
    StudentSpec,
    TeacherSpec,
    ValidatedModelPair,
)


def cosine_affinity(
    patch_features: Tensor,
    threshold: float | None = None,
) -> Tensor:
    """Return pairwise cosine similarities for ``[B, P, D]`` features."""
    if patch_features.ndim != 3:
        raise ValueError("patch_features must have shape [B, P, D]")
    if patch_features.shape[1] < 1 or patch_features.shape[2] < 1:
        raise ValueError("patch_features must contain patches and feature channels")
    if not torch.isfinite(patch_features).all():
        raise ValueError("patch_features contain non-finite values")

    normalized = F.normalize(patch_features, p=2, dim=-1)
    affinity = normalized @ normalized.transpose(-1, -2)
    if threshold is not None:
        affinity = affinity.masked_fill(affinity < float(threshold), 0)
    return affinity


def _integer_patch_size(value: Any) -> int:
    """Normalize a square scalar/tuple patch size to an integer."""
    if isinstance(value, (tuple, list)):
        if len(value) != 2 or int(value[0]) != int(value[1]):
            raise ValueError(f"Only square patch sizes are supported, got {value!r}")
        return int(value[0])
    return int(value)


def _model_device_and_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    """Return the device and floating dtype of the model's first parameter."""
    try:
        parameter = next(model.parameters())
    except StopIteration:
        return torch.device("cpu"), torch.float32
    return parameter.device, parameter.dtype


def _freeze_for_inference(model: nn.Module) -> None:
    """Put a loaded model in deterministic, frozen inference mode."""
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def _validate_shared_images(
    images: Tensor,
    *,
    patch_size: int,
    input_size: int | None = None,
    supported_input_sizes: tuple[int, ...] | None = None,
) -> tuple[int, int]:
    """Validate the shared pre-normalization image contract."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape [B, 3, H, W]")
    if not images.is_floating_point():
        raise TypeError("images must be floating point tensors in [0, 1]")
    if not torch.isfinite(images).all():
        raise ValueError("images contain non-finite values")
    if images.numel() and (images.amin() < 0 or images.amax() > 1):
        raise ValueError("images must be in the [0, 1] range")

    height, width = (int(images.shape[-2]), int(images.shape[-1]))
    if input_size is not None and (height, width) != (input_size, input_size):
        raise ValueError(
            f"Expected {input_size}x{input_size} shared input, got {height}x{width}"
        )
    if supported_input_sizes is not None and (
        height != width or height not in supported_input_sizes
    ):
        supported = ", ".join(str(size) for size in supported_input_sizes)
        raise ValueError(
            f"Input {height}x{width} is not supported; expected one of [{supported}]"
        )
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"Input {height}x{width} is not divisible by patch size {patch_size}"
        )
    return height, width


def _move_to_model(images: Tensor, model: nn.Module) -> Tensor:
    """Move already-preprocessed pixels to the model's input device and dtype."""
    device, dtype = _model_device_and_dtype(model)
    return images.to(device=device, dtype=dtype)


def _hf_preprocess(processor: Callable[..., Any], images: Tensor) -> Tensor:
    """Apply only a Hugging Face processor's photometric normalization."""
    batch = processor(
        images=images,
        return_tensors="pt",
        do_resize=False,
        do_center_crop=False,
        do_rescale=False,
    )
    try:
        return batch["pixel_values"]
    except (KeyError, TypeError) as error:
        raise ValueError("Image processor did not return pixel_values") from error


def _validate_patch_output(
    features: Tensor,
    *,
    batch_size: int,
    grid_size: tuple[int, int],
    feature_dim: int | None = None,
) -> None:
    """Validate a model's observed patch-output contract."""
    expected_patches = grid_size[0] * grid_size[1]
    if features.ndim != 3:
        raise ValueError("Patch features must have shape [B, P, D]")
    if features.shape[:2] != (batch_size, expected_patches):
        raise ValueError(
            "Patch output shape does not match the registry grid: "
            f"got {tuple(features.shape[:2])}, expected "
            f"{(batch_size, expected_patches)}"
        )
    if feature_dim is not None and features.shape[-1] != feature_dim:
        raise ValueError(
            f"Patch feature dimension is {features.shape[-1]}, expected {feature_dim}"
        )
    if not torch.isfinite(features).all():
        raise ValueError("Patch features contain non-finite values")


class ClipStudentAdapter:
    """Extract unnormalized post-projection CLIP patch features."""

    def __init__(
        self,
        spec: StudentSpec,
        cache_dir: str | None = None,
        *,
        model: nn.Module | None = None,
        processor: Callable[..., Any] | None = None,
    ) -> None:
        if spec.adapter != "clip_post_projection":
            raise ValueError(
                f"Student {spec.key!r} requires adapter {spec.adapter!r}, not CLIP"
            )
        if spec.token_order != "row_major":
            raise ValueError("CLIP adapter supports only row_major patch tokens")

        self.spec = spec
        self.model_name = spec.model_id
        self.revision = spec.revision
        self.patch_size = int(spec.patch_size)
        self.feature_dim = int(spec.feature_dim)
        self.input_size = int(spec.input_size)
        self.model = model or CLIPVisionModelWithProjection.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            device_map="auto",
            cache_dir=cache_dir,
        )
        self.processor = processor or AutoImageProcessor.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            cache_dir=cache_dir,
        )
        _freeze_for_inference(self.model)
        self._validate_model_contract()

    def _validate_model_contract(self) -> None:
        config = self.model.config
        observed_patch_size = _integer_patch_size(config.patch_size)
        observed_image_size = _integer_patch_size(config.image_size)
        observed_dim = int(self.model.visual_projection.out_features)
        if observed_patch_size != self.patch_size:
            raise ValueError(
                f"Loaded CLIP patch size {observed_patch_size} differs from registry "
                f"value {self.patch_size}"
            )
        if observed_image_size != self.input_size:
            raise ValueError(
                f"Loaded CLIP input size {observed_image_size} differs from registry "
                f"value {self.input_size}"
            )
        if observed_dim != self.feature_dim:
            raise ValueError(
                f"Loaded CLIP projection dimension {observed_dim} differs from "
                f"registry value {self.feature_dim}"
            )

    @torch.inference_mode()
    def get_features(self, images: Tensor) -> Tensor:
        """Return CLIP patch features shaped ``[B, P, projection_dim]``."""
        height, width = _validate_shared_images(
            images,
            patch_size=self.patch_size,
            input_size=self.input_size,
        )
        pixel_values = _move_to_model(
            _hf_preprocess(self.processor, images), self.model
        )
        outputs = self.model.vision_model(pixel_values=pixel_values)
        prefix_tokens = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        features = outputs.last_hidden_state[:, prefix_tokens:, :]
        features = self.model.vision_model.post_layernorm(features)
        features = self.model.visual_projection(features)
        grid_size = (height // self.patch_size, width // self.patch_size)
        _validate_patch_output(
            features,
            batch_size=images.shape[0],
            grid_size=grid_size,
            feature_dim=self.feature_dim,
        )
        return features


class DinoTeacherAdapter:
    """Extract DINO raw final-attention Q/K/V cosine affinities."""

    def __init__(
        self,
        spec: TeacherSpec,
        affinity_signal: str,
        cache_dir: str | None = None,
        *,
        model: nn.Module | None = None,
        processor: Callable[..., Any] | None = None,
    ) -> None:
        if spec.adapter != "dino_qkv":
            raise ValueError(
                f"Teacher {spec.key!r} requires adapter {spec.adapter!r}, not DINO"
            )
        if spec.family not in {"dinov2", "dinov3"}:
            raise ValueError(f"DINO adapter cannot load family {spec.family!r}")
        if spec.normalization != "image_processor":
            raise ValueError("DINO adapter requires normalization='image_processor'")
        if affinity_signal not in DINO_AFFINITY_SIGNALS:
            raise ValueError(f"Unsupported DINO affinity signal: {affinity_signal}")
        if affinity_signal not in spec.supported_signals:
            raise ValueError(
                f"Teacher {spec.key!r} does not allow signal {affinity_signal!r}"
            )
        if spec.token_order != "row_major":
            raise ValueError("DINO adapter supports only row_major patch tokens")

        self.spec = spec
        self.model_name = spec.model_id
        self.revision = spec.revision
        self.affinity_signal = affinity_signal
        self.patch_size = int(spec.patch_size)
        self.supported_input_sizes = tuple(int(x) for x in spec.supported_input_sizes)
        self.model = model or AutoModel.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            trust_remote_code=bool(spec.trust_remote_code),
            device_map="auto",
            cache_dir=cache_dir,
        )
        self.processor = processor or AutoImageProcessor.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            cache_dir=cache_dir,
        )
        _freeze_for_inference(self.model)
        self._validate_model_contract()
        self._captured_projection: Tensor | None = None
        self._hook_handle = self._register_projection_hook()

    def _validate_model_contract(self) -> None:
        observed = _integer_patch_size(self.model.config.patch_size)
        if observed != self.patch_size:
            raise ValueError(
                f"Loaded DINO patch size {observed} differs from registry value "
                f"{self.patch_size}"
            )

    def _get_last_attention_layer(self) -> nn.Module:
        """Return the final self-attention module for supported HF DINO ViTs."""
        if hasattr(self.model, "layer"):
            return self.model.layer[-1].attention
        if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "layer"):
            return self.model.encoder.layer[-1].attention.attention
        if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "layers"):
            return self.model.encoder.layers[-1].attention.attention
        raise AttributeError("Unsupported DINO transformer attention layout")

    @staticmethod
    def _projection_names(attention: nn.Module) -> dict[str, str]:
        if all(hasattr(attention, name) for name in ("q_proj", "k_proj", "v_proj")):
            return {"q": "q_proj", "k": "k_proj", "v": "v_proj"}
        if all(hasattr(attention, name) for name in ("query", "key", "value")):
            return {"q": "query", "k": "key", "v": "value"}
        raise AttributeError("DINO attention has no recognized q/k/v projections")

    def _register_projection_hook(self):
        projection_key = self.affinity_signal.removeprefix("raw_last_").removesuffix(
            "_cosine"
        )
        attention = self._get_last_attention_layer()
        projection_name = self._projection_names(attention)[projection_key]

        def capture_projection(_module, _inputs, output):
            if not isinstance(output, Tensor) or output.ndim != 3:
                raise ValueError("DINO q/k/v projection must have shape [B, T, D]")
            self._captured_projection = output

        return getattr(attention, projection_name).register_forward_hook(
            capture_projection
        )

    @torch.inference_mode()
    def get_affinity(
        self,
        images: Tensor,
        threshold: float | None = None,
    ) -> tuple[Tensor, tuple[int, int]]:
        """Return raw-last-Q/K/V patch cosine affinity and grid size."""
        height, width = _validate_shared_images(
            images,
            patch_size=self.patch_size,
            supported_input_sizes=self.supported_input_sizes,
        )
        pixel_values = _move_to_model(
            _hf_preprocess(self.processor, images), self.model
        )
        self._captured_projection = None
        self.model(pixel_values=pixel_values)
        if self._captured_projection is None:
            raise RuntimeError("DINO final-attention projection hook did not run")

        prefix_tokens = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        patch_features = self._captured_projection[:, prefix_tokens:, :]
        grid_size = (height // self.patch_size, width // self.patch_size)
        _validate_patch_output(
            patch_features,
            batch_size=images.shape[0],
            grid_size=grid_size,
        )
        return cosine_affinity(patch_features, threshold), grid_size


class TipsV2TeacherAdapter:
    """Extract either supported TIPSv2 final-value affinity protocol."""

    def __init__(
        self,
        spec: TeacherSpec,
        affinity_signal: str,
        cache_dir: str | None = None,
        *,
        model: nn.Module | None = None,
    ) -> None:
        if spec.adapter != "tipsv2":
            raise ValueError(
                f"Teacher {spec.key!r} requires adapter {spec.adapter!r}, not TIPSv2"
            )
        if spec.family != "tipsv2":
            raise ValueError(f"TIPSv2 adapter cannot load family {spec.family!r}")
        if affinity_signal not in TIPS_V2_AFFINITY_SIGNALS:
            raise ValueError(f"Unsupported TIPSv2 affinity signal: {affinity_signal}")
        if affinity_signal not in spec.supported_signals:
            raise ValueError(
                f"Teacher {spec.key!r} does not allow signal {affinity_signal!r}"
            )
        if spec.token_order != "row_major":
            raise ValueError("TIPSv2 adapter supports only row_major patch tokens")
        if spec.normalization != "none":
            raise ValueError("TIPSv2 adapter requires normalization='none'")
        if not spec.trust_remote_code:
            raise ValueError("Pinned TIPSv2 profiles must enable trust_remote_code")

        self.spec = spec
        self.model_name = spec.model_id
        self.revision = spec.revision
        self.affinity_signal = affinity_signal
        self.patch_size = int(spec.patch_size)
        self.supported_input_sizes = tuple(int(x) for x in spec.supported_input_sizes)
        self.model = model or AutoModel.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            trust_remote_code=True,
            device_map="auto",
            cache_dir=cache_dir,
        )
        _freeze_for_inference(self.model)
        self.vision_encoder = self._get_vision_encoder()
        self._validate_model_contract()
        self._captured_qkv: Tensor | None = None
        self._qkv_hook_handle = None
        if self.affinity_signal == "raw_last_v_cosine":
            self._qkv_hook_handle = self._register_qkv_hook()

    def _get_vision_encoder(self) -> nn.Module:
        vision_encoder = getattr(self.model, "vision_encoder", None)
        if vision_encoder is None:
            raise AttributeError("TIPSv2 model does not expose vision_encoder")
        return vision_encoder

    def _all_blocks(self) -> list[nn.Module]:
        if bool(getattr(self.vision_encoder, "chunked_blocks", False)):
            return [
                block
                for chunk in self.vision_encoder.blocks
                for block in chunk
                if not isinstance(block, nn.Identity)
            ]
        return list(self.vision_encoder.blocks)

    def _validate_model_contract(self) -> None:
        observed = _integer_patch_size(self.model.config.patch_size)
        vision_observed = _integer_patch_size(self.vision_encoder.patch_size)
        if observed != self.patch_size or vision_observed != self.patch_size:
            raise ValueError(
                "Loaded TIPSv2 patch size differs from registry value "
                f"{self.patch_size}: config={observed}, vision={vision_observed}"
            )
        blocks = self._all_blocks()
        if not blocks:
            raise ValueError("TIPSv2 vision encoder contains no transformer blocks")
        attention = blocks[-1].attn
        if not hasattr(attention, "qkv") or not hasattr(attention, "proj"):
            raise AttributeError(
                "TIPSv2 final attention must expose fused qkv and proj"
            )

    def _register_qkv_hook(self):
        final_attention = self._all_blocks()[-1].attn

        def capture_qkv(_module, _inputs, output):
            if not isinstance(output, Tensor) or output.ndim != 3:
                raise ValueError("TIPSv2 fused qkv output must have shape [B, T, 3D]")
            self._captured_qkv = output

        return final_attention.qkv.register_forward_hook(capture_qkv)

    @staticmethod
    def _select_values(qkv: Tensor, num_heads: int) -> Tensor:
        batch_size, num_tokens, three_dim = qkv.shape
        if three_dim % 3:
            raise ValueError("TIPSv2 fused qkv width must be divisible by three")
        hidden_dim = three_dim // 3
        if hidden_dim % num_heads:
            raise ValueError("TIPSv2 hidden dimension must be divisible by num_heads")
        head_dim = hidden_dim // num_heads
        projections = qkv.reshape(
            batch_size,
            num_tokens,
            3,
            num_heads,
            head_dim,
        ).permute(2, 0, 3, 1, 4)
        values = projections[2]
        return values.transpose(1, 2).reshape(batch_size, num_tokens, hidden_dim)

    def _raw_last_values(self, pixel_values: Tensor) -> Tensor:
        self._captured_qkv = None
        self.model.encode_image(pixel_values)
        if self._captured_qkv is None:
            raise RuntimeError("TIPSv2 final fused-qkv hook did not run")
        attention = self._all_blocks()[-1].attn
        return self._select_values(self._captured_qkv, int(attention.num_heads))

    def _maskclip_value_path(self, pixel_values: Tensor) -> Tensor:
        """Reproduce the official TIPSv2 zero-shot segmentation value path."""
        blocks = self._all_blocks()
        hidden = self.vision_encoder.prepare_tokens_with_masks(pixel_values)
        for block in blocks[:-1]:
            hidden = block(hidden)

        final_block = blocks[-1]
        normalized = final_block.norm1(hidden)
        qkv = final_block.attn.qkv(normalized)
        values = self._select_values(qkv, int(final_block.attn.num_heads))
        value_output = final_block.attn.proj(values)
        value_output = final_block.ls1(value_output)
        value_hidden = value_output + hidden

        mlp_output = final_block.norm2(value_hidden)
        mlp_output = final_block.ls2(final_block.mlp(mlp_output))
        value_hidden = value_hidden + mlp_output
        return self.vision_encoder.norm(value_hidden)

    @torch.inference_mode()
    def get_affinity(
        self,
        images: Tensor,
        threshold: float | None = None,
    ) -> tuple[Tensor, tuple[int, int]]:
        """Return the selected TIPSv2 value-derived cosine affinity."""
        height, width = _validate_shared_images(
            images,
            patch_size=self.patch_size,
            supported_input_sizes=self.supported_input_sizes,
        )
        pixel_values = _move_to_model(images, self.model)
        if self.affinity_signal == "raw_last_v_cosine":
            all_tokens = self._raw_last_values(pixel_values)
        else:
            all_tokens = self._maskclip_value_path(pixel_values)

        prefix_tokens = 1 + int(self.vision_encoder.num_register_tokens)
        patch_features = all_tokens[:, prefix_tokens:, :]
        grid_size = (height // self.patch_size, width // self.patch_size)
        _validate_patch_output(
            patch_features,
            batch_size=images.shape[0],
            grid_size=grid_size,
        )
        return cosine_affinity(patch_features, threshold), grid_size


def build_student_adapter(
    spec: StudentSpec,
    cache_dir: str | None = None,
) -> ClipStudentAdapter:
    """Build an allow-listed student adapter from a registry profile."""
    if spec.adapter == "clip_post_projection":
        return ClipStudentAdapter(spec, cache_dir=cache_dir)
    raise ValueError(f"Unsupported student adapter: {spec.adapter!r}")


def build_teacher_adapter(
    spec: TeacherSpec,
    affinity_signal: str,
    cache_dir: str | None = None,
) -> DinoTeacherAdapter | TipsV2TeacherAdapter:
    """Build an allow-listed teacher adapter from a registry profile."""
    if spec.adapter == "dino_qkv":
        return DinoTeacherAdapter(spec, affinity_signal, cache_dir=cache_dir)
    if spec.adapter == "tipsv2":
        return TipsV2TeacherAdapter(spec, affinity_signal, cache_dir=cache_dir)
    raise ValueError(f"Unsupported teacher adapter: {spec.adapter!r}")


def build_adapters(
    pair: ValidatedModelPair,
    cache_dir: str | None = None,
) -> tuple[
    ClipStudentAdapter,
    DinoTeacherAdapter | TipsV2TeacherAdapter,
]:
    """Build both adapters from an already validated registry pair."""
    return (
        build_student_adapter(pair.student, cache_dir=cache_dir),
        build_teacher_adapter(
            pair.teacher,
            pair.affinity_signal,
            cache_dir=cache_dir,
        ),
    )
