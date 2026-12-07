"""Compute held-out reconstruction R-squared or explained variance for an SAE.

The evaluator replays the training-time reconstruction path: all patches in an
image batch are flattened, BatchTopK is applied with threshold inference
disabled, and the complete active dictionary is decoded. R-squared is computed
separately for each batch and then averaged equally across batches.
Explained variance instead pools moments across the complete split and averages
per-feature scores uniformly, matching scikit-learn's default definition.

Usage:
    uv run --no-sync python \
      scripts/evaluation/reconstruction_r2/evaluate.py MODEL \
      --activation-cache CACHE_ROOT \
      --dataset-name cc3m \
      --split val \
      --batch-size 1024 \
      --device cuda
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
)
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from spatial_sae.data import ActivationsAndAffinity, collate_fn
from spatial_sae.data.registered_activations import (
    ActivationsAndAffinity as RegisteredActivationsAndAffinity,
    load_registered_training_split,
)
from spatial_sae.evaluation.reconstruction import reconstruction_r2


@dataclass(frozen=True)
class EvaluationRequest:
    """Inputs that uniquely define one reconstruction evaluation."""

    model_dir: Path
    activation_cache: Path
    dataset_name: str
    split: str
    batch_size: int
    device: str
    num_workers: int
    prefix_analysis: bool = False
    metric: str = "r2"
    shell_analysis: bool = False


@dataclass(frozen=True)
class EvaluationInputs:
    """Validated model, data, and output paths for one evaluation."""

    request: EvaluationRequest
    checkpoint_path: Path
    dataset: ActivationsAndAffinity | RegisteredActivationsAndAffinity
    output_dir: Path


@dataclass
class FeatureVariance:
    """Pool float64 feature means and centered sums without retaining all patches."""

    count: int = 0
    mean: torch.Tensor | None = None
    centered_sum: torch.Tensor | None = None

    def update(self, values: torch.Tensor) -> None:
        """Add a finite [patches, features] matrix to the population moments."""
        if values.ndim != 2 or values.numel() == 0:
            raise ValueError("Variance requires a nonempty [patches, features] matrix")
        if not torch.isfinite(values).all():
            raise ValueError("Variance inputs must be finite")
        variance, mean = torch.var_mean(values.double(), dim=0, correction=0)
        count = values.shape[0]
        centered_sum = variance * count
        if self.count == 0:
            self.count, self.mean, self.centered_sum = count, mean, centered_sum
            return
        difference = mean - self.mean
        total = self.count + count
        self.centered_sum = (
            self.centered_sum
            + centered_sum
            + difference.square() * (self.count * count / total)
        )
        self.mean = self.mean + difference * (count / total)
        self.count = total

    def variance(self) -> torch.Tensor:
        """Return population variance per feature over every accumulated patch."""
        if self.count == 0:
            raise ValueError("No patches accumulated for variance")
        return self.centered_sum / self.count


def explained_variance_per_feature(
    target_variance: torch.Tensor, residual_variance: torch.Tensor
) -> torch.Tensor:
    """Apply sklearn's EV definition, including its default force_finite=True.

    Both inputs contain one population variance per feature. Constant target
    features score 1 when residual variance is zero and 0 otherwise. No epsilon
    or clipping is used. Average the returned vector uniformly for the score.
    """
    scores = torch.ones_like(target_variance)
    varying = target_variance != 0
    scores[varying] = 1 - residual_variance[varying] / target_variance[varying]
    scores[~varying & (residual_variance != 0)] = 0
    return scores


def parse_args() -> EvaluationRequest:
    """Parse one model and held-out activation split from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Trained SAE run directory.")
    parser.add_argument(
        "--activation-cache",
        type=Path,
        required=True,
        help="Cache root containing the requested feature split.",
    )
    parser.add_argument(
        "--dataset-name",
        required=True,
        help="Short dataset name used in the result directory, such as cc3m.",
    )
    parser.add_argument("--split", default="val", help="Held-out cache split.")
    parser.add_argument(
        "--batch-size",
        type=int,
        required=True,
        help="Images per BatchTopK batch; this is part of the metric protocol.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device.")
    parser.add_argument(
        "--metric",
        choices=("r2", "explained_variance"),
        default="r2",
        help="R-squared (default) or global, uniformly averaged explained variance.",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--prefix-analysis",
        action="store_true",
        help="Also score cumulative prefixes and shell increments in separate outputs.",
    )
    scope.add_argument(
        "--shell-analysis",
        action="store_true",
        help="Score each disjoint shell alone; requires --metric explained_variance.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Activation-cache loader workers (default: 4).",
    )
    arguments = parser.parse_args()
    return EvaluationRequest(
        model_dir=arguments.model_dir,
        activation_cache=arguments.activation_cache,
        dataset_name=arguments.dataset_name,
        split=arguments.split,
        batch_size=arguments.batch_size,
        device=arguments.device,
        num_workers=arguments.num_workers,
        prefix_analysis=arguments.prefix_analysis,
        metric=arguments.metric,
        shell_analysis=arguments.shell_analysis,
    )


def require_path_component(value: str, field: str) -> None:
    """Require a nonempty filesystem-safe name without path separators."""
    if not value or Path(value).name != value or value in {".", ".."}:
        raise ValueError(f"{field} must be one nonempty path component")


def read_trainer_config(config_path: Path) -> dict[str, Any]:
    """Read and validate the trainer metadata saved beside a checkpoint."""
    with config_path.open("r", encoding="utf-8") as config_file:
        saved_config = json.load(config_file)
    trainer_config = saved_config.get("trainer")
    if not isinstance(trainer_config, dict):
        raise ValueError(f"Missing trainer configuration in {config_path}")
    return trainer_config


def load_evaluation_dataset(
    request: EvaluationRequest,
    trainer_config: dict[str, Any],
) -> ActivationsAndAffinity | RegisteredActivationsAndAffinity:
    """Load features using the run's saved cache format, never by fallback.

    Registered runs require ``.hydra/config.yaml`` and use the training
    representation checks with affinities disabled in memory. An explicit
    cache root may relocate the artifact, but must match that representation
    and the trainer's feature space. Legacy runs need no Hydra configuration.
    """
    config_path = request.model_dir / ".hydra/config.yaml"
    cfg = OmegaConf.load(config_path) if config_path.exists() else OmegaConf.create({})
    if not isinstance(cfg, DictConfig):
        raise ValueError(f"Saved run configuration must be a mapping: {config_path}")
    cache_format = OmegaConf.select(
        cfg, "activation_extraction.cache_format", default="combined"
    )
    if cache_format == "registered":
        registry_path = OmegaConf.select(cfg, "model_registry_path")
        if not isinstance(registry_path, str) or not registry_path:
            raise ValueError(
                "Registered evaluation requires a saved model_registry_path"
            )
        feature_cfg = OmegaConf.merge(cfg, {"sae": {"use_spatial_loss": False}})
        dataset = load_registered_training_split(
            request.activation_cache, request.split, feature_cfg
        )
        expected_metadata = {
            "model_id": cfg.image_encoder.model_name,
            "student_key": cfg.image_encoder.registry_key,
            "adapter": dataset.feature_manifest["artifact_contract"]["student"][
                "adapter"
            ],
            "feature_space": trainer_config.get("submodule_name"),
            "dataset": request.dataset_name,
        }
        for field, expected in expected_metadata.items():
            if dataset.feature_manifest[field] != expected:
                raise ValueError(
                    f"Registered feature manifest {field} differs from "
                    f"the saved configuration or request: "
                    f"{dataset.feature_manifest[field]!r} != {expected!r}"
                )
        return dataset
    if cache_format != "combined":
        raise ValueError(f"Unknown activation cache format: {cache_format}")

    manifest_path = request.activation_cache / request.split / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if manifest.get("schema_version", 1) != 1:
        raise ValueError(
            "Non-legacy activation caches require activation_extraction.cache_format="
            f"registered in the saved run configuration: {config_path}"
        )
    return ActivationsAndAffinity(
        root=request.activation_cache,
        split=request.split,
        load_affinity=False,
    )


def validate_request(request: EvaluationRequest) -> EvaluationInputs:
    """Resolve files and reject incompatible or ambiguous evaluation inputs."""
    if request.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if request.num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    if request.metric not in {"r2", "explained_variance"}:
        raise ValueError(f"Unknown reconstruction metric: {request.metric}")
    if request.shell_analysis and request.prefix_analysis:
        raise ValueError("Shell and prefix analysis are mutually exclusive")
    if request.shell_analysis and request.metric != "explained_variance":
        raise ValueError("Shell analysis requires the explained_variance metric")
    require_path_component(request.dataset_name, "dataset_name")
    require_path_component(request.split, "split")

    model_dir = request.model_dir.expanduser().resolve(strict=True)
    activation_cache = request.activation_cache.expanduser().resolve(strict=True)
    resolved_request = EvaluationRequest(
        model_dir=model_dir,
        activation_cache=activation_cache,
        dataset_name=request.dataset_name,
        split=request.split,
        batch_size=request.batch_size,
        device=request.device,
        num_workers=request.num_workers,
        prefix_analysis=request.prefix_analysis,
        metric=request.metric,
        shell_analysis=request.shell_analysis,
    )
    checkpoint_path = model_dir / "checkpoints/trainer_0/ae.pt"
    trainer_config_path = model_dir / "checkpoints/trainer_0/config.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SAE checkpoint not found: {checkpoint_path}")
    if not trainer_config_path.is_file():
        raise FileNotFoundError(
            f"SAE trainer configuration not found: {trainer_config_path}"
        )

    trainer_config = read_trainer_config(trainer_config_path)
    dataset = load_evaluation_dataset(resolved_request, trainer_config)
    expected_dimension = trainer_config.get("activation_dim")
    if expected_dimension != dataset.feature_dim:
        raise ValueError(
            "SAE and activation cache feature dimensions differ: "
            f"{expected_dimension} != {dataset.feature_dim}"
        )
    expected_model = trainer_config.get("lm_name")
    cache_model = dataset.manifest.get("student_model")
    if expected_model != cache_model:
        raise ValueError(
            "SAE and activation cache encoder models differ: "
            f"{expected_model!r} != {cache_model!r}"
        )

    suffix = (
        "_shells"
        if request.shell_analysis
        else ("_prefixes" if request.prefix_analysis else "")
    )
    output_dir = (
        model_dir
        / "evaluation"
        / f"reconstruction_{request.metric}{suffix}"
        / f"{request.dataset_name}_{request.split}"
    )
    if output_dir.exists():
        raise FileExistsError(f"Evaluation output already exists: {output_dir}")
    return EvaluationInputs(
        request=resolved_request,
        checkpoint_path=checkpoint_path,
        dataset=dataset,
        output_dir=output_dir,
    )


def checkpoint_sha256(checkpoint_path: Path) -> str:
    """Return the SHA-256 digest of one checkpoint file."""
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_loader(inputs: EvaluationInputs) -> DataLoader:
    """Build the deterministic image-batch loader used by BatchTopK."""
    device = torch.device(inputs.request.device)
    return DataLoader(
        inputs.dataset,
        batch_size=inputs.request.batch_size,
        shuffle=False,
        num_workers=inputs.request.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )


def evaluate_prefix_reconstructions(
    sae: MatryoshkaBatchTopKSAE,
    activations: torch.Tensor,
    codes: torch.Tensor,
) -> dict[str, Any]:
    """Score nested reconstructions using one shared full-dictionary code matrix.

    Activations are [patches, features] and codes are [patches, concepts].
    Each prefix includes the decoder bias exactly once. Shell increments are
    consecutive R-squared differences, starting from bias-only reconstruction.
    They depend on shell order and can be negative.
    """
    bias_score = float(
        reconstruction_r2(activations, sae.b_dec.expand_as(activations)).item()
    )
    previous_score = bias_score
    prefix_scores: list[float] = []
    shell_increments: list[float] = []
    for endpoint in sae.group_sizes.cumsum(0).tolist():
        reconstruction = (
            sae.decode(codes)
            if endpoint == sae.dict_size
            else codes[:, :endpoint] @ sae.W_dec[:endpoint] + sae.b_dec
        )
        score = float(reconstruction_r2(activations, reconstruction).item())
        prefix_scores.append(score)
        shell_increments.append(score - previous_score)
        previous_score = score
    return {
        "r2": prefix_scores[-1],
        "bias_only_r2": bias_score,
        "prefix_r2": prefix_scores,
        "shell_delta_r2": shell_increments,
    }


def evaluate_batches(
    sae: MatryoshkaBatchTopKSAE,
    loader: DataLoader,
    request: EvaluationRequest,
) -> list[dict[str, Any]]:
    """Compute one R-squared value for every deterministic image batch."""
    batch_scores: list[dict[str, Any]] = []
    device = torch.device(request.device)
    model_dtype = sae.W_enc.dtype
    with torch.inference_mode():
        for batch_index, batch in enumerate(
            tqdm(loader, desc="Reconstruction R-squared", unit="batch")
        ):
            activations = batch["activation"].to(
                device=device,
                dtype=model_dtype,
                non_blocking=True,
            )
            image_count, patch_count, feature_dim = activations.shape
            flattened = activations.reshape(-1, feature_dim)
            codes = sae.encode(flattened, use_threshold=False)
            if request.prefix_analysis:
                scores = evaluate_prefix_reconstructions(sae, flattened, codes)
            else:
                reconstruction = sae.decode(codes)
                scores = {
                    "r2": float(reconstruction_r2(flattened, reconstruction).item())
                }
            batch_scores.append(
                {
                    "batch_index": batch_index,
                    "num_images": image_count,
                    "num_activation_vectors": image_count * patch_count,
                    **scores,
                }
            )
    if not batch_scores:
        raise ValueError("Activation split produced no evaluation batches")
    return batch_scores


def summarize_prefix_batches(
    sae: MatryoshkaBatchTopKSAE,
    batch_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """Average each prefix and shell increment equally over image batches."""
    batch_count = len(batch_scores)
    prefixes = []
    start = 0
    for index, endpoint in enumerate(sae.group_sizes.cumsum(0).tolist()):
        prefixes.append(
            {
                "prefix_index": index + 1,
                "num_concepts": endpoint,
                "shell_start": start,
                "shell_stop": endpoint,
                "r2": sum(batch["prefix_r2"][index] for batch in batch_scores)
                / batch_count,
                "shell_delta_r2": sum(
                    batch["shell_delta_r2"][index] for batch in batch_scores
                )
                / batch_count,
            }
        )
        start = endpoint
    return {
        "metric": "reconstruction_r2_prefixes",
        "dictionary_scope": "cumulative_prefixes_of_complete_active_dictionary",
        "prefix_code_selection": "encode_full_dictionary_once_then_slice_without_reselection",
        "shell_delta_definition": "prefix_r2_minus_previous_prefix_r2_first_relative_to_bias_only",
        "bias_only_r2": sum(batch["bias_only_r2"] for batch in batch_scores)
        / batch_count,
        "prefixes": prefixes,
    }


def build_provenance(
    inputs: EvaluationInputs,
    sae: MatryoshkaBatchTopKSAE,
    batch_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """Record the shared checkpoint, feature cache, and reconstruction protocol."""
    request = inputs.request
    return {
        "dataset": request.dataset_name,
        "split": request.split,
        "num_images": len(inputs.dataset),
        "num_batches": len(batch_scores),
        "num_patches_per_image": int(inputs.dataset.activations.shape[1]),
        "feature_dim": int(inputs.dataset.feature_dim),
        "batch_size_images": request.batch_size,
        "last_batch_size_images": int(batch_scores[-1]["num_images"]),
        "batchtopk_k": int(sae.k.item()),
        "dictionary_size": int(sae.W_dec.shape[0]),
        "group_sizes": [int(size) for size in sae.group_sizes.tolist()],
        "dictionary_scope": "complete_active_dictionary",
        "use_threshold": False,
        "model_dir": str(request.model_dir),
        "checkpoint": str(inputs.checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256(inputs.checkpoint_path),
        "activation_cache": str(request.activation_cache),
        "activation_encoder": inputs.dataset.manifest["student_model"],
        "feature_space": inputs.dataset.feature_space,
        "device": str(torch.device(request.device)),
        "model_dtype": str(sae.W_enc.dtype),
    }


def build_report(
    inputs: EvaluationInputs,
    sae: MatryoshkaBatchTopKSAE,
    batch_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the unchanged R-squared report, with optional prefix analysis."""
    mean_r2 = sum(float(batch["r2"]) for batch in batch_scores) / len(batch_scores)
    request = inputs.request
    report = build_provenance(inputs, sae, batch_scores)
    report.update(
        {
            "metric": "reconstruction_r2",
            "definition": "1 - residual_sse / feature_mean_baseline_sse",
            "r2": mean_r2,
            "r2_percent": 100.0 * mean_r2,
            "aggregation": "arithmetic_mean_of_per_batch_r2",
            "batch_scores": batch_scores,
        }
    )
    if request.prefix_analysis:
        report.update(summarize_prefix_batches(sae, batch_scores))
    return report


def evaluate_explained_variance(
    sae: MatryoshkaBatchTopKSAE, inputs: EvaluationInputs
) -> dict[str, Any]:
    """Score the entire split using fixed BatchTopK codes and pooled moments.

    Each decoder output is still float32, as in R-squared evaluation. Residuals
    and population moments use float64. No batch-level EV scores are averaged.
    """
    request = inputs.request
    endpoints = (
        sae.group_sizes.cumsum(0).tolist()
        if request.prefix_analysis or request.shell_analysis
        else [sae.dict_size]
    )
    starts = [0, *endpoints[:-1]] if request.shell_analysis else [0] * len(endpoints)
    spans = list(zip(starts, endpoints, strict=True))
    original = FeatureVariance()
    residuals = [FeatureVariance() for _ in [0, *endpoints]]
    batches = []
    with torch.inference_mode():
        for batch in tqdm(
            build_loader(inputs), desc="Explained variance", unit="batch"
        ):
            activations = batch["activation"].to(
                device=inputs.request.device, dtype=sae.W_enc.dtype, non_blocking=True
            )
            flattened = activations.reshape(-1, activations.shape[-1])
            codes = sae.encode(flattened, use_threshold=False)
            original.update(flattened)
            for (start, endpoint), residual in zip(
                [(0, 0), *spans], residuals, strict=True
            ):
                if endpoint == 0:
                    reconstruction = sae.b_dec.expand_as(flattened)
                elif start == 0 and endpoint == sae.dict_size:
                    reconstruction = sae.decode(codes)
                else:
                    reconstruction = (
                        codes[:, start:endpoint] @ sae.W_dec[start:endpoint] + sae.b_dec
                    )
                residual.update(flattened.double() - reconstruction.double())
            batches.append({"num_images": int(activations.shape[0])})
    if not batches:
        raise ValueError("Activation split produced no evaluation batches")

    report = build_provenance(inputs, sae, batches)
    statistics = summarize_explained_variance(original, residuals)
    report.update(describe_explained_variance_regions(statistics, spans, request))
    report["batch_sizes_images"] = [batch["num_images"] for batch in batches]
    if inputs.request.prefix_analysis:
        report.update(
            {
                "metric": "reconstruction_explained_variance_prefixes",
                "dictionary_scope": "cumulative_prefixes_of_complete_active_dictionary",
                "prefix_code_selection": "encode_full_dictionary_once_then_slice_without_reselection",
                "shell_delta_definition": "prefix_ev_minus_previous_prefix_ev_first_relative_to_bias_only",
            }
        )
    return report


def summarize_explained_variance(
    original: FeatureVariance,
    residuals: list[FeatureVariance],
) -> dict[str, Any]:
    """Score global residual moments, with bias-only reconstruction first."""
    target_variance = original.variance()
    per_feature = [
        explained_variance_per_feature(target_variance, residual.variance())
        for residual in residuals
    ]
    scores = [float(score.mean().item()) for score in per_feature]
    reconstructions = [
        {
            "explained_variance": scores[index],
            "per_feature_explained_variance": per_feature[index].tolist(),
            "residual_variance": residuals[index].variance().tolist(),
        }
        for index in range(1, len(residuals))
    ]
    return {
        "metric": "reconstruction_explained_variance",
        "definition": "mean_features(1 - Var(residual_feature) / Var(original_feature))",
        "aggregation": "global_patch_population_variances_then_uniform_feature_average",
        "multioutput": "uniform_average",
        "force_finite": True,
        "moment_dtype": "torch.float64",
        "num_activation_vectors": original.count,
        "bias_only_explained_variance": scores[0],
        "target_feature_variance": target_variance.tolist(),
        "constant_target_features": int((target_variance == 0).sum().item()),
        "reconstructions": reconstructions,
    }


def describe_explained_variance_regions(
    statistics: dict[str, Any],
    spans: list[tuple[int, int]],
    request: EvaluationRequest,
) -> dict[str, Any]:
    """Label standalone shells separately from cumulative-prefix improvements.

    Spans use inclusive starts and exclusive stops. Isolated-shell reports
    deliberately have no full-dictionary EV or shell-delta fields.
    """
    report = {
        key: value for key, value in statistics.items() if key != "reconstructions"
    }
    reconstructions = statistics["reconstructions"]
    regions = []
    previous = statistics["bias_only_explained_variance"]
    for index, ((start, stop), result) in enumerate(
        zip(spans, reconstructions, strict=True)
    ):
        region = {"num_concepts": stop - start, **result}
        if request.shell_analysis:
            region.update(shell_index=index + 1, concept_start=start, concept_stop=stop)
        else:
            region.update(
                prefix_index=index + 1,
                shell_delta_ev=result["explained_variance"] - previous,
            )
        previous = result["explained_variance"]
        regions.append(region)
    if request.shell_analysis:
        report.update(
            {
                "metric": "reconstruction_explained_variance_shells",
                "dictionary_scope": "isolated_disjoint_shells",
                "shell_code_selection": "encode_full_dictionary_once_then_slice_without_reselection",
                "shell_reconstruction_definition": "codes[:, start:stop] @ W_dec[start:stop] + b_dec",
                "shells": regions,
            }
        )
    else:
        report.update(
            {
                "explained_variance": previous,
                "explained_variance_percent": 100 * previous,
                "prefixes": regions,
            }
        )
    return report


def evaluate(request: EvaluationRequest) -> Path:
    """Evaluate one checkpoint and save a new provenance-rich JSON report."""
    inputs = validate_request(request)
    device = torch.device(request.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but CUDA is unavailable")
    sae = MatryoshkaBatchTopKSAE.from_pretrained(
        inputs.checkpoint_path,
        device=device,
    ).eval()
    if sae.W_enc.shape[0] != inputs.dataset.feature_dim:
        raise ValueError("Checkpoint feature dimension differs from activation cache")

    if inputs.request.metric == "explained_variance":
        report = evaluate_explained_variance(sae, inputs)
    else:
        batch_scores = evaluate_batches(sae, build_loader(inputs), inputs.request)
        report = build_report(inputs, sae, batch_scores)
    inputs.output_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = inputs.output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(report, metrics_file, indent=2, allow_nan=False)
        metrics_file.write("\n")
    return metrics_path


def main() -> None:
    """Run one reconstruction evaluation and print its result path."""
    metrics_path = evaluate(parse_args())
    print(f"Saved {metrics_path}")


if __name__ == "__main__":
    main()
