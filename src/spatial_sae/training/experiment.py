"""Scratch-training orchestration for teacher-supervised spatial SAEs."""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from dictionary_learning.trainers.matryoshka_batch_top_k import MatryoshkaBatchTopKSAE
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
from spatial_sae.data import ActivationsAndAffinity, collate_fn
from spatial_sae.models import SpatialMatryoshkaBatchTopKTrainer
from spatial_sae.training.sae_training import trainSAE
from spatial_sae.utils.utils import activation_affinity_cache_name, set_seed

FEATURE_MANIFEST_FIELDS = (
    "student_model",
    "feature_space",
    "feature_dim",
    "l2_normalized",
)


@dataclass(frozen=True)
class PreparedTraining:
    """Resolved data and configuration for one training phase."""

    cfg: DictConfig
    output_dir: Path
    train_dataset: Dataset
    train_loader: DataLoader
    val_loader: DataLoader
    activation_dim: int
    total_steps: int
    run_config: dict[str, object]


def current_time() -> str:
    """Return the current UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def write_json_atomically(path: Path, content: dict[str, object]) -> None:
    """Write one JSON document without exposing a partially written file.

    Args:
        path: Final JSON destination whose parent already exists.
        content: JSON-serializable mapping to persist.
    """
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(content, output_file, indent=2)
    temporary_path.replace(path)


def load_activation_split(cache_root: Path, split: str, cfg: DictConfig) -> Dataset:
    """Load one cache split for the configured supervision source.

    Args:
        cache_root: Directory containing cached train and validation splits.
        split: Cache split name.
        cfg: Resolved training configuration.

    Returns:
        Activation data paired with frozen teacher affinities.
    """
    source = cfg.sae_training.spatial_supervision_source
    cache_format = OmegaConf.select(
        cfg, "activation_extraction.cache_format", default="combined"
    )
    if cache_format == "registered":
        from spatial_sae.data.registered_activations import (
            load_registered_training_split,
        )

        if source != "dino_affinity":
            raise ValueError("Registered caches require dino_affinity supervision")
        return load_registered_training_split(cache_root, split, cfg)
    if cache_format != "combined":
        raise ValueError(f"Unknown activation cache format: {cache_format}")
    if source == "dino_affinity":
        return ActivationsAndAffinity(
            root=cache_root,
            split=split,
            load_affinity=True,
            spatial_supervision_fraction=cfg.sae_training.spatial_supervision_fraction,
            spatial_supervision_seed=cfg.seed,
        )
    raise ValueError(f"Unknown spatial_supervision_source: {source}")


def manifest_comparison_fields(supervision_source: str) -> tuple[str, ...]:
    """Return manifest fields that must agree across train and validation.

    Args:
        supervision_source: ``dino_affinity`` for frozen teacher affinities.

    Returns:
        Manifest keys defining the selected cache contract.
    """
    if supervision_source == "dino_affinity":
        return FEATURE_MANIFEST_FIELDS + (
            "teacher_model",
            "teacher_revision",
            "affinity_source",
            "affinity_threshold",
        )
    raise ValueError("Release training requires teacher affinities")


def _activation_cache_root(cfg: DictConfig) -> Path:
    if OmegaConf.select(cfg, "activation_extraction.cache_format") == "registered":
        feature_root = OmegaConf.select(cfg, "activation_extraction.feature_cache_dir")
        if not feature_root:
            raise ValueError(
                "Registered training requires activation_extraction.feature_cache_dir"
            )
        return Path(feature_root)
    configured_cache_dir = OmegaConf.select(cfg, "activation_extraction.cache_dir")
    if configured_cache_dir:
        return Path(configured_cache_dir)
    return (
        Path(cfg.activation_extraction.saving_dump_root)
        / "activations"
        / activation_affinity_cache_name(
            student_model=cfg.image_encoder.model_name,
            teacher_model=cfg.teacher_model.model_name,
            affinity_source=cfg.activation_extraction.affinity_source,
            affinity_threshold=cfg.activation_extraction.affinity_threshold,
        )
    )


def _validate_split_manifests(
    train_dataset: Dataset, val_dataset: Dataset, supervision_source: str
) -> None:
    if hasattr(train_dataset, "feature_manifest"):
        for name in ("feature_manifest", "affinity_manifest"):
            train_manifest = getattr(train_dataset, name)
            val_manifest = getattr(val_dataset, name)
            train_contract = (
                None if train_manifest is None else train_manifest["artifact_contract"]
            )
            val_contract = (
                None if val_manifest is None else val_manifest["artifact_contract"]
            )
            if train_contract != val_contract:
                raise ValueError(f"Training and validation {name} contracts differ")
    for field in manifest_comparison_fields(supervision_source):
        if train_dataset.manifest.get(field) != val_dataset.manifest.get(field):
            raise ValueError(f"Training and validation manifests differ for {field}")


def _wandb_run_name(cfg: DictConfig, train_dataset: Dataset) -> str | None:
    if not cfg.wandb.use_wandb:
        return None
    experiment_id = OmegaConf.select(cfg, "experiment.id")
    sweep_name = OmegaConf.select(cfg, "experiment.sweep_name")
    if experiment_id is not None and sweep_name is not None:
        return f"{sweep_name}_{experiment_id}"
    if experiment_id is not None:
        return str(experiment_id)
    return f"{train_dataset.manifest['student_model']}_{cfg.sae_training.spatial_supervision_source}_train"


def prepare_training(cfg: DictConfig, output_dir: Path) -> PreparedTraining:
    """Resolve data loaders and immutable metadata for a training run.

    Args:
        cfg: Resolved Hydra training configuration.
        output_dir: New directory for this run's artifacts.

    Returns:
        Loaded datasets, data loaders, dimensions, and resolved configuration.
    """
    activation_root = _activation_cache_root(cfg)
    train_dataset = load_activation_split(activation_root, "train", cfg)
    val_dataset = load_activation_split(activation_root, "val", cfg)
    activation_dim = int(train_dataset.activations.shape[-1])
    if int(val_dataset.activations.shape[-1]) != activation_dim:
        raise ValueError("Training and validation activation dimensions differ")
    _validate_split_manifests(
        train_dataset, val_dataset, cfg.sae_training.spatial_supervision_source
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.sae_training.batch_size,
        num_workers=cfg.sae_training.num_workers,
        collate_fn=collate_fn,
        shuffle=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.sae_training.batch_size,
        num_workers=cfg.sae_training.num_workers,
        collate_fn=collate_fn,
    )
    run_config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    if not isinstance(run_config, dict):
        raise TypeError("Resolved training configuration must be a mapping")
    run_config.update(
        {
            "feature_space": train_dataset.feature_space,
            "feature_dim": train_dataset.feature_dim,
            "l2_normalized": train_dataset.manifest["l2_normalized"],
            "activation_cache_dir": str(activation_root),
        }
    )
    total_steps = len(train_loader) * int(cfg.sae_training.num_epochs)
    return PreparedTraining(
        cfg=cfg,
        output_dir=output_dir,
        train_dataset=train_dataset,
        train_loader=train_loader,
        val_loader=val_loader,
        activation_dim=activation_dim,
        total_steps=total_steps,
        run_config=run_config,
    )


def _trainer_config(training: PreparedTraining) -> dict[str, object]:
    cfg = training.cfg
    hidden_size = int(
        training.activation_dim * cfg.sae.hyperparameters.expansion_factor
    )
    wandb_run_name = _wandb_run_name(cfg, training.train_dataset)
    return {
        "trainer": SpatialMatryoshkaBatchTopKTrainer,
        "dict_class": MatryoshkaBatchTopKSAE,
        "lr": float(cfg.sae_training.lr),
        "steps": training.total_steps,
        "warmup_steps": cfg.sae_training.warmup_steps,
        "threshold_beta": cfg.sae_training.threshold_beta,
        "threshold_start_step": cfg.sae_training.threshold_start_step,
        "decay_start": None,
        "seed": cfg.seed,
        "activation_dim": training.activation_dim,
        "dict_size": hidden_size,
        "group_fractions": list(cfg.sae.hyperparameters.fractions),
        "k": cfg.sae.hyperparameters.k,
        "device": cfg.device,
        "layer": -1,
        "lm_name": training.train_dataset.manifest["student_model"],
        "wandb_name": f"{cfg.data.name}_{wandb_run_name}" if wandb_run_name else None,
        "submodule_name": training.train_dataset.feature_space,
        "use_spatial_loss": cfg.sae.use_spatial_loss,
        "lambda_spatial": cfg.sae_training.lambda_spatial,
        "spatial_tau": cfg.sae_training.spatial_tau,
        "spatial_supervision_source": cfg.sae_training.spatial_supervision_source,
        "spatial_representation": cfg.sae_training.spatial_representation,
        "spatial_similarity": cfg.sae_training.spatial_similarity,
        "affinity_masking_method": cfg.sae_training.affinity_masking_method,
        "affinity_gamma": cfg.sae_training.affinity_gamma,
        "bce_margin": cfg.sae_training.bce_margin,
        "bce_negative_margin": cfg.sae_training.bce_negative_margin,
        "spatial_last_group_idx": cfg.sae.hyperparameters.spatial_last_group_idx,
        "spatial_target": cfg.sae_training.spatial_target,
        "spatial_weighting": cfg.sae_training.spatial_weighting,
        "spatial_include_last_group": cfg.sae_training.spatial_include_last_group,
        "spatial_weight_decay": cfg.sae_training.spatial_weight_decay,
    }


def _execute_training(training: PreparedTraining) -> None:
    training.output_dir.mkdir(parents=True, exist_ok=True)
    trainSAE(
        data=training.train_loader,
        trainer_configs=[_trainer_config(training)],
        steps=len(training.train_loader),
        metrics_path=training.output_dir / "metrics.jsonl",
        save_steps=None,
        save_dir=training.output_dir / "checkpoints",
        use_wandb=training.cfg.wandb.use_wandb,
        log_steps=training.cfg.logging.log_steps,
        wandb_project=training.cfg.wandb.project,
        wandb_entity=training.cfg.wandb.entity,
        val_data=training.val_loader,
        epochs=training.cfg.sae_training.num_epochs,
        dead_feature_threshold=training.cfg.sae_training.dead_feature_threshold,
        run_cfg=training.run_config,
        device=training.cfg.device,
    )


def run_scratch_training(cfg: DictConfig, output_dir: Path) -> None:
    """Train a newly initialized SAE on cached patch features.

    Args:
        cfg: Resolved Hydra training configuration.
        output_dir: New directory for checkpoints and metrics.
    """
    set_seed(cfg.seed)
    training = prepare_training(cfg, output_dir)
    run_config = dict(training.run_config)
    run_config["training_phase"] = "scratch"
    training = replace(training, run_config=run_config)
    _execute_training(training)


def _run_with_status(
    output_dir: Path, phase: str, operation: Callable[[], None]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "status.json"
    checkpoint_path = output_dir / "checkpoints" / "trainer_0" / "ae.pt"
    metrics_path = output_dir / "metrics.jsonl"
    base_status = {
        "phase": phase,
        "started_at": current_time(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    write_json_atomically(status_path, base_status | {"status": "running"})
    try:
        operation()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Final checkpoint missing: {checkpoint_path}")
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Metrics file missing: {metrics_path}")
    except Exception as error:
        write_json_atomically(
            status_path,
            base_status
            | {
                "status": "failed",
                "finished_at": current_time(),
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
        )
        raise
    write_json_atomically(
        status_path,
        base_status
        | {
            "status": "completed",
            "finished_at": current_time(),
            "checkpoint": str(checkpoint_path),
            "metrics": str(metrics_path),
        },
    )


def run_scratch_training_with_status(cfg: DictConfig, output_dir: Path) -> None:
    """Run scratch training and record its lifecycle.

    Args:
        cfg: Resolved Hydra training configuration.
        output_dir: New directory for training artifacts and ``status.json``.
    """
    _run_with_status(
        output_dir, "scratch", lambda: run_scratch_training(cfg, output_dir)
    )
