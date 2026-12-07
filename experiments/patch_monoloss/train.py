"""Train one Matryoshka BatchTopK SAE with Patch-MonoLoss.

Usage:
    uv run --no-sync python -m experiments.patch_monoloss.train \
        +patch_monoloss.mode=idx0 \
        +patch_monoloss.lambda_mono=1.0 \
        +patch_monoloss.mono_weight_decay=0.5 \
        hydra.run.dir=outputs/example
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import hydra
import torch
from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
)
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from spatial_sae.training.sae_training import trainSAE
from spatial_sae.utils.utils import activation_affinity_cache_name, set_seed

from .data import (
    PatchMonoLossDataset,
    default_dino_cache_root,
    patch_monoloss_collate,
)
from .trainer import PatchMonoLossTrainer


def current_time() -> str:
    """Return current UTC time in ISO 8601 form."""
    return datetime.now(timezone.utc).isoformat()


def write_status(path: Path, status: dict[str, object]) -> None:
    """Atomically write one training lifecycle status file."""
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as status_file:
        json.dump(status, status_file, indent=2)
    temporary_path.replace(path)


def required_config(config: DictConfig, key: str):
    """Return one required Hydra value or fail with its full key."""
    value = OmegaConf.select(config, key)
    if value is None:
        raise ValueError(f"Missing required config value: {key}")
    return value


def activation_cache_root(config: DictConfig) -> Path:
    """Resolve the existing CLIP patch-activation cache root."""
    configured = OmegaConf.select(config, "activation_extraction.cache_dir")
    if configured:
        return Path(configured)
    return (
        Path(config.activation_extraction.saving_dump_root)
        / "activations"
        / activation_affinity_cache_name(
            student_model=config.image_encoder.model_name,
            teacher_model=config.teacher_model.model_name,
            affinity_source=config.activation_extraction.affinity_source,
            affinity_threshold=config.activation_extraction.affinity_threshold,
        )
    )


def run_training(config: DictConfig, output_dir: Path) -> None:
    """Build aligned datasets, the Patch-MonoLoss trainer, and train the SAE."""
    set_seed(config.seed)
    mono_mode = str(required_config(config, "patch_monoloss.mode"))
    lambda_mono = float(required_config(config, "patch_monoloss.lambda_mono"))
    mono_weight_decay = float(
        required_config(config, "patch_monoloss.mono_weight_decay")
    )

    clip_root = activation_cache_root(config)
    configured_dino_root = OmegaConf.select(
        config,
        "patch_monoloss.dino_cache_root",
    )
    dino_root = (
        Path(configured_dino_root)
        if configured_dino_root
        else default_dino_cache_root(
            config.activation_extraction.saving_dump_root,
            config.teacher_model.model_name,
        )
    )
    dataset_arguments = {
        "activation_root": clip_root,
        "dino_root": dino_root,
        "expected_dino_model": str(config.teacher_model.model_name),
    }
    train_dataset = PatchMonoLossDataset(split="train", **dataset_arguments)
    val_dataset = PatchMonoLossDataset(split="val", **dataset_arguments)
    if train_dataset.activations.shape[-1] != val_dataset.activations.shape[-1]:
        raise ValueError("Training and validation activation dimensions differ")
    if train_dataset.dino_features.shape[-1] != val_dataset.dino_features.shape[-1]:
        raise ValueError("Training and validation DINO dimensions differ")

    loader_arguments = {
        "batch_size": int(config.sae_training.batch_size),
        "num_workers": int(config.sae_training.num_workers),
        "collate_fn": patch_monoloss_collate,
    }
    train_loader = torch.utils.data.DataLoader(train_dataset, **loader_arguments)
    val_loader = torch.utils.data.DataLoader(val_dataset, **loader_arguments)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * int(config.sae_training.num_epochs)
    activation_dim = int(train_dataset.activations.shape[-1])
    dictionary_size = int(activation_dim * config.sae.hyperparameters.expansion_factor)

    experiment_id = OmegaConf.select(config, "experiment.id")
    sweep_name = OmegaConf.select(config, "experiment.sweep_name")
    if experiment_id is not None and sweep_name is not None:
        wandb_run_name = f"{sweep_name}_{experiment_id}"
    elif experiment_id is not None:
        wandb_run_name = str(experiment_id)
    else:
        wandb_run_name = f"patch_monoloss_{mono_mode}_l{lambda_mono}"

    trainer_config = {
        "trainer": PatchMonoLossTrainer,
        "dict_class": MatryoshkaBatchTopKSAE,
        "lr": float(config.sae_training.lr),
        "steps": total_steps,
        "warmup_steps": int(config.sae_training.warmup_steps),
        "decay_start": None,
        "seed": int(config.seed),
        "activation_dim": activation_dim,
        "dict_size": dictionary_size,
        "group_fractions": list(config.sae.hyperparameters.fractions),
        "k": int(config.sae.hyperparameters.k),
        "device": str(config.device),
        "layer": -1,
        "lm_name": train_dataset.manifest["student_model"],
        "wandb_name": (
            f"{config.data.name}_{wandb_run_name}" if config.wandb.use_wandb else None
        ),
        "submodule_name": train_dataset.feature_space,
        "use_spatial_loss": False,
        "lambda_spatial": 0.0,
        "lambda_mono": lambda_mono,
        "mono_mode": mono_mode,
        "mono_weight_decay": mono_weight_decay,
    }

    run_config = OmegaConf.to_container(
        config,
        resolve=True,
        throw_on_missing=True,
    )
    run_config.update(
        {
            "feature_space": train_dataset.feature_space,
            "feature_dim": train_dataset.feature_dim,
            "l2_normalized": train_dataset.manifest["l2_normalized"],
            "activation_cache_dir": str(clip_root),
            "dino_patch_cache_dir": str(dino_root),
            "dino_patch_model": train_dataset.dino_manifest["model_name"],
            "dino_patch_feature_dim": train_dataset.dino_manifest["feature_dim"],
        }
    )

    trainSAE(
        data=train_loader,
        trainer_configs=[trainer_config],
        steps=steps_per_epoch,
        metrics_path=output_dir / "metrics.jsonl",
        save_steps=None,
        save_dir=output_dir / "checkpoints",
        use_wandb=bool(config.wandb.use_wandb),
        log_steps=int(config.logging.log_steps),
        wandb_project=str(config.wandb.project),
        wandb_entity=str(config.wandb.entity),
        val_data=val_loader,
        epochs=int(config.sae_training.num_epochs),
        dead_feature_threshold=int(config.sae_training.dead_feature_threshold),
        run_cfg=run_config,
        device=str(config.device),
    )


def run_with_status(config: DictConfig, output_dir: Path) -> None:
    """Train one model and record running, failed, or completed status."""
    status_path = output_dir / "status.json"
    checkpoint_path = output_dir / "checkpoints" / "trainer_0" / "ae.pt"
    metrics_path = output_dir / "metrics.jsonl"
    base_status = {
        "started_at": current_time(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    write_status(status_path, base_status | {"status": "running"})
    try:
        run_training(config, output_dir)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Final checkpoint missing: {checkpoint_path}")
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Metrics file missing: {metrics_path}")
    except Exception as error:
        write_status(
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
    write_status(
        status_path,
        base_status
        | {
            "status": "completed",
            "finished_at": current_time(),
            "checkpoint": str(checkpoint_path),
            "metrics": str(metrics_path),
        },
    )


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="config",
)
def main(config: DictConfig) -> None:
    """Train one configured Patch-MonoLoss experiment."""
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    run_with_status(config, output_dir)


if __name__ == "__main__":
    main()
