"""Shared scratch-training and fine-tuning orchestration for spatial SAEs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from dictionary_learning.trainers.matryoshka_batch_top_k import (
    MatryoshkaBatchTopKSAE,
)
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from spatial_sae.data import (
    ActivationsAndAffinity,
    ActivationsAndLabels,
    SpatialSupervisionSampling,
    collate_fn,
)
from spatial_sae.models import SpatialMatryoshkaBatchTopKTrainer
from spatial_sae.training.joint_training import (
    JointTrainingRun,
    TrainingPhase,
    TrainingPhaseName,
    build_training_phases,
    train_joint_sae,
)
from spatial_sae.training.sae_training import trainSAE
from spatial_sae.utils.utils import activation_affinity_cache_name, set_seed


SOURCE_TRAINER_CLASSES = {
    "MatryoshkaBatchTopKTrainer",
    "SpatialMatryoshkaBatchTopKTrainer",
}
SOURCE_DICTIONARY_CLASS = "MatryoshkaBatchTopKSAE"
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
    initial_checkpoint: Path | None = None


@dataclass(frozen=True)
class PreparedJointTraining:
    """Resolved model and data inputs for ordered CC3M/MSeg training."""

    training: PreparedTraining
    phases: tuple[TrainingPhase, TrainingPhase]
    cc3m_calibration_loader: DataLoader


@dataclass(frozen=True)
class FineTuneSource:
    """Validated file locations and metadata for a source MSAE run."""

    run_dir: Path
    checkpoint_path: Path
    trainer_config_path: Path
    trainer_config: dict[str, object]
    checkpoint_sha256: str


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


def load_activation_split(
    cache_root: Path,
    split: str,
    cfg: DictConfig,
) -> Dataset:
    """Load one cache split for the configured supervision source.

    Args:
        cache_root: Directory containing cached train and validation splits.
        split: Cache split name.
        cfg: Resolved training configuration.

    Returns:
        Activation data paired with DINO affinities or semantic labels.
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
            raise ValueError("Registered VLM caches require dino_affinity supervision")
        return load_registered_training_split(cache_root, split, cfg)
    if cache_format != "combined":
        raise ValueError(f"Unknown activation cache format: {cache_format}")
    if source == "dino_affinity":
        return ActivationsAndAffinity(
            root=cache_root,
            split=split,
            load_affinity=True,
            spatial_supervision_fraction=(
                cfg.sae_training.spatial_supervision_fraction
            ),
            spatial_supervision_seed=cfg.seed,
        )
    if source == "semantic_labels":
        sampling = SpatialSupervisionSampling(
            fraction=cfg.sae_training.spatial_supervision_fraction,
            seed=cfg.seed,
        )
        return ActivationsAndLabels(cache_root, split, sampling)
    raise ValueError(f"Unknown spatial_supervision_source: {source}")


def manifest_comparison_fields(supervision_source: str) -> tuple[str, ...]:
    """Return manifest fields that must agree across train and validation.

    Args:
        supervision_source: ``dino_affinity`` or ``semantic_labels``.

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
    return FEATURE_MANIFEST_FIELDS + (
        "supervision_source",
        "datasets",
        "dataset_roots",
        "taxonomy",
        "mseg_ignore_index",
        "ignore_index",
        "patch_occupancy_threshold",
        "patch_grid",
        "preprocessing",
        "save_patch_labels",
    )


def validate_scratch_threshold_schedule(
    cfg: DictConfig,
    total_train_steps: int,
) -> None:
    """Require at least one threshold update for scratch MSeg training.

    Args:
        cfg: Resolved scratch-training configuration.
        total_train_steps: Number of optimizer steps in the complete run.

    Raises:
        ValueError: If MSeg scratch training would never update its threshold.
    """
    if cfg.data.name != "mseg_relabeled":
        return

    threshold_start_step = int(cfg.sae_training.threshold_start_step)
    final_step = total_train_steps - 1
    if threshold_start_step >= final_step:
        raise ValueError(
            "Scratch MSeg training must update the inference threshold: "
            f"threshold_start_step={threshold_start_step}, but the final "
            f"zero-based training step is {final_step}. Choose a smaller "
            "threshold_start_step."
        )


def checkpoint_sha256(path: Path) -> str:
    """Return a stable SHA-256 digest for a checkpoint file.

    Args:
        path: Checkpoint whose bytes should be hashed.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_finetune_source(source_run_dir: Path) -> FineTuneSource:
    """Read the checkpoint and trainer metadata from one source run.

    Args:
        source_run_dir: Existing training output containing
            ``checkpoints/trainer_0``.

    Returns:
        Source paths, parsed trainer configuration, and checkpoint digest.

    Raises:
        FileNotFoundError: If the source run or required artifacts are absent.
        ValueError: If ``config.json`` does not contain a trainer mapping.
    """
    run_dir = source_run_dir.expanduser().resolve(strict=True)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Source run is not a directory: {run_dir}")

    trainer_dir = run_dir / "checkpoints" / "trainer_0"
    checkpoint_path = trainer_dir / "ae.pt"
    trainer_config_path = trainer_dir / "config.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Source checkpoint missing: {checkpoint_path}")
    if not trainer_config_path.is_file():
        raise FileNotFoundError(
            f"Source trainer configuration missing: {trainer_config_path}"
        )

    with trainer_config_path.open(encoding="utf-8") as config_file:
        serialized_config = json.load(config_file)
    trainer_config = serialized_config.get("trainer")
    if not isinstance(trainer_config, dict):
        raise ValueError(
            f"Source trainer configuration is invalid: {trainer_config_path}"
        )

    return FineTuneSource(
        run_dir=run_dir,
        checkpoint_path=checkpoint_path,
        trainer_config_path=trainer_config_path,
        trainer_config=trainer_config,
        checkpoint_sha256=checkpoint_sha256(checkpoint_path),
    )


def inherit_source_bce_margins(
    cfg: DictConfig,
    source_trainer_config: dict[str, object],
) -> DictConfig:
    """Use both BCE margins saved by a spatial source model.

    Plain source models have no positive BCE margin, so their fine-tuning
    configuration remains unchanged. Older spatial checkpoints predate the
    negative-margin field; they inherit ``None``, which preserves the legacy
    single-margin objective.

    Args:
        cfg: Fine-tuning configuration.
        source_trainer_config: Trainer metadata saved beside the source
            checkpoint.

    Returns:
        A copied configuration containing the source model's BCE margins.
    """
    positive_margin = source_trainer_config.get("bce_margin")
    if positive_margin is None:
        return cfg

    inherited = OmegaConf.merge(
        cfg,
        {
            "sae_training": {
                "bce_margin": positive_margin,
                "bce_negative_margin": source_trainer_config.get("bce_negative_margin"),
            }
        },
    )
    if not isinstance(inherited, DictConfig):
        raise TypeError("Inherited fine-tuning configuration must be a mapping")
    return inherited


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
    if cfg.sae_training.spatial_supervision_source == "semantic_labels":
        raise ValueError(
            "semantic_labels supervision requires activation_extraction.cache_dir"
        )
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


def _require_new_finetune_output(output_dir: Path) -> None:
    existing_artifacts = [
        path
        for path in (
            output_dir / "initialization.json",
            output_dir / "metrics.jsonl",
            output_dir / "checkpoints",
        )
        if path.exists()
    ]
    if existing_artifacts:
        formatted_paths = ", ".join(str(path) for path in existing_artifacts)
        raise FileExistsError(
            f"Fine-tune output already contains run artifacts: {formatted_paths}"
        )


def _require_output_outside_source(output_dir: Path, source_dir: Path) -> Path:
    resolved_output = output_dir.expanduser().resolve()
    resolved_source = source_dir.expanduser().resolve(strict=True)
    if resolved_output == resolved_source or resolved_source in resolved_output.parents:
        raise ValueError("Fine-tune output directory must be outside the source run")
    return resolved_output


def _validate_split_manifests(
    train_dataset: Dataset,
    val_dataset: Dataset,
    supervision_source: str,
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
    return (
        f"{train_dataset.manifest['student_model']}"
        f"_{cfg.sae_training.spatial_supervision_source}_train"
    )


def prepare_training(
    cfg: DictConfig,
    output_dir: Path,
) -> PreparedTraining:
    """Resolve data loaders and immutable metadata shared by both phases.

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
        train_dataset,
        val_dataset,
        cfg.sae_training.spatial_supervision_source,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.sae_training.batch_size,
        num_workers=cfg.sae_training.num_workers,
        collate_fn=collate_fn,
        shuffle=cfg.sae_training.spatial_supervision_source == "semantic_labels",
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


def _joint_cache_root(cfg: DictConfig, phase: TrainingPhaseName) -> Path:
    configured = OmegaConf.select(
        cfg,
        f"joint_training.cache_dirs.{phase.value}",
    )
    if not configured:
        raise ValueError(f"joint_training.cache_dirs.{phase.value} is required")
    cache_root = Path(str(configured)).expanduser().resolve(strict=True)
    if not cache_root.is_dir():
        raise NotADirectoryError(f"Activation cache is not a directory: {cache_root}")
    return cache_root


def _validate_joint_feature_contract(
    cc3m_dataset: Dataset,
    mseg_dataset: Dataset,
) -> None:
    for field in FEATURE_MANIFEST_FIELDS:
        if cc3m_dataset.manifest.get(field) != mseg_dataset.manifest.get(field):
            raise ValueError(f"CC3M and MSeg manifests differ for {field}")
    if cc3m_dataset.activations.shape[1:] != mseg_dataset.activations.shape[1:]:
        raise ValueError("CC3M and MSeg activation shapes are not patch-aligned")


def prepare_joint_training(
    cfg: DictConfig,
    output_dir: Path,
) -> PreparedJointTraining:
    """Prepare strict ordered CC3M and MSeg training phases.

    Args:
        cfg: Resolved Hydra configuration with two explicit cache roots.
        output_dir: New directory for joint-training artifacts.

    Returns:
        Compatible data loaders, model settings, and run metadata.
    """
    cc3m_root = _joint_cache_root(cfg, TrainingPhaseName.CC3M)
    mseg_root = _joint_cache_root(cfg, TrainingPhaseName.MSEG)
    sampling = SpatialSupervisionSampling(
        fraction=cfg.sae_training.spatial_supervision_fraction,
        seed=cfg.seed,
    )
    cc3m_train = ActivationsAndAffinity(
        root=cc3m_root,
        split="train",
        load_affinity=True,
        spatial_supervision_fraction=sampling.fraction,
        spatial_supervision_seed=sampling.seed,
    )
    cc3m_val = ActivationsAndAffinity(
        root=cc3m_root,
        split="val",
        load_affinity=True,
        spatial_supervision_fraction=sampling.fraction,
        spatial_supervision_seed=sampling.seed,
    )
    cc3m_calibration = ActivationsAndAffinity(
        root=cc3m_root,
        split="train",
        load_affinity=False,
        spatial_supervision_fraction=sampling.fraction,
        spatial_supervision_seed=sampling.seed,
    )
    mseg_train = ActivationsAndLabels(mseg_root, "train", sampling)

    _validate_split_manifests(cc3m_train, cc3m_val, "dino_affinity")
    _validate_joint_feature_contract(cc3m_train, mseg_train)

    loader_options = {
        "batch_size": cfg.sae_training.batch_size,
        "num_workers": cfg.sae_training.num_workers,
        "collate_fn": collate_fn,
    }
    cc3m_train_loader = DataLoader(
        cc3m_train,
        shuffle=False,
        **loader_options,
    )
    mseg_train_loader = DataLoader(
        mseg_train,
        shuffle=True,
        **loader_options,
    )
    cc3m_val_loader = DataLoader(
        cc3m_val,
        shuffle=False,
        **loader_options,
    )
    cc3m_calibration_loader = DataLoader(
        cc3m_calibration,
        shuffle=False,
        **loader_options,
    )
    phases = build_training_phases(
        cfg.joint_training.phase_order,
        {
            TrainingPhaseName.CC3M: cc3m_train_loader,
            TrainingPhaseName.MSEG: mseg_train_loader,
        },
    )

    joint_cfg = OmegaConf.merge(
        cfg,
        {"sae_training": {"spatial_supervision_source": "joint"}},
    )
    if not isinstance(joint_cfg, DictConfig):
        raise TypeError("Joint training configuration must be a mapping")

    total_steps = (len(cc3m_train_loader) + len(mseg_train_loader)) * int(
        cfg.sae_training.num_epochs
    )
    run_config = OmegaConf.to_container(
        joint_cfg,
        resolve=True,
        throw_on_missing=True,
    )
    if not isinstance(run_config, dict):
        raise TypeError("Resolved joint training configuration must be a mapping")
    run_config.update(
        {
            "training_phase": "joint",
            "feature_space": cc3m_train.feature_space,
            "feature_dim": cc3m_train.feature_dim,
            "l2_normalized": cc3m_train.manifest["l2_normalized"],
            "activation_cache_dirs": {
                "cc3m": str(cc3m_root),
                "mseg": str(mseg_root),
            },
        }
    )
    training = PreparedTraining(
        cfg=joint_cfg,
        output_dir=output_dir,
        train_dataset=cc3m_train,
        train_loader=cc3m_train_loader,
        val_loader=cc3m_val_loader,
        activation_dim=int(cc3m_train.activations.shape[-1]),
        total_steps=total_steps,
        run_config=run_config,
    )
    return PreparedJointTraining(
        training=training,
        phases=phases,
        cc3m_calibration_loader=cc3m_calibration_loader,
    )


def _configured_group_sizes(training: PreparedTraining) -> list[int]:
    dictionary_size = int(
        training.activation_dim * training.cfg.sae.hyperparameters.expansion_factor
    )
    fractions = list(training.cfg.sae.hyperparameters.fractions)
    group_sizes = [int(fraction * dictionary_size) for fraction in fractions[:-1]]
    group_sizes.append(dictionary_size - sum(group_sizes))
    return group_sizes


def validate_finetune_compatibility(
    source: FineTuneSource,
    training: PreparedTraining,
) -> None:
    """Require the source MSAE and configured fine-tune model to be identical.

    Args:
        source: Parsed source-run metadata.
        training: Prepared fine-tuning data and model configuration.

    Raises:
        ValueError: If the SAE type, shape, hierarchy, sparsity, or feature
            space differs.
    """
    source_config = source.trainer_config
    trainer_class = source_config.get("trainer_class")
    if trainer_class not in SOURCE_TRAINER_CLASSES:
        raise ValueError(
            f"Unsupported source trainer_class={trainer_class!r}; expected an MSAE"
        )
    if source_config.get("dict_class") != SOURCE_DICTIONARY_CLASS:
        raise ValueError(
            f"Unsupported source dict_class={source_config.get('dict_class')!r}"
        )

    dictionary_size = int(
        training.activation_dim * training.cfg.sae.hyperparameters.expansion_factor
    )
    expected = {
        "activation_dim": training.activation_dim,
        "dict_size": dictionary_size,
        "k": int(training.cfg.sae.hyperparameters.k),
        "group_sizes": _configured_group_sizes(training),
        "lm_name": training.train_dataset.manifest["student_model"],
        "submodule_name": training.train_dataset.feature_space,
    }
    for field, expected_value in expected.items():
        actual_value = source_config.get(field)
        if actual_value != expected_value:
            raise ValueError(
                f"Source {field}={actual_value!r} does not match configured "
                f"fine-tune value {expected_value!r}"
            )


def _trainer_config(training: PreparedTraining) -> dict[str, object]:
    cfg = training.cfg
    schedule_config = OmegaConf.select(
        cfg,
        "sae_training.spatial_weight_schedule",
        default=None,
    )
    if schedule_config is not None:
        schedule_config = OmegaConf.to_container(
            schedule_config,
            resolve=True,
        )
        if not isinstance(schedule_config, dict):
            raise TypeError("spatial_weight_schedule must be a mapping")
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
        "wandb_name": (f"{cfg.data.name}_{wandb_run_name}" if wandb_run_name else None),
        "submodule_name": training.train_dataset.feature_space,
        "initial_checkpoint": (
            str(training.initial_checkpoint)
            if training.initial_checkpoint is not None
            else None
        ),
        "use_spatial_loss": cfg.sae.use_spatial_loss,
        "lambda_spatial": cfg.sae_training.lambda_spatial,
        "spatial_weight_schedule": schedule_config,
        "spatial_tau": cfg.sae_training.spatial_tau,
        "spatial_supervision_source": (cfg.sae_training.spatial_supervision_source),
        "spatial_representation": cfg.sae_training.spatial_representation,
        "spatial_similarity": cfg.sae_training.spatial_similarity,
        "spatial_jaccard_tau": cfg.sae_training.spatial_jaccard_tau,
        "affinity_tau": cfg.sae_training.affinity_tau,
        "affinity_masking_method": cfg.sae_training.affinity_masking_method,
        "energy_fraction": cfg.sae_training.energy_fraction,
        "affinity_gamma": cfg.sae_training.affinity_gamma,
        "bce_margin": cfg.sae_training.bce_margin,
        "bce_negative_margin": cfg.sae_training.bce_negative_margin,
        "circle_margin": cfg.sae_training.circle_margin,
        "circle_gamma": cfg.sae_training.circle_gamma,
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


def _execute_joint_training(prepared: PreparedJointTraining) -> None:
    training = prepared.training
    training.output_dir.mkdir(parents=True, exist_ok=True)
    run = JointTrainingRun(
        phases=prepared.phases,
        validation_loader=training.val_loader,
        calibration_loader=prepared.cc3m_calibration_loader,
        trainer_config=_trainer_config(training),
        output_dir=training.output_dir,
        epochs=int(training.cfg.sae_training.num_epochs),
        log_steps=int(training.cfg.logging.log_steps),
        device=str(training.cfg.device),
        run_config=training.run_config,
        use_wandb=bool(training.cfg.wandb.use_wandb),
        wandb_entity=str(training.cfg.wandb.entity),
        wandb_project=str(training.cfg.wandb.project),
    )
    train_joint_sae(run)


def run_scratch_training(cfg: DictConfig, output_dir: Path) -> None:
    """Train a newly initialized SAE and enforce threshold calibration.

    Args:
        cfg: Resolved Hydra training configuration.
        output_dir: New directory for checkpoints and metrics.
    """
    set_seed(cfg.seed)
    training = prepare_training(cfg, output_dir)
    run_config = dict(training.run_config)
    run_config["training_phase"] = "scratch"
    training = replace(training, run_config=run_config)
    validate_scratch_threshold_schedule(cfg, training.total_steps)
    _execute_training(training)


def run_joint_training(cfg: DictConfig, output_dir: Path) -> None:
    """Train one SAE with ordered CC3M and MSeg phases.

    Args:
        cfg: Resolved Hydra joint-training configuration.
        output_dir: New directory for checkpoints and metrics.
    """
    set_seed(cfg.seed)
    prepared = prepare_joint_training(cfg, output_dir)
    _execute_joint_training(prepared)


def run_finetuning(
    cfg: DictConfig,
    output_dir: Path,
    source_run_dir: Path,
) -> None:
    """Fine-tune an MSAE into a new directory with fresh optimizer state.

    Args:
        cfg: Resolved Hydra training configuration.
        output_dir: New directory for fine-tuning artifacts.
        source_run_dir: Existing MSAE run used only for initialization.

    Raises:
        ValueError: If the output overlaps the source or the models differ.
        RuntimeError: If the source checkpoint changes during fine-tuning.
    """
    set_seed(cfg.seed)
    source = load_finetune_source(source_run_dir)
    resolved_output = _require_output_outside_source(output_dir, source.run_dir)
    _require_new_finetune_output(resolved_output)

    fine_tune_cfg = inherit_source_bce_margins(cfg, source.trainer_config)
    training = prepare_training(fine_tune_cfg, resolved_output)
    validate_finetune_compatibility(source, training)
    provenance = {
        "mode": "finetune",
        "created_at": current_time(),
        "source_run": str(source.run_dir),
        "source_checkpoint": str(source.checkpoint_path),
        "source_trainer_config": str(source.trainer_config_path),
        "source_checkpoint_sha256": source.checkpoint_sha256,
        "optimizer_restored": False,
        "scheduler_restored": False,
        "threshold_restored": True,
        "decoder_bias_restored": True,
        "bce_margins": {
            "positive": training.cfg.sae_training.bce_margin,
            "negative": training.cfg.sae_training.bce_negative_margin,
            "inherited_from_source": (
                source.trainer_config.get("bce_margin") is not None
            ),
        },
    }
    resolved_output.mkdir(parents=True, exist_ok=True)
    write_json_atomically(resolved_output / "initialization.json", provenance)

    run_config = dict(training.run_config)
    run_config["training_phase"] = "finetune"
    run_config["initialization"] = provenance
    initialized_training = replace(
        training,
        run_config=run_config,
        initial_checkpoint=source.checkpoint_path,
    )
    _execute_training(initialized_training)

    final_source_digest = checkpoint_sha256(source.checkpoint_path)
    if final_source_digest != source.checkpoint_sha256:
        raise RuntimeError("Source checkpoint changed during fine-tuning")


def _run_with_status(
    output_dir: Path,
    phase: str,
    operation: Callable[[], None],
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
        output_dir,
        "scratch",
        lambda: run_scratch_training(cfg, output_dir),
    )


def run_joint_training_with_status(cfg: DictConfig, output_dir: Path) -> None:
    """Run ordered CC3M/MSeg training and record its lifecycle.

    Args:
        cfg: Resolved Hydra joint-training configuration.
        output_dir: New directory for training artifacts and ``status.json``.
    """
    _run_with_status(
        output_dir,
        "joint",
        lambda: run_joint_training(cfg, output_dir),
    )


def run_finetuning_with_status(
    cfg: DictConfig,
    output_dir: Path,
    source_run_dir: Path,
) -> None:
    """Run fine-tuning and record its lifecycle.

    Args:
        cfg: Resolved Hydra training configuration.
        output_dir: New directory for fine-tuning artifacts and status.
        source_run_dir: Existing MSAE run used only for initialization.
    """
    resolved_output = _require_output_outside_source(output_dir, source_run_dir)
    _run_with_status(
        resolved_output,
        "finetune",
        lambda: run_finetuning(cfg, resolved_output, source_run_dir),
    )
