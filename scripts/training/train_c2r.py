"""Train C2R from scratch with a saved three-epoch SAE training recipe.

Usage: python scripts/training/train_c2r.py REFERENCE_CONFIG --variant local
       --weight 1 --output NEW_RUN_DIRECTORY

Only this entry point selects C2RMatryoshkaTrainer. The ordinary training
entry point, loaders, optimizer, threshold updates, and checkpoint format
remain unchanged. W&B is disabled; metrics are saved locally as JSONL.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from omegaconf import OmegaConf
import torch

from spatial_sae.models.c2r import C2RMatryoshkaTrainer, C2RSettings
from spatial_sae.training.experiment import (
    PreparedTraining,
    _trainer_config,
    checkpoint_sha256,
    current_time,
    prepare_training,
    write_json_atomically,
)
from spatial_sae.training.sae_training import trainSAE
from spatial_sae.utils.utils import set_seed


def c2r_trainer_config(training: PreparedTraining, settings: C2RSettings) -> dict:
    """Keep every base trainer argument, replacing only the class and added loss."""
    return {
        **_trainer_config(training),
        "trainer": C2RMatryoshkaTrainer,
        "c2r": settings,
    }


def train_prepared(training: PreparedTraining, settings: C2RSettings) -> None:
    """Run all configured epochs through the existing trainSAE loop."""
    if training.total_steps - 1 <= training.cfg.sae_training.threshold_start_step:
        raise ValueError("Full training must extend beyond threshold_start_step")
    trainSAE(
        data=training.train_loader,
        trainer_configs=[c2r_trainer_config(training, settings)],
        steps=len(training.train_loader),
        metrics_path=training.output_dir / "metrics.jsonl",
        save_steps=None,
        save_dir=training.output_dir / "checkpoints",
        use_wandb=False,
        log_steps=training.cfg.logging.log_steps,
        wandb_project=training.cfg.wandb.project,
        wandb_entity=training.cfg.wandb.entity,
        val_data=training.val_loader,
        epochs=training.cfg.sae_training.num_epochs,
        dead_feature_threshold=training.cfg.sae_training.dead_feature_threshold,
        run_cfg=training.run_config,
        device=training.cfg.device,
    )


def verify_completion(training: PreparedTraining) -> dict:
    """Require every epoch, finite checkpoint tensors, and a learned threshold.

    Return completion evidence suitable for gating dependent evaluations.
    Failure leaves the run unapproved for inference-based evaluation.
    """
    checkpoint = training.output_dir / "checkpoints/trainer_0/ae.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Final checkpoint contains nonfinite tensors")
    threshold = float(state["threshold"].item())
    if threshold < 0:
        raise ValueError("Final checkpoint has no learned inference threshold")
    with (training.output_dir / "metrics.jsonl").open() as source:
        epoch_metrics = [
            record for line in source if "val_epoch/r2" in (record := json.loads(line))
        ]
    expected_epochs = list(range(1, int(training.cfg.sae_training.num_epochs) + 1))
    if [record["epoch"] for record in epoch_metrics] != expected_epochs:
        raise ValueError("Missing or duplicated epoch validation records")
    if epoch_metrics[-1]["step"] != training.total_steps - 1:
        raise ValueError("Training ended before the final optimizer step")
    return {
        "status": "completed",
        "completed_at": current_time(),
        "epochs": len(epoch_metrics),
        "optimizer_updates": training.total_steps,
        "inference_threshold": threshold,
        "checkpoint_sha256": checkpoint_sha256(checkpoint),
        "epoch_validation": epoch_metrics,
    }


def run(args: argparse.Namespace) -> None:
    """Create a fresh run, preserve its recipe, and train without pilot weights."""
    settings = C2RSettings(args.variant, args.weight)
    reference = args.reference_config.resolve(strict=True)
    cfg = OmegaConf.load(reference)
    if cfg.sae_training.num_epochs != 3:
        raise ValueError("This entry point requires a full three-epoch recipe")
    if "spatial_include_last_group" not in cfg.sae_training:
        cfg.sae_training.spatial_include_last_group = False
    cfg.wandb.use_wandb = False
    cfg.c2r = asdict(settings)
    cfg.experiment.id = args.output.name
    cfg.experiment.sweep_name = "c2r_seed42_full"
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / ".hydra").mkdir()
    OmegaConf.save(cfg, args.output / ".hydra/config.yaml", resolve=True)
    provenance = {
        "reference_config": str(reference),
        "reference_config_sha256": checkpoint_sha256(reference),
        "initialization": "scratch",
        "c2r": asdict(settings),
        "c2r_scope": "full_dictionary_once",
        "started_at": current_time(),
    }
    write_json_atomically(args.output / "provenance.json", provenance)
    status_path = args.output / "training_status.json"
    write_json_atomically(status_path, {"status": "running", **provenance})
    try:
        set_seed(cfg.seed)
        training = prepare_training(cfg, args.output)
        training.run_config["training_phase"] = "scratch"
        print(
            f"Full training: {training.total_steps} updates, three epochs", flush=True
        )
        train_prepared(training, settings)
        write_json_atomically(status_path, verify_completion(training))
    except Exception as error:
        write_json_atomically(status_path, {"status": "failed", "error": str(error)})
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse a saved recipe, an approved C2R coefficient, and a new destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_config", type=Path)
    parser.add_argument("--variant", choices=("ordinary", "local"), required=True)
    parser.add_argument("--weight", type=float, choices=(0.5, 1, 5, 10), required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
