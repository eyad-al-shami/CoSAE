"""Hydra entry point for training a newly initialized spatial SAE."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from spatial_sae.training.experiment import (
    run_scratch_training,
    run_scratch_training_with_status,
    validate_scratch_threshold_schedule,
)


__all__ = [
    "run_training",
    "run_training_with_status",
    "validate_scratch_threshold_schedule",
]


# Preserve the established Python API used by tests and small local scripts.
run_training = run_scratch_training
run_training_with_status = run_scratch_training_with_status


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    """Run scratch training in the Hydra output directory."""
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    run_scratch_training_with_status(cfg, output_dir)


if __name__ == "__main__":
    main()
