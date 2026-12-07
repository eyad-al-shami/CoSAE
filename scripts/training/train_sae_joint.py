"""Hydra entry point for ordered CC3M and MSeg SAE training."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from spatial_sae.training.experiment import run_joint_training_with_status


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    """Run joint training in the Hydra output directory."""
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    run_joint_training_with_status(cfg, output_dir)


if __name__ == "__main__":
    main()
