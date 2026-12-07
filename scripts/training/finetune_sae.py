"""Hydra entry point for fine-tuning an existing Matryoshka SAE."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from spatial_sae.training.experiment import run_finetuning_with_status


@hydra.main(
    version_base=None,
    config_path="../../config",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    """Fine-tune the configured source run into a new Hydra output directory."""
    source_run_dir = OmegaConf.select(cfg, "finetuning.source_run_dir")
    if not source_run_dir:
        raise ValueError("finetuning.source_run_dir is required")

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    run_finetuning_with_status(cfg, output_dir, Path(source_run_dir))


if __name__ == "__main__":
    main()
