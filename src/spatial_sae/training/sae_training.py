"""Train sparse autoencoders and persist their metrics and checkpoints.

Adapted from ``dictionary_learning.training``.
"""

from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from queue import Empty

import torch as t
import torch.multiprocessing as mp
from tqdm import tqdm
import wandb

from spatial_sae.evaluation.reconstruction import reconstruction_r2


ActivationBatch = dict[str, t.Tensor] | t.Tensor


@dataclass(frozen=True)
class EpochValidationConfig:
    """Runtime values needed for one full epoch-end validation pass."""

    epoch: int
    step: int
    device: str
    activation_dtype: t.dtype
    norm_factor: float | None
    activations_split_by_head: bool


def new_wandb_process(config, log_queue, entity, project) -> None:
    """Create a tagged W&B run and forward queued training metrics."""
    try:
        if config is None:
            raise ValueError("Error: W&B config is None! Check sweep setup.")

        wandb.init(
            entity=entity,
            project=project,
            config=config,
            name=config["wandb_name"],
            tags=config["wandb"]["tags"],
        )
        while True:
            try:
                log = log_queue.get(timeout=1)
                if log == "DONE":
                    break

                if "Feature Activation Scatter Plot" in log:
                    table = log["Feature Activation Scatter Plot"]
                    wandb.log(
                        {
                            "Feature Activation Scatter Plot": wandb.plot.scatter(
                                table,
                                x="Feature Index",
                                y="Activation Frequency",
                                title="Feature Activation Frequencies",
                            )
                        }
                    )
                    wandb.log(
                        {
                            "Feature Activation Strength Scatter Plot": (
                                wandb.plot.scatter(
                                    table,
                                    x="Feature Index",
                                    y="Activation Strength",
                                    title="Feature Activation Strengths",
                                )
                            )
                        }
                    )
                else:
                    wandb.log(log, step=log["step"])

            except Empty:
                continue
            except Exception as error:
                print(f"Error during WandB logging: {error}")
                break
    except Exception as error:
        print(f"Critical error in W&B process: {error}")
    wandb.finish()


def log_stats(
    trainers,
    step: int,
    act,
    activations_split_by_head: bool,
    transcoder: bool,
    log_queues: list | None = None,
    verbose: bool = False,
    dataset_type: str = "train",
):
    """Build and optionally enqueue scalar training metrics.

    Args:
        trainers: SAE trainers to evaluate.
        step: Global optimizer step.
        act: Batch passed to each trainer loss.
        activations_split_by_head: Whether to select one head per trainer.
        transcoder: Whether trainers are transcoders.
        log_queues: W&B multiprocessing queues.
        verbose: Whether to print a short metric summary.
        dataset_type: Metric prefix, such as "train" or "val".

    Returns:
        List of JSON-serializable metric dictionaries.

    Usage:
        logs = log_stats(trainers, step, batch, False, False, dataset_type="train")
    """
    logs = []
    with t.no_grad():
        for i, trainer in enumerate(trainers):
            log = {}
            batch = act
            if activations_split_by_head:  # x.shape: [batch, pos, n_heads, d_head]
                if isinstance(batch, dict):
                    batch = dict(batch)
                    batch["activation"] = batch["activation"][..., i, :]
                else:
                    batch = batch[..., i, :]
            loss_log = trainer.loss(batch, step=step, logging=True)
            x = loss_log.x
            x_hat = loss_log.x_hat
            f = loss_log.f
            losslog = loss_log.losses

            l0 = (f != 0).float().sum(dim=-1).mean().item()

            if not transcoder:
                total_variance = t.var(x, dim=0).sum()
                residual_variance = t.var(x - x_hat, dim=0).sum()
                frac_variance_explained = 1 - residual_variance / total_variance
                log[f"{dataset_type}/frac_variance_explained"] = (
                    frac_variance_explained.item()
                )
                if dataset_type.startswith("val"):
                    log[f"{dataset_type}/r2"] = reconstruction_r2(
                        x,
                        x_hat,
                    ).item()

            log.update(
                {
                    f"{dataset_type}/{k}": (
                        v.cpu().item() if isinstance(v, t.Tensor) else v
                    )
                    for k, v in losslog.items()
                }
            )
            log[f"{dataset_type}/l0"] = l0

            trainer_log = trainer.get_logging_parameters()
            for name, value in trainer_log.items():
                if isinstance(value, t.Tensor):
                    value = value.cpu().item()
                log[f"{dataset_type}/{name}"] = value

            log["step"] = step

            if verbose:
                print(f"Step {step} ({dataset_type}): L0 = {l0}")

            if log_queues:
                log_queues[i].put(log)
            logs.append(log)

    return logs


def prepare_validation_batch(
    raw_batch: ActivationBatch,
    config: EpochValidationConfig,
) -> ActivationBatch:
    """Move and optionally normalize one validation batch.

    Args:
        raw_batch: Tensor batch or dictionary containing ``activation`` and
            optional spatial-supervision tensors.
        config: Device, dtype, and normalization settings for validation.

    Returns:
        A prepared batch without modifying ``raw_batch``.

    Raises:
        TypeError: If the batch or its activation field is not a tensor.
    """
    if isinstance(raw_batch, dict):
        batch = dict(raw_batch)
        activation = batch.get("activation")
        if not isinstance(activation, t.Tensor):
            raise TypeError("Validation batch['activation'] must be a tensor")
        batch["activation"] = activation.to(
            config.device,
            dtype=config.activation_dtype,
            non_blocking=True,
        )
        for field in ("affinity", "patch_labels"):
            value = batch.get(field)
            if isinstance(value, t.Tensor):
                batch[field] = value.to(config.device, non_blocking=True)
        if config.norm_factor is not None:
            batch["activation"] = batch["activation"] / config.norm_factor
        return batch

    if not isinstance(raw_batch, t.Tensor):
        raise TypeError("Validation batch must be a tensor or dictionary")
    batch = raw_batch.to(
        config.device,
        dtype=config.activation_dtype,
        non_blocking=True,
    )
    if config.norm_factor is not None:
        batch = batch / config.norm_factor
    return batch


def mean_epoch_reconstruction_r2(
    trainers,
    validation_data,
    config: EpochValidationConfig,
) -> list[float]:
    """Average paper-style batch R-squared over a validation split.

    Args:
        trainers: SAE trainers evaluated on the same validation batches.
        validation_data: Re-iterable held-out activation batches.
        config: Epoch metadata and validation tensor settings.

    Returns:
        One equally batch-averaged R-squared value per trainer.

    Raises:
        ValueError: If there are no trainers or validation batches.
    """
    if not trainers:
        raise ValueError("Epoch validation requires at least one trainer")

    score_totals = [0.0] * len(trainers)
    batch_count = 0
    description = f"Epoch {config.epoch} full R-squared validation"
    for raw_batch in tqdm(validation_data, desc=description):
        batch = prepare_validation_batch(raw_batch, config)
        batch_logs = log_stats(
            trainers,
            config.step,
            batch,
            config.activations_split_by_head,
            False,
            dataset_type="val_epoch_batch",
        )
        for trainer_index, batch_log in enumerate(batch_logs):
            score_totals[trainer_index] += float(batch_log["val_epoch_batch/r2"])
        batch_count += 1

    if batch_count == 0:
        raise ValueError("Epoch validation loader produced no batches")
    return [total / batch_count for total in score_totals]


def write_metrics_jsonl(metrics_path: str | os.PathLike, logs: list[dict]) -> None:
    """Append scalar metric dictionaries to a JSON Lines file.

    Args:
        metrics_path: Destination metrics file. The parent directory must exist.
        logs: JSON-serializable metric dictionaries.

    Usage:
        write_metrics_jsonl("metrics.jsonl", [{"step": 1, "train/loss": 0.5}])
    """
    with open(metrics_path, "a", encoding="utf-8") as f:
        for log in logs:
            f.write(json.dumps(log, allow_nan=False) + "\n")


def get_norm_factor(data, steps: int) -> float:
    """Find a fixed factor that gives activations unit mean squared norm.

    This follows Section 3.1 of https://arxiv.org/pdf/2408.05147 and improves
    hyperparameter transfer between model layers.

    Args:
        data: Iterable of activation tensors or activation dictionaries.
        steps: Maximum number of batches used to estimate the norm.

    Returns:
        Square root of the average per-vector squared norm.
    """
    total_mean_squared_norm = 0
    count = 0

    for step, activation_batch in enumerate(
        tqdm(data, total=steps, desc="Calculating norm factor")
    ):
        if step > steps:
            break

        count += 1
        if isinstance(activation_batch, dict):
            activation_batch = activation_batch["activation"]

        activation_batch = activation_batch.reshape(
            -1,
            activation_batch.shape[-1],
        ).float()
        mean_squared_norm = t.mean(t.sum(activation_batch**2, dim=1))
        total_mean_squared_norm += mean_squared_norm

    average_mean_squared_norm = total_mean_squared_norm / count
    norm_factor = t.sqrt(average_mean_squared_norm).item()

    print(f"Average mean squared norm: {average_mean_squared_norm}")
    print(f"Norm factor: {norm_factor}")

    return norm_factor


def trainSAE(
    data,
    trainer_configs: list[dict],
    steps: int,
    metrics_path: str | os.PathLike,
    use_wandb: bool = False,
    wandb_entity: str = "",
    wandb_project: str = "",
    save_steps: list[int] | None = None,
    save_dir: str | None = None,
    log_steps: int | None = None,
    activations_split_by_head: bool = False,
    transcoder: bool = False,
    run_cfg: dict | None = None,
    normalize_activations: bool = False,
    verbose: bool = False,
    device: str = "cuda",
    autocast_dtype: t.dtype = t.float32,
    val_data=None,
    epochs=None,
    dead_feature_threshold=50_000_000,
) -> None:
    """Train SAEs using the configured trainer classes.

    Metrics are written as JSON Lines to ``metrics_path``. When activation
    normalization is enabled, saved autoencoder biases are restored to the
    original activation scale before checkpoints are written. ``val/r2`` is
    the existing rotating validation-batch diagnostic; ``val_epoch/r2`` is
    computed over the complete validation split after every epoch.

    Args:
        data: Iterable of training activation batches.
        trainer_configs: Trainer constructor configurations. Each dictionary
            must contain a ``trainer`` class.
        steps: Expected number of batches per epoch, used for progress bars.
        metrics_path: JSON Lines destination for training and validation logs.
        use_wandb: Whether to stream metrics to W&B processes.
        wandb_entity: W&B entity name.
        wandb_project: W&B project name.
        save_steps: Global steps at which checkpoints are written.
        save_dir: Root checkpoint directory.
        log_steps: Interval controlling metric collection.
        activations_split_by_head: Whether each trainer receives one head.
        transcoder: Whether trainers optimize transcoder outputs.
        run_cfg: Additional values included in each W&B configuration.
        normalize_activations: Whether to train on unit-norm-scaled activations.
        verbose: Whether to print metric summaries.
        device: Training device.
        autocast_dtype: Dtype used by CUDA autocast and activation batches.
        val_data: Iterable of validation activation batches.
        epochs: Number of complete passes over ``data``.
        dead_feature_threshold: Token interval used to identify dead features.

    Usage:
        ``trainSAE(data, configs, steps, "metrics.jsonl", epochs=1)``
    """

    run_cfg = {} if run_cfg is None else run_cfg

    open(metrics_path, "w", encoding="utf-8").close()

    device_type = "cuda" if "cuda" in device else "cpu"
    autocast_context = (
        nullcontext()
        if device_type == "cpu"
        else t.autocast(device_type=device_type, dtype=autocast_dtype)
    )

    trainers = []
    for config in trainer_configs:
        trainer_config = config.copy()
        if "wandb_name" in trainer_config:
            trainer_config["wandb_name"] = f"{trainer_config['wandb_name']}"
        trainer_class = trainer_config.pop("trainer")
        trainers.append(trainer_class(**trainer_config))

    wandb_processes = []
    log_queues = []

    if use_wandb:
        for trainer in trainers:
            log_queue = mp.Queue()
            log_queues.append(log_queue)
            wandb_config = trainer.config | run_cfg
            wandb_config = {
                key: value.cpu().item() if isinstance(value, t.Tensor) else value
                for key, value in wandb_config.items()
            }
            wandb_process = mp.Process(
                target=new_wandb_process,
                args=(wandb_config, log_queue, wandb_entity, wandb_project),
            )
            wandb_process.start()
            wandb_processes.append(wandb_process)
            print("group indices: ", trainer.ae.group_indices)

    if save_dir is not None:
        save_dirs = [
            os.path.join(save_dir, f"trainer_{i}") for i in range(len(trainer_configs))
        ]
        for trainer, trainer_dir in zip(trainers, save_dirs):
            os.makedirs(trainer_dir, exist_ok=True)
            config = {"trainer": trainer.config}
            try:
                config["buffer"] = data.config
            except AttributeError:
                pass
            with open(
                os.path.join(trainer_dir, "config.json"),
                "w",
                encoding="utf-8",
            ) as config_file:
                json.dump(config, config_file, indent=4)
    else:
        save_dirs = [None] * len(trainer_configs)

    norm_factor = None
    if normalize_activations:
        norm_factor = get_norm_factor(data, steps=100)

        for trainer in trainers:
            trainer.config["norm_factor"] = norm_factor
            trainer.ae.scale_biases(1.0)
            trainer.dead_feature_threshold = dead_feature_threshold

    val_iter = iter(val_data)
    feature_activation_counts = None
    activation_strengths_sum = None
    total_number_of_feature_activation_samples = 0
    step = -1
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        for act in tqdm(data, total=steps, desc=f"Training SAE epoch {epoch}"):
            step += 1
            if isinstance(act, dict):
                act["activation"] = act["activation"].to(
                    device_type, dtype=autocast_dtype, non_blocking=True
                )

                if "affinity" in act:
                    act["affinity"] = act["affinity"].to(device_type, non_blocking=True)
                if "patch_labels" in act:
                    act["patch_labels"] = act["patch_labels"].to(
                        device_type,
                        non_blocking=True,
                    )
            else:
                act = act.to(device_type, dtype=autocast_dtype, non_blocking=True)
            if step < 5:
                print("act[activation].shape: ", act["activation"].shape)
            if normalize_activations:
                if isinstance(act, dict):
                    act["activation"] /= norm_factor
                else:
                    act /= norm_factor

            if (step % log_steps) - 1 == 0:
                print("Logging at step ", step)
                train_logs = log_stats(
                    trainers,
                    step,
                    act,
                    activations_split_by_head,
                    transcoder,
                    log_queues=log_queues,
                    verbose=verbose,
                    dataset_type="train",
                )
                write_metrics_jsonl(metrics_path, train_logs)
                with t.no_grad():
                    try:
                        val_acts = next(val_iter)
                    except StopIteration:
                        val_iter = iter(val_data)
                        val_acts = next(val_iter)
                    val_acts = prepare_validation_batch(
                        val_acts,
                        EpochValidationConfig(
                            epoch=epoch,
                            step=step,
                            device=device_type,
                            activation_dtype=autocast_dtype,
                            norm_factor=norm_factor,
                            activations_split_by_head=activations_split_by_head,
                        ),
                    )

                val_logs = log_stats(
                    trainers,
                    step,
                    val_acts,
                    activations_split_by_head,
                    transcoder,
                    dataset_type="val",
                    log_queues=log_queues,
                    verbose=verbose,
                )
                write_metrics_jsonl(metrics_path, val_logs)
            if (use_wandb or verbose) and epoch == epochs:
                with t.no_grad():
                    loss_log = trainers[0].loss(act, step=step, logging=True)
                    f = loss_log.f
                    activated_features = (f != 0).float().sum(dim=0).cpu()
                    activation_strengths = f.sum(dim=0).cpu()
                    number_of_samples = len(f)
                    total_number_of_feature_activation_samples += number_of_samples
                    if feature_activation_counts is None:
                        feature_activation_counts = t.zeros_like(activated_features)
                        activation_strengths_sum = t.zeros_like(activated_features)
                    feature_activation_counts += activated_features
                    activation_strengths_sum += activation_strengths

            if save_steps is not None and step in save_steps:
                for trainer_dir, trainer in zip(save_dirs, trainers):
                    if trainer_dir is not None:
                        if normalize_activations:
                            trainer.ae.scale_biases(norm_factor)

                        checkpoint_dir = os.path.join(
                            trainer_dir,
                            "checkpoints",
                        )
                        os.makedirs(checkpoint_dir, exist_ok=True)

                        checkpoint = {
                            key: value.cpu()
                            for key, value in trainer.ae.state_dict().items()
                        }
                        t.save(
                            checkpoint,
                            os.path.join(checkpoint_dir, f"ae_{step}.pt"),
                        )

                        if normalize_activations:
                            trainer.ae.scale_biases(1 / norm_factor)

            for trainer in trainers:
                with autocast_context:
                    trainer.update(step, act)

        if not transcoder:
            validation_config = EpochValidationConfig(
                epoch=epoch,
                step=step,
                device=device_type,
                activation_dtype=autocast_dtype,
                norm_factor=norm_factor,
                activations_split_by_head=activations_split_by_head,
            )
            epoch_scores = mean_epoch_reconstruction_r2(
                trainers,
                val_data,
                validation_config,
            )
            epoch_logs = [
                {
                    "val_epoch/r2": score,
                    "epoch": epoch,
                    "step": step,
                }
                for score in epoch_scores
            ]
            write_metrics_jsonl(metrics_path, epoch_logs)
            for log_queue, epoch_log in zip(log_queues, epoch_logs):
                log_queue.put(epoch_log)

    if use_wandb and log_queues:
        log_feature_activation_scatter_plot(
            feature_activation_counts,
            activation_strengths_sum,
            total_number_of_feature_activation_samples,
            log_queue=log_queues[0],
        )

    for trainer_dir, trainer in zip(save_dirs, trainers):
        if normalize_activations:
            trainer.ae.scale_biases(norm_factor)
        if trainer_dir is not None:
            final = {key: value.cpu() for key, value in trainer.ae.state_dict().items()}
            t.save(final, os.path.join(trainer_dir, "ae.pt"))

    if use_wandb:
        for queue in log_queues:
            queue.put("DONE")
        for process in wandb_processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(
                    f"WandB logging process exited with code {process.exitcode}"
                )


def log_feature_activation_scatter_plot(
    feature_activation_counts,
    activation_strengths,
    total_samples,
    log_queue,
) -> None:
    """Send per-feature activation frequencies and strengths to W&B.

    Args:
        feature_activation_counts: Number of nonzero activations per feature.
        activation_strengths: Summed activation magnitude per feature.
        total_samples: Number of activation vectors observed.
        log_queue: Queue consumed by the W&B logging process.
    """
    if feature_activation_counts is None:
        print("No activation data collected!")
        return

    activation_frequencies = feature_activation_counts / total_samples
    activation_strengths = activation_strengths / feature_activation_counts

    print("sum of activation frequencies: ", activation_frequencies.sum())
    print("mean activation frequency: ", activation_frequencies.mean())
    print("mean activation strengths: ", activation_strengths.mean())
    activation_frequencies_np = activation_frequencies.cpu().numpy()
    activation_strengths_np = activation_strengths.cpu().numpy()

    table = wandb.Table(
        columns=[
            "Feature Index",
            "Activation Frequency",
            "Activation Strength",
        ]
    )
    for index, (frequency, strength) in enumerate(
        zip(activation_frequencies_np, activation_strengths_np)
    ):
        table.add_data(index, frequency, strength)

    log_queue.put({"Feature Activation Scatter Plot": table})
