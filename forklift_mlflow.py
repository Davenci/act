import os


def start_tracking(args, rank, world_size, sample_count):
    if os.environ.get("MLFLOW_ENABLE", "0") != "1" or rank != 0:
        return None
    import mlflow

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "pretrain-fm"))
    run = mlflow.start_run(run_name=os.environ.get("MLFLOW_RUN_NAME") or args.run_name or "act-forklift")
    mlflow.set_tag("project", "ACT forklift")
    mlflow.log_params({
        "architecture": "ACT-ResNet18-Transformer",
        "dataset": args.data,
        "episodes": args.episodes,
        "samples": sample_count,
        "gpus": world_size,
        "batch_per_gpu": args.batch_size,
        "global_batch": world_size * args.batch_size,
        "image_size": args.image_size,
        "horizon": 16,
        "output_dim": 7,
        "learning_rate": args.lr,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "loss": "SmoothL1",
        "amp": args.amp,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "decoded_cache": "rolling_cache",
        "cache_root": args.cache_root,
        "frames_per_shard": args.frames_per_shard,
        "rolling_window": args.rolling_window,
        "rolling_loaders": args.workers,
    })
    return run


def log_training_metrics(run, step, losses):
    if run is None or not losses:
        return
    import mlflow

    mlflow.log_metric("train/loss", sum(losses) / len(losses), step=step)


def finish_tracking(run, step, mean_loss, last_loss, checkpoint):
    if run is None:
        return
    import mlflow

    mlflow.log_metric("train/loss_mean", mean_loss, step=step)
    mlflow.log_metric("train/loss_last", last_loss, step=step)
    mlflow.log_metric("train/steps", step, step=step)
    mlflow.set_tag("checkpoint_path", str(checkpoint))
    mlflow.end_run()
