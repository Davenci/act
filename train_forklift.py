import argparse
import json
import os
import random
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "detr"))
sys.path.insert(0, str(PROJECT_ROOT / "rolling_cache"))

import detr.models.backbone as backbone_module
from detr.models.backbone import build_backbone
from detr.models.detr_vae import build_transformer
from forklift_cache import (
    ForkliftSampleSource,
    create_sample_cache,
    pass_sample_through,
    tensorize_sample,
)
from forklift_mlflow import finish_tracking, log_training_metrics, start_tracking
from rolling_cache import RollingShardedDataset

DATA_ROOT = Path("/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/origin/train")
CACHE_ROOT = Path("/mnt/data/usr/yuanyh/cache/act_forklift_decoded")
OUTPUT_ROOT = Path(__file__).parent / "outputs" / "act_forklift"
HORIZON = 16
OUTPUT_DIM = 7


class ForkliftACT(nn.Module):
    def __init__(self, hidden_dim=256, dim_feedforward=2048):
        super().__init__()
        args = SimpleNamespace(
            hidden_dim=hidden_dim, lr_backbone=1e-5, masks=False,
            dilation=False, position_embedding="sine", backbone="resnet18",
            enc_layers=4, dec_layers=7, nheads=8,
            dim_feedforward=dim_feedforward, dropout=0.1, pre_norm=False,
        )
        backbone_module.is_main_process = lambda: False
        self.backbone = build_backbone(args)
        self.input_proj = nn.Conv2d(self.backbone.num_channels, hidden_dim, 1)
        self.transformer = build_transformer(args)
        self.query_embed = nn.Embedding(HORIZON, hidden_dim)
        self.context = nn.Parameter(torch.zeros(2, hidden_dim))
        self.context_pos = nn.Embedding(2, hidden_dim)
        self.action_head = nn.Linear(hidden_dim, OUTPUT_DIM)

    def forward(self, image):
        features, positions = self.backbone(image)
        source = self.input_proj(features[0])
        context = self.context.unsqueeze(0).expand(image.shape[0], -1, -1)
        latent, proprio = context.unbind(1)
        hidden = self.transformer(
            source, None, self.query_embed.weight, positions[0], latent,
            proprio, self.context_pos.weight,
        )[0]
        return self.action_head(hidden)


def create_data_loader(args, source, target_mean, target_std):
    cache = create_sample_cache(source, args)
    cache_cfg = SimpleNamespace(
        rolling_num_loaders=args.workers,
        rolling_window_size=args.rolling_window,
        wait_timeout_s=7200.0,
        cache_ready_timeout_s=args.cache_ready_timeout,
    )
    processor = partial(
        tensorize_sample,
        target_mean=target_mean,
        target_std=target_std,
    )
    dataset = RollingShardedDataset(
        source,
        cache,
        processor,
        step_to_processor_inputs=pass_sample_through,
        decoded_cache_cfg=cache_cfg,
        batch_size=args.batch_size,
        seed=args.seed,
        shm_root=args.shm_root,
        namespace=args.run_name,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=2 if args.workers > 0 else None,
        drop_last=True,
    )
    return dataset, loader


def resolve_target_statistics(source, resume_state, rank, distributed, device):
    statistics = torch.zeros((2, OUTPUT_DIM), dtype=torch.float32, device=device)
    if rank == 0:
        if resume_state and "target_mean" in resume_state and "target_std" in resume_state:
            statistics[0] = torch.as_tensor(resume_state["target_mean"], device=device)
            statistics[1] = torch.as_tensor(resume_state["target_std"], device=device)
        else:
            mean, std = source.compute_target_statistics()
            statistics[0] = torch.as_tensor(mean, device=device)
            statistics[1] = torch.as_tensor(std, device=device)
    if distributed:
        torch.distributed.broadcast(statistics, src=0)
    return statistics[0].cpu().numpy(), statistics[1].cpu().numpy()


def save_checkpoint(path, model, optimizer, scaler, target_mean, target_std, steps, epoch, args):
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    checkpoint = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "target_mean": target_mean,
        "target_std": target_std,
        "horizon": HORIZON,
        "output_dim": OUTPUT_DIM,
        "image_size": args.image_size,
        "steps": steps,
        "epoch": epoch,
    }
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def train(args):
    if args.save_every < 1 or args.workers < 1:
        raise ValueError("--save-every and --workers must be positive")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(
            backend="nccl", device_id=torch.device("cuda", local_rank)
        )
        device = torch.device("cuda", local_rank)
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        device, rank, world_size = torch.device("cuda"), 0, 1

    random.seed(args.seed + rank)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cudnn.benchmark = True

    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
    source = ForkliftSampleSource(args.data, args.episodes, args.image_size)
    target_mean, target_std = resolve_target_statistics(
        source, resume_state, rank, distributed, device
    )
    dataset, loader = create_data_loader(args, source, target_mean, target_std)

    model = ForkliftACT(args.hidden_dim, args.dim_feedforward).to(device)
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
    if distributed:
        model = DistributedDataParallel(
            model, device_ids=[device.index], output_device=device.index,
            find_unused_parameters=False,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    if resume_state is not None:
        if "optimizer" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer"])
        if "scaler" in resume_state:
            scaler.load_state_dict(resume_state["scaler"])

    output_root = Path(args.output)
    if rank == 0:
        output_root.mkdir(parents=True, exist_ok=True)
    if distributed:
        torch.distributed.barrier()

    mlflow_run = start_tracking(args, rank, world_size, source.num_steps)
    steps = int(resume_state.get("steps", 0)) if resume_state else 0
    start_epoch = int(resume_state.get("epoch", 0)) if resume_state else 0
    if args.max_steps and steps >= args.max_steps:
        raise ValueError(f"resume checkpoint has {steps} steps, target is {args.max_steps}")
    losses = []
    epoch = start_epoch
    model.train()
    while (args.max_steps > 0 and steps < args.max_steps) or (
        args.max_steps == 0 and epoch < args.epochs
    ):
        dataset.set_epoch(epoch)
        for batch in loader:
            if args.max_steps > 0 and steps >= args.max_steps:
                break
            image = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                prediction = model(image)
                loss = torch.nn.functional.smooth_l1_loss(prediction, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            steps += 1
            metric_loss = loss.detach().clone()
            if distributed:
                torch.distributed.all_reduce(metric_loss, op=torch.distributed.ReduceOp.SUM)
                metric_loss /= world_size
            losses.append(float(metric_loss))
            if rank == 0:
                print(f"epoch={epoch} step={steps} loss={losses[-1]:.6f}", flush=True)
                if steps % args.log_every == 0 or steps == args.max_steps:
                    log_training_metrics(mlflow_run, steps, losses[-args.log_every:])
                if steps % args.save_every == 0:
                    save_checkpoint(
                        output_root / "latest.pt", model, optimizer, scaler,
                        target_mean, target_std, steps, epoch, args,
                    )
        epoch += 1

    if distributed:
        torch.distributed.barrier()
    checkpoint = output_root / "checkpoint.pt"
    if rank == 0:
        save_checkpoint(
            checkpoint, model, optimizer, scaler, target_mean, target_std,
            steps, epoch, args,
        )
        save_checkpoint(
            output_root / "latest.pt", model, optimizer, scaler,
            target_mean, target_std, steps, epoch, args,
        )
        raw_model = model.module if distributed else model
        raw_model.eval()
        with torch.no_grad():
            shape = list(raw_model(torch.zeros(
                1, 3, args.image_size, args.image_size, device=device
            )).shape)
        finish_tracking(
            mlflow_run, steps, float(np.mean(losses)), losses[-1], checkpoint
        )
        print(json.dumps({
            "checkpoint": str(checkpoint),
            "steps": steps,
            "samples": source.num_steps,
            "mean_loss_since_resume": float(np.mean(losses)),
            "last_loss": losses[-1],
            "output_shape": shape,
            "world_size": world_size,
        }, indent=2), flush=True)
    if loader._iterator is not None:
        loader._iterator._shutdown_workers()
    dataset.close()
    if distributed:
        torch.distributed.destroy_process_group()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_ROOT))
    parser.add_argument("--cache-root", default=str(CACHE_ROOT))
    parser.add_argument("--output", default=str(OUTPUT_ROOT))
    parser.add_argument("--episodes", type=int, default=3487)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dim-feedforward", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--frames-per-shard", type=int, default=32768)
    parser.add_argument("--cache-build-workers", type=int, default=8)
    parser.add_argument("--rolling-window", type=int, default=512)
    parser.add_argument("--cache-ready-timeout", type=float, default=43200)
    parser.add_argument("--shm-root", default="/dev/shm/act_forklift")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
