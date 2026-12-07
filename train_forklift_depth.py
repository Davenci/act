"""Train experiment C on prepared AGN depth, pallet mask and joint state."""
import argparse
import os
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

import forklift_depth_aug as aug
from forklift_model import ForkliftACT
from forklift_processed import ProcessedForklift


def augmentation():
    depth = [aug.RandomDepthRangeClipAug(0.01, 0.4, 4.2, 4.8, 1.0),
             aug.RandomDepthHoleAug(), aug.RandomDepthNoiseAug(0.1, 0.01, 0.01, 0.001, 0.3)]
    mask = aug.MaskAugPickOne([aug.MaskDilateOp(3, 1), aug.MaskErodeOp(3, 1),
                              aug.MaskOpeningOp(3, 1), aug.MaskClosingOp(3, 1), aug.MaskFrameDropOp(0.02)])
    return depth, mask


def compute_loss(model, batch, device, transforms):
    image, state, target = (value.to(device, non_blocking=True) for value in batch)
    depth, mask = image.split(1, dim=1)
    ops, mask_op = transforms
    for op in ops:
        depth = op(depth)
    prediction = model(torch.cat((depth, mask_op(mask)), dim=1), state)
    errors = torch.nn.functional.smooth_l1_loss(prediction.float(), target, reduction='none')
    return errors[..., [0, 1, 2, 3, 5, 6]].mean()


def train(args):
    # Bind one process to each device and split the same shuffled frame order across ranks.
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(device)
    distributed = int(os.environ.get('WORLD_SIZE', 1)) > 1
    if distributed:
        dist.init_process_group('nccl')
    rank = dist.get_rank() if distributed else 0
    torch.manual_seed(42 + rank)
    dataset = ProcessedForklift(args.data, args.cache)
    sampler = DistributedSampler(dataset, num_replicas=int(os.environ.get('WORLD_SIZE', 1)), rank=rank, seed=42)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    raw = ForkliftACT(input_channels=2).to(device)
    model = DistributedDataParallel(raw, device_ids=[device.index]) if distributed else raw
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    ops = augmentation()
    step = epoch = 0
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True)
        raw.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        step, epoch = saved['steps'], saved['epoch'] + 1
    # Train to the requested optimizer step, including across epoch boundaries.
    args.output.mkdir(parents=True, exist_ok=True)
    while step < args.steps:
        sampler.set_epoch(epoch)
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(model, batch, device, ops)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % 10 == 0:
                metric = loss.detach()
                if distributed:
                    dist.all_reduce(metric, op=dist.ReduceOp.AVG)
                if rank == 0:
                    print(f'epoch={epoch} step={step} loss={metric.item():.7f}', flush=True)
            if rank == 0 and (step % args.save_every == 0 or step == args.steps):
                temporary = args.output/'latest.pt.tmp'
                torch.save(dict(model=raw.state_dict(), optimizer=optimizer.state_dict(), steps=step,
                                epoch=epoch, experiment='act_depth_mask_state', input_channels=2), temporary)
                temporary.replace(args.output/'latest.pt')
            if step == args.steps:
                break
        epoch += 1
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    # Resolve the experiment split and optimizer budget before starting workers.
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/process/261126_train')
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--steps', type=int, default=1000000)
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=1e-5)
    train(parser.parse_args())
