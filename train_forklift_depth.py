"""Train experiment C on prepared AGN depth, pallet mask and joint state."""
import argparse
import os
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from forklift_depth_records import DepthRun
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
        dist.init_process_group(args.backend)
    rank = dist.get_rank() if distributed else 0
    torch.manual_seed(42 + rank)
    dataset = ProcessedForklift(args.data, args.cache)
    records = DepthRun(args, dataset) if rank == 0 else None
    from forklift_depth_rolling import rolling_loader
    if args.limit_frames:
        raise ValueError('Rolling mode uses the complete training split; limit optimizer steps instead')
    sampler, loader = rolling_loader(args, dataset)
    raw = ForkliftACT(input_channels=2).to(device)
    if rank == 0:
        records.record('config/model.json', records.model_config(raw))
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
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            saving = step % args.save_every == 0 or step == args.steps
            if step == 1 or step % 10 == 0 or saving:
                metric = loss.detach()
                if distributed:
                    dist.all_reduce(metric)
                    metric.div_(dist.get_world_size())
                if rank == 0:
                    records.metrics(step, {'train/loss': metric.item(), 'train/lr': optimizer.param_groups[0]['lr'],
                                           'train/grad_norm': grad_norm.item()})
                    print(f'epoch={epoch} step={step} loss={metric.item():.7f}', flush=True)
            if rank == 0 and saving:
                path = args.output/f'step_{step:09d}.pt'
                if path.exists():
                    raise FileExistsError(path)
                temporary = args.output/'latest.pt.tmp'
                torch.save(dict(model=raw.state_dict(), optimizer=optimizer.state_dict(), steps=step,
                                epoch=epoch, experiment='act_depth_mask_state', input_channels=2), temporary)
                temporary.replace(path)
                temporary.symlink_to(path.name)
                temporary.replace(args.output/'latest.pt')
                records.checkpoint(path, step, metric.item())
            if step == args.steps:
                break
        epoch += 1
    if loader._iterator is not None:
        loader._iterator._shutdown_workers()
    sampler.close()
    if rank == 0:
        records.finish(step)
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    # Resolve the experiment split and optimizer budget before starting workers.
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='/mnt/data/EIC01/agn/public_data/issac_sim/26-11-26/process/261126_train')
    parser.add_argument('--backend', choices=['nccl', 'gloo'], default='nccl')
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--limit-frames', type=int, help='use only the first N training rows for smoke tests')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--steps', type=int, default=1000000)
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--lr', type=float, default=1e-5)
    train(parser.parse_args())
