import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from utils.misc import set_seed, count_parameters, compute_metrics, TopKCheckpointManager
from utils.registry import DATASETS
from data.augmentations import build_transforms
import data.dataset  # noqa: F401
from models.detector import AIGCDetector


def setup_ddp():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, local_rank, dist.get_rank(), dist.get_world_size()
    return False, 0, 0, 1


@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()
    all_labels, all_scores = [], []
    for imgs, labels, _ in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.numpy().tolist())
    model.train()
    return compute_metrics(all_labels, all_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    is_ddp, local_rank, rank, world_size = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"] + rank)

    # Datasets & DataLoaders
    train_tf = build_transforms(cfg, is_train=True)
    val_tf = build_transforms(cfg, is_train=False)
    train_ds = DATASETS.build(cfg["data"]["train_dataset"], transform=train_tf)
    val_ds = DATASETS.build(cfg["data"]["val_dataset"], transform=val_tf)

    train_sampler = DistributedSampler(train_ds, shuffle=True) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )

    # Model
    model = AIGCDetector(cfg["model"]).to(device)
    if rank == 0:
        total_p, train_p = count_parameters(model)
        print(f"Parameters: Total={total_p/1e6:.2f}M | Trainable={train_p/1e6:.2f}M ({100*train_p/total_p:.2f}%)")

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    # Optimizer & Scheduler
    opt_cfg = cfg["train"]["optimizer"]
    optimizer = getattr(torch.optim, opt_cfg["type"])(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=opt_cfg["lr"],
        weight_decay=opt_cfg.get("weight_decay", 0.0),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["train"]["max_steps"],
        eta_min=cfg["train"]["scheduler"]["min_lr"],
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"].get("use_amp", True))

    ckpt_manager = (
        TopKCheckpointManager(
            cfg["output_dir"],
            top_k=cfg["train"]["top_k_save"],
            metric_name=cfg["train"]["monitor_metric"],
        )
        if rank == 0
        else None
    )

    # Step-based training loop
    step = 0
    epoch = 0
    max_steps = cfg["train"]["max_steps"]
    model.train()

    while step < max_steps:
        if is_ddp:
            train_sampler.set_epoch(epoch)
        epoch += 1

        for imgs, labels, _ in train_loader:
            step += 1
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.float().to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=cfg["train"].get("use_amp", True)):
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if rank == 0 and step % cfg["train"]["log_interval"] == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(f"[Step {step}/{max_steps}] Loss: {loss.item():.4f} | LR: {lr:.2e}")

            if step % cfg["train"]["eval_interval"] == 0 or step == max_steps:
                if rank == 0:
                    raw_model = model.module if is_ddp else model
                    metrics = evaluate(raw_model, val_loader, device)
                    monitor_val = metrics[cfg["train"]["monitor_metric"]]
                    print(f"--- Eval @ Step {step}: {metrics} ---")
                    ckpt_manager.update(raw_model.state_dict(), step, monitor_val)
                if is_ddp:
                    dist.barrier()

            if step >= max_steps:
                break

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
