import os
import math
import argparse
import yaml
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from utils.misc import set_seed, count_parameters, compute_metrics, TopKCheckpointManager
from utils.registry import DATASETS
from data.augmentations import build_transforms
import data.dataset  # noqa: F401
from models.detector import build_detector


def build_scheduler(optimizer, sched_cfg: dict, max_steps: int, base_lr: float):
    """Build step-based LR scheduler with optional linear warmup."""
    sched_type = sched_cfg.get("type", "CosineAnnealingLR")
    min_lr = float(sched_cfg.get("min_lr", 0.0))
    warmup_steps = int(sched_cfg.get("warmup_steps", 0) or 0)
    if warmup_steps <= 0 and sched_cfg.get("warmup_ratio"):
        warmup_steps = int(round(max_steps * float(sched_cfg["warmup_ratio"])))
    warmup_steps = min(max(0, warmup_steps), max_steps)
    warmup_start_factor = float(sched_cfg.get("warmup_start_factor", 0.01))
    min_lr_ratio = min_lr / base_lr if base_lr > 0 else 0.0

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return warmup_start_factor + (1.0 - warmup_start_factor) * (current_step / warmup_steps)
        if sched_type == "ConstantLR":
            return 1.0
        if sched_type == "CosineAnnealingLR":
            progress = min(1.0, (current_step - warmup_steps) / max(1, max_steps - warmup_steps))
            return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"Unsupported scheduler type: {sched_type}. Use 'CosineAnnealingLR' or 'ConstantLR'.")

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return scheduler, warmup_steps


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
    for batch in val_loader:
        if isinstance(batch, dict):
            # Support evaluating on PairedAIGCDataset as well
            real_imgs = batch["real_img"].to(device, non_blocking=True)
            fake_imgs = batch["fake_img"].to(device, non_blocking=True)
            real_scores = torch.sigmoid(model(real_imgs)).cpu().numpy()
            fake_scores = torch.sigmoid(model(fake_imgs)).cpu().numpy()
            all_scores.extend(real_scores.tolist())
            all_labels.extend([0] * len(real_scores))
            all_scores.extend(fake_scores.tolist())
            all_labels.extend([1] * len(fake_scores))
        else:
            imgs, labels, _ = batch
            imgs = imgs.to(device, non_blocking=True)
            scores = torch.sigmoid(model(imgs)).cpu().numpy()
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

    # Detect whether train/val datasets are paired
    train_is_paired = cfg["data"]["train_dataset"]["type"] == "PairedAIGCDataset"
    val_is_paired = cfg["data"]["val_dataset"]["type"] == "PairedAIGCDataset"

    train_tf = build_transforms(cfg, is_train=True, paired=train_is_paired)
    val_tf = build_transforms(cfg, is_train=False, paired=val_is_paired)

    train_ds_kwargs = {"transform": train_tf, "is_train": True} if train_is_paired else {"transform": train_tf}
    val_ds_kwargs = {"transform": val_tf, "is_train": False} if val_is_paired else {"transform": val_tf}
    train_ds = DATASETS.build(cfg["data"]["train_dataset"], **train_ds_kwargs)
    val_ds = DATASETS.build(cfg["data"]["val_dataset"], **val_ds_kwargs)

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
    model = build_detector(cfg["model"]).to(device)
    if rank == 0:
        total_p, train_p = count_parameters(model)
        print(
            f"Model={cfg['model'].get('type', 'AIGCDetector')} | Paired={train_is_paired} | "
            f"Params: Total={total_p/1e6:.2f}M | Trainable={train_p/1e6:.2f}M ({100*train_p/total_p:.2f}%)"
        )

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    # Optimizer & Scheduler
    max_steps = cfg["train"]["max_steps"]
    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise RuntimeError(
            f"train_loader has 0 batches (len(train_ds)={len(train_ds)}, batch_size={cfg['data']['batch_size']})."
        )

    opt_cfg = cfg["train"]["optimizer"]
    optimizer = getattr(torch.optim, opt_cfg["type"])(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=opt_cfg["lr"],
        weight_decay=opt_cfg.get("weight_decay", 0.0),
    )
    sched_cfg = cfg["train"].get("scheduler", {"type": "CosineAnnealingLR", "min_lr": 1.0e-6})
    scheduler, warmup_steps = build_scheduler(optimizer, sched_cfg, max_steps, float(opt_cfg["lr"]))

    use_amp = bool(cfg["train"].get("use_amp", True)) and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    if rank == 0:
        print(
            f"Dataset: train={len(train_ds)} | steps_per_epoch={steps_per_epoch} | "
            f"est_epochs={max_steps / steps_per_epoch:.2f} | "
            f"Scheduler={sched_cfg.get('type', 'CosineAnnealingLR')} "
            f"(warmup_steps={warmup_steps}, lr={opt_cfg['lr']:.2e} -> min_lr={sched_cfg.get('min_lr', 0.0):.2e})"
        )

    ckpt_manager = (
        TopKCheckpointManager(
            cfg["output_dir"],
            top_k=cfg["train"]["top_k_save"],
            metric_name=cfg["train"]["monitor_metric"],
        )
        if rank == 0
        else None
    )

    tb_cfg = cfg["train"].get("tensorboard", {})
    writer = None
    if rank == 0 and tb_cfg.get("enable", False):
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_log_dir = tb_cfg.get("log_dir") or os.path.join(cfg["output_dir"], "tensorboard")
            os.makedirs(tb_log_dir, exist_ok=True)
            writer = SummaryWriter(log_dir=tb_log_dir)
            print(f"[TensorBoard] Logging to: {tb_log_dir}")
        except ImportError:
            print("[TensorBoard] Warning: `tensorboard` is not installed. Continuing without TensorBoard logging.")

    # Step-based training loop with Epoch tracking
    step = 0
    epoch = 0
    raw_model = model.module if is_ddp else model
    model.train()

    while step < max_steps:
        if is_ddp:
            train_sampler.set_epoch(epoch)
        epoch += 1
        epoch_loss_sum = 0.0
        epoch_steps_run = 0

        for epoch_step, batch in enumerate(train_loader, start=1):
            step += 1
            optimizer.zero_grad()

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if train_is_paired:
                    real_imgs = batch["real_img"].to(device, non_blocking=True)
                    fake_imgs = batch["fake_img"].to(device, non_blocking=True)
                    if hasattr(raw_model, "compute_pair_loss"):
                        # Run via DDP wrapper forward_pair if needed for gradient sync
                        if is_ddp:
                            bsz = real_imgs.size(0)
                            both = torch.cat([real_imgs, fake_imgs], dim=0)
                            logits, feats = model(both, return_feat=True)
                            logit_real, logit_fake = logits[:bsz], logits[bsz:]
                            feat_real, feat_fake = feats[:bsz], feats[bsz:]
                            zeros = torch.zeros_like(logit_real)
                            ones = torch.ones_like(logit_fake)
                            loss_bce = 0.5 * (raw_model.bce(logit_real, zeros) + raw_model.bce(logit_fake, ones))
                            loss_rank = torch.relu(raw_model.rank_margin - (logit_fake - logit_real)).mean()
                            cos_sim = torch.nn.functional.cosine_similarity(feat_real, feat_fake, dim=-1)
                            loss_feat = torch.relu(cos_sim - raw_model.feat_margin).mean()
                            loss = (
                                raw_model.bce_weight * loss_bce
                                + raw_model.rank_weight * loss_rank
                                + raw_model.feat_weight * loss_feat
                            )
                            loss_details = {"bce": loss_bce.item(), "rank": loss_rank.item(), "feat": loss_feat.item()}
                        else:
                            loss, loss_details = raw_model.compute_pair_loss(real_imgs, fake_imgs)
                    else:
                        # Fallback if paired dataset is used with standard AIGCDetector
                        both = torch.cat([real_imgs, fake_imgs], dim=0)
                        labels = torch.cat([
                            torch.zeros(real_imgs.size(0), device=device),
                            torch.ones(fake_imgs.size(0), device=device),
                        ])
                        logits = model(both)
                        loss = raw_model.bce(logits, labels)
                        loss_details = {"bce": loss.item()}
                else:
                    imgs, labels, _ = batch
                    imgs = imgs.to(device, non_blocking=True)
                    labels = labels.float().to(device, non_blocking=True)
                    logits = model(imgs)
                    loss = raw_model.bce(logits, labels)
                    loss_details = {"bce": loss.item()}

            scale_before = scaler.get_scale() if use_amp else None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # Only step lr_scheduler when optimizer.step() was not skipped due to AMP grad overflow
            if not use_amp or scaler.get_scale() >= scale_before:
                scheduler.step()

            loss_val = loss.item()
            epoch_loss_sum += loss_val
            epoch_steps_run += 1

            if rank == 0 and step % cfg["train"]["log_interval"] == 0:
                lr = optimizer.param_groups[0]["lr"]
                detail_str = " | ".join(f"{k}: {v:.4f}" for k, v in loss_details.items())
                print(
                    f"[Epoch {epoch} ({epoch_step}/{steps_per_epoch}) | Step {step}/{max_steps}] "
                    f"Loss: {loss_val:.4f} ({detail_str}) | LR: {lr:.2e}"
                )
                if writer is not None:
                    writer.add_scalar("train/loss", loss_val, step)
                    writer.add_scalar("train/lr", lr, step)
                    writer.add_scalar("train/epoch", step / steps_per_epoch, step)
                    for k, v in loss_details.items():
                        writer.add_scalar(f"train/{k}", v, step)

            if step % cfg["train"]["eval_interval"] == 0 or step == max_steps:
                if rank == 0:
                    metrics = evaluate(raw_model, val_loader, device)
                    monitor_val = metrics[cfg["train"]["monitor_metric"]]
                    print(f"--- Eval @ Epoch {epoch} (Step {step}): {metrics} ---")
                    if writer is not None:
                        for k, v in metrics.items():
                            writer.add_scalar(f"val/{k}", v, step)
                    ckpt_manager.update(raw_model.state_dict(), step, monitor_val)
                if is_ddp:
                    dist.barrier()

            if step >= max_steps:
                break

        if rank == 0 and epoch_steps_run > 0:
            avg_epoch_loss = epoch_loss_sum / epoch_steps_run
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"=== Epoch {epoch} finished @ Step {step}/{max_steps} "
                f"| Avg Loss: {avg_epoch_loss:.4f} | LR: {lr:.2e} ==="
            )
            if writer is not None:
                writer.add_scalar("epoch/avg_loss", avg_epoch_loss, epoch)

    if writer is not None:
        writer.close()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
