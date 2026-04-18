"""Train the lightweight PRISM-based DenseSeg segmentation model."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections.abc import Mapping
from copy import deepcopy

import torch
from torch import amp
import torch.nn as nn
from torch.optim import AdamW

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from data.loader_seg import SegmentationAugmenter, build_seg_train_loader, build_seg_val_loader
from evaluate_seg import run_seg_evaluation
from model.dense_segmentor import DenseSeg, SEG_VARIANTS
from model.seg_loss import DenseSegLoss
from utils.runtime import (
    coalesce,
    load_yaml_config,
    normalize_class_names,
    parse_int_tuple,
    require_existing_paths,
    resolve_detection_paths,
)


DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "configs", "dense_seg.yaml"
)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def config_section(config, key):
    value = config.get(key, {})
    return dict(value) if isinstance(value, Mapping) else {}


def build_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if parameter.ndim <= 1 or name.endswith(".bias") else decay).append(parameter)
    return [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# ---------------------------------------------------------------------------
# LR scheduler
# ---------------------------------------------------------------------------

class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer,
        total_epochs: int,
        warmup_epochs: int = 5,
        min_lr_ratio: float = 0.05,
        last_epoch: int = 0,
    ) -> None:
        self.optimizer      = optimizer
        self.total_epochs   = max(int(total_epochs), 1)
        self.warmup_epochs  = max(int(warmup_epochs), 0)
        self.min_lr_ratio   = float(min_lr_ratio)
        self.base_lrs       = [g["lr"] for g in optimizer.param_groups]
        self.min_lrs        = [lr * self.min_lr_ratio for lr in self.base_lrs]
        self.last_epoch     = int(last_epoch)
        self._set(self._compute(self.last_epoch))

    def _compute(self, epoch: int) -> list[float]:
        epoch = max(epoch, 0)
        out = []
        for base_lr, min_lr in zip(self.base_lrs, self.min_lrs):
            if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
                out.append(base_lr * (epoch + 1) / self.warmup_epochs)
                continue
            if self.total_epochs <= self.warmup_epochs:
                out.append(base_lr)
                continue
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1
            )
            progress = min(max(progress, 0.0), 1.0)
            cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
            out.append(min_lr + (base_lr - min_lr) * cosine)
        return out

    def _set(self, lrs: list[float]) -> None:
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr

    def step(self) -> None:
        self.last_epoch += 1
        self._set(self._compute(self.last_epoch))

    def get_last_lr(self) -> list[float]:
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {
            "total_epochs": self.total_epochs,
            "warmup_epochs": self.warmup_epochs,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lrs": self.base_lrs,
            "min_lrs": self.min_lrs,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state: dict) -> None:
        for key in ("total_epochs", "warmup_epochs", "min_lr_ratio",
                    "base_lrs", "min_lrs", "last_epoch"):
            if key in state:
                setattr(self, key, type(getattr(self, key))(state[key]))
        self._set(self._compute(self.last_epoch))


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9998) -> None:
        self.decay = float(decay)
        self.ema   = deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model_state = model.state_dict()
        for key, ema_val in self.ema.state_dict().items():
            src = model_state[key].detach()
            if ema_val.dtype.is_floating_point:
                ema_val.mul_(self.decay).add_(src, alpha=1.0 - self.decay)
            else:
                ema_val.copy_(src)

    def state_dict(self):
        return self.ema.state_dict()

    def load_state_dict(self, state):
        self.ema.load_state_dict(state)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train DenseSeg segmentation model")
    parser.add_argument("--config",          type=str,   default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset_root",    type=str,   default=None)
    parser.add_argument("--data_config",     type=str,   default=None)
    parser.add_argument("--train_images",    type=str,   default=None)
    parser.add_argument("--val_images",      type=str,   default=None)
    parser.add_argument("--train_masks",     type=str,   default=None)
    parser.add_argument("--val_masks",       type=str,   default=None)
    parser.add_argument("--ignore_index",    type=int,   default=None)
    parser.add_argument("--epochs",          type=int,   default=None)
    parser.add_argument("--patience",        type=int,   default=None)
    parser.add_argument("--batch",           type=int,   default=None)
    parser.add_argument("--accumulation_steps", type=int, default=None)
    parser.add_argument("--lr",              type=float, default=None)
    parser.add_argument("--weight_decay",    type=float, default=None)
    parser.add_argument("--imgsz",           type=int,   default=None)
    parser.add_argument("--workers",         type=int,   default=None)
    parser.add_argument("--save_dir",        type=str,   default=None)
    parser.add_argument("--resume",          type=str,   default=None)
    parser.add_argument("--eval_every_epochs", type=int, default=None)
    parser.add_argument("--train_max_batches", type=int, default=None)
    parser.add_argument("--eval_max_batches",  type=int, default=None)
    parser.add_argument("--checkpoint_metric", type=str, default=None,
                        choices=["miou", "val_loss"])
    parser.add_argument("--variant",         type=str,   default=None,
                        choices=sorted(SEG_VARIANTS))
    parser.add_argument("--backbone_dims",   type=str,   default=None)
    parser.add_argument("--backbone_depths", type=str,   default=None)
    parser.add_argument("--head_type",       type=str,   default=None,
                        choices=["ber_pfdr", "aerofusion"])
    parser.add_argument("--head_hidden_channels", type=int, default=None)
    parser.add_argument("--head_top_k_percent", type=float, default=None)
    parser.add_argument("--pfdr",            dest="use_pfdr", action="store_true")
    parser.add_argument("--no_pfdr",         dest="use_pfdr", action="store_false")
    parser.add_argument("--balanced_sampler", dest="balanced_sampler", action="store_true")
    parser.add_argument("--no_balanced_sampler", dest="balanced_sampler", action="store_false")
    parser.add_argument("--augment",    dest="augment",           action="store_true")
    parser.add_argument("--no_augment", dest="augment",           action="store_false")
    parser.add_argument("--ema",        dest="use_ema",           action="store_true")
    parser.add_argument("--no_ema",     dest="use_ema",           action="store_false")
    parser.add_argument("--mixed_precision",    dest="use_mixed_precision", action="store_true")
    parser.add_argument("--no_mixed_precision", dest="use_mixed_precision", action="store_false")
    parser.add_argument("--compile",    dest="use_compile",       action="store_true")
    parser.add_argument("--no_compile", dest="use_compile",       action="store_false")
    parser.add_argument("--yolo_polygons", dest="yolo_polygons",  action="store_true")
    parser.add_argument("--smoke",      action="store_true",
                        help="Dry run: 2 train + 2 val batches then exit")
    parser.set_defaults(balanced_sampler=None, augment=None,
                        use_ema=None, use_mixed_precision=None,
                        use_compile=None, use_pfdr=None, yolo_polygons=False)
    return parser.parse_args()


def resolve_args(args):
    config     = load_yaml_config(args.config)
    model_cfg  = config_section(config, "model")
    data_cfg   = config_section(config, "data")
    train_cfg  = config_section(config, "train")
    aug_cfg    = config_section(config, "augmentation")
    loss_cfg   = config_section(config, "loss")
    ema_cfg    = config_section(config, "ema")

    # --- dataset paths ---
    train_paths = resolve_detection_paths(
        args.data_config, args.dataset_root, "train",
        args.train_images, args.train_masks,
    )
    val_paths = resolve_detection_paths(
        args.data_config, train_paths["dataset_root"], "val",
        args.val_images, args.val_masks,
    )

    class_names = coalesce(
        train_paths["class_names"],
        normalize_class_names(data_cfg.get("class_names")),
    )
    num_classes = coalesce(
        train_paths["num_classes"],
        data_cfg.get("nc"),
        data_cfg.get("num_classes"),
    )
    if num_classes is None and class_names:
        num_classes = len(class_names)
    if num_classes is None:
        raise ValueError(
            "num_classes could not be inferred. Pass --data_config with 'nc:' "
            "or ensure class_names are present."
        )

    args.train_images_dir = train_paths["images_dir"]
    args.train_masks_dir  = coalesce(args.train_masks, train_paths["labels_dir"])
    args.val_images_dir   = val_paths["images_dir"]
    args.val_masks_dir    = coalesce(args.val_masks, val_paths["labels_dir"])
    args.class_names      = class_names or [str(i) for i in range(int(num_classes))]
    args.num_classes      = int(num_classes)

    # --- training hyper-parameters ---
    args.epochs             = coalesce(args.epochs,     train_cfg.get("epochs"),     100)
    args.patience           = coalesce(args.patience,   train_cfg.get("patience"),   None)
    args.batch              = coalesce(args.batch,       train_cfg.get("batch"),      8)
    args.accumulation_steps = coalesce(args.accumulation_steps,
                                       train_cfg.get("accumulation_steps"), 1)
    args.lr                 = coalesce(args.lr,          train_cfg.get("lr"),         1e-3)
    args.weight_decay       = coalesce(args.weight_decay, train_cfg.get("weight_decay"), 1e-4)
    args.warmup_epochs      = int(train_cfg.get("warmup_epochs", 5))
    args.min_lr_ratio       = float(train_cfg.get("min_lr_ratio", 0.05))
    args.imgsz              = coalesce(args.imgsz,       train_cfg.get("imgsz"),       512)
    args.workers            = coalesce(args.workers,     train_cfg.get("workers"),     4)
    args.save_dir           = coalesce(args.save_dir,    train_cfg.get("save_dir"),    "runs/seg")
    args.eval_every_epochs  = coalesce(args.eval_every_epochs,
                                       train_cfg.get("eval_every_epochs"), 5)
    args.train_max_batches  = coalesce(args.train_max_batches,
                                       train_cfg.get("train_max_batches"), None)
    args.eval_max_batches   = coalesce(args.eval_max_batches,
                                       train_cfg.get("eval_max_batches"), None)
    args.log_every_batches  = int(train_cfg.get("log_every_batches", 50))
    args.checkpoint_metric  = coalesce(args.checkpoint_metric,
                                       train_cfg.get("checkpoint_metric"), "miou")
    args.use_mixed_precision = coalesce(args.use_mixed_precision,
                                        train_cfg.get("mixed_precision"), torch.cuda.is_available())
    args.use_compile         = coalesce(args.use_compile, train_cfg.get("compile"), False)
    args.use_ema             = coalesce(args.use_ema, ema_cfg.get("enabled"), True)
    args.eval_use_ema        = bool(ema_cfg.get("eval_use_ema", True))
    args.ema_decay           = float(ema_cfg.get("decay", 0.9998))
    args.balanced_sampler    = coalesce(args.balanced_sampler,
                                        train_cfg.get("balanced_sampler"), True)
    args.augment             = coalesce(args.augment, True)
    args.ignore_index        = coalesce(args.ignore_index,
                                        data_cfg.get("ignore_index"), -1)

    # --- model config ---
    args.variant         = coalesce(args.variant, model_cfg.get("variant"), "small")
    raw_dims   = coalesce(args.backbone_dims,   model_cfg.get("backbone_dims"))
    raw_depths = coalesce(args.backbone_depths, model_cfg.get("backbone_depths"))
    args.backbone_dims   = parse_int_tuple(raw_dims,   "backbone_dims",   4) or (16, 32, 64, 128)
    args.backbone_depths = parse_int_tuple(raw_depths, "backbone_depths", 4) or (2, 2, 4, 2)
    args.head_type       = coalesce(args.head_type, model_cfg.get("head_type"), "ber_pfdr")
    args.head_hidden_channels = coalesce(args.head_hidden_channels, model_cfg.get("head_hidden_channels"), None)
    args.head_top_k_percent = float(coalesce(args.head_top_k_percent, model_cfg.get("head_top_k_percent"), 0.1))
    args.use_pfdr        = coalesce(args.use_pfdr, model_cfg.get("use_pfdr"), True)

    # --- loss config ---
    args.loss_ce_weight       = float(loss_cfg.get("ce_weight", 1.0))
    args.loss_dice_weight     = float(loss_cfg.get("dice_weight", 1.0))
    args.loss_boundary_weight = float(loss_cfg.get("boundary_weight", 0.5))
    args.loss_coarse_weight   = float(loss_cfg.get("coarse_weight", 0.4))
    args.label_smoothing      = float(loss_cfg.get("label_smoothing", 0.0))
    args.log_dice             = bool(loss_cfg.get("log_dice", False))

    # --- augmentation config ---
    args.aug_fliplr            = float(aug_cfg.get("fliplr", 0.5))
    args.aug_flipud            = float(aug_cfg.get("flipud", 0.0))
    args.aug_rotate_deg        = float(aug_cfg.get("rotate_deg", 10.0))
    args.aug_close_after_epochs = int(aug_cfg.get("close_after_epochs", 0))
    args.aug_hsv_h             = float(aug_cfg.get("hsv_h", 0.01))
    args.aug_hsv_s             = float(aug_cfg.get("hsv_s", 0.3))
    args.aug_hsv_v             = float(aug_cfg.get("hsv_v", 0.15))
    args.aug_cutout_prob       = float(aug_cfg.get("cutout_prob", 0.1))

    if args.smoke:
        args.epochs            = 2
        args.eval_every_epochs = 1
        args.train_max_batches = 2
        args.eval_max_batches  = 2

    return args


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def save_checkpoint(
    model, optimizer, scheduler, epoch, val_loss, save_dir, tag,
    model_config, best_val, best_epoch, epochs_no_improve, best_score,
    train_loss=None, ema=None, ema_decay=0.9998,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    state: dict = {
        "epoch":                    epoch,
        "model":                    model.state_dict(),
        "optimizer":                optimizer.state_dict(),
        "scheduler":                scheduler.state_dict(),
        "val_loss":                 float(val_loss),
        "best_val":                 float(best_val),
        "best_epoch":               int(best_epoch),
        "best_checkpoint_score":    float(best_score),
        "epochs_without_improvement": int(epochs_no_improve),
        "model_config":             model_config,
    }
    if train_loss is not None:
        state["train_loss"] = float(train_loss)
    if ema is not None:
        state["ema"]       = ema.state_dict()
        state["ema_decay"] = float(ema_decay)
    path = os.path.join(save_dir, f"dense_seg_{tag}.pt")
    torch.save(state, path)


def append_csv_row(path: str, fields: list[str], row: dict) -> None:
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_history_plot(csv_path: str, out_path: str) -> None:
    """Lightweight reimplementation of reporting.save_history_plot for seg metrics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if not os.path.exists(csv_path):
        return
    rows: list[dict] = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        rows.extend(csv.DictReader(fh))
    if not rows:
        return

    def _s(key):
        vals = []
        for r in rows:
            raw = r.get(key, "")
            vals.append(float(raw) if raw not in ("", None, "n/a") else float("nan"))
        return np.array(vals, dtype=np.float32)

    epochs   = np.array([int(r["epoch"]) for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(epochs, _s("train_loss"), label="train_loss", linewidth=2)
    axes[0, 0].plot(epochs, _s("val_loss"),   label="val_loss",   linewidth=2)
    axes[0, 0].set_title("Loss"); axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(epochs, _s("miou"),       label="mIoU",       linewidth=2)
    axes[0, 1].plot(epochs, _s("pixel_acc"),  label="pixel_acc",  linewidth=2)
    axes[0, 1].set_title("mIoU / Pixel Acc"); axes[0, 1].legend(); axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(epochs, _s("mean_acc"),   label="mean_acc",   linewidth=2)
    axes[1, 0].plot(epochs, _s("boundary_f1"), label="bnd_f1",    linewidth=2)
    axes[1, 0].set_title("Mean Acc / Boundary F1")
    axes[1, 0].legend(); axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(epochs, _s("val_loss"),   label="val_loss",   linewidth=2)
    axes[1, 1].plot(epochs, _s("miou"),       label="mIoU",       linewidth=2)
    axes[1, 1].set_title("Val Loss vs mIoU")
    axes[1, 1].legend(); axes[1, 1].grid(alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel("Epoch")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def print_train_header() -> None:
    print(
        f"\n{'Epoch':>6}  {'TrainLoss':>10}  {'ValLoss':>9}  "
        f"{'mIoU':>8}  {'PixAcc':>7}  {'LR':>8}  {'Time':>6}  {'Info'}"
    )
    print("-" * 90)


def print_epoch_summary(
    epoch, total_epochs, train_loss, val_loss, miou, pixel_acc, elapsed,
    checkpoint_improved=False, best_score=None,
) -> None:
    flag = " ✓" if checkpoint_improved else ""
    best_str = f"  best={best_score:.4f}" if best_score is not None else ""
    miou_str    = f"{miou:.4f}"    if isinstance(miou, float)    else str(miou)
    pixacc_str  = f"{pixel_acc:.4f}" if isinstance(pixel_acc, float) else str(pixel_acc)
    print(
        f"  {epoch:>4}/{total_epochs:<4}  {train_loss:>10.4f}  {val_loss:>9.4f}  "
        f"{miou_str:>8}  {pixacc_str:>7}  "
        f"{elapsed:>5.0f}s{flag}{best_str}"
    )


# ---------------------------------------------------------------------------
# Train / validate one epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model,
    loader,
    optimizer,
    loss_fn,
    scaler,
    device,
    epoch,
    total_epochs,
    ema=None,
    accumulation_steps=1,
    use_mixed_precision=True,
    log_every_batches=50,
    max_batches=None,
):
    model.train()
    running_loss = 0.0
    running_ce   = 0.0
    running_dice = 0.0
    running_bnd  = 0.0
    n_batches    = 0
    optimizer.zero_grad()

    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    progress = (
        tqdm(loader, total=total_batches,
             desc=f"Train {epoch}/{total_epochs}", dynamic_ncols=True, leave=False)
        if tqdm else None
    )
    iterator = progress or loader

    for batch_idx, (images, targets, _) in enumerate(iterator):
        if max_batches and batch_idx >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        masks  = torch.stack([t["mask"] for t in targets]).to(device, non_blocking=True)

        device_type = device.type if hasattr(device, "type") else "cuda"
        with torch.autocast(device_type=device_type, enabled=use_mixed_precision):
            outputs = model(images)
            loss_out = loss_fn(outputs, masks)
            loss = loss_out.total / accumulation_steps

        scaler.scale(loss).backward()

        if (batch_idx + 1) % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if ema is not None:
                ema.update(model)

        running_loss += float(loss_out.total.item())
        running_ce   += float(loss_out.ce.item())
        running_dice += float(loss_out.dice.item())
        running_bnd  += float(loss_out.boundary.item())
        n_batches    += 1

        if progress is not None:
            progress.set_postfix(
                loss=f"{running_loss / n_batches:.4f}",
                ce=f"{running_ce / n_batches:.3f}",
                dice=f"{running_dice / n_batches:.3f}",
            )
        elif log_every_batches and (batch_idx + 1) % log_every_batches == 0:
            print(
                f"  [{epoch}] step {batch_idx + 1}/{total_batches}  "
                f"loss={running_loss / n_batches:.4f}  "
                f"ce={running_ce / n_batches:.3f}  "
                f"dice={running_dice / n_batches:.3f}  "
                f"bnd={running_bnd / n_batches:.3f}"
            )

    if progress is not None:
        progress.close()

    denom = max(n_batches, 1)
    return {
        "loss": running_loss / denom,
        "ce":   running_ce   / denom,
        "dice": running_dice / denom,
        "bnd":  running_bnd  / denom,
    }


@torch.no_grad()
def validate(
    model,
    loader,
    loss_fn,
    device,
    epoch,
    use_mixed_precision=True,
    max_batches=None,
):
    model.eval()
    running_loss = 0.0
    n_batches    = 0

    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    progress = (
        tqdm(loader, total=total_batches,
             desc=f"Val {epoch}", dynamic_ncols=True, leave=False)
        if tqdm else None
    )
    iterator = progress or loader

    for batch_idx, (images, targets, _) in enumerate(iterator):
        if max_batches and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        masks  = torch.stack([t["mask"] for t in targets]).to(device, non_blocking=True)
        device_type = device.type if hasattr(device, "type") else "cuda"
        with torch.autocast(device_type=device_type, enabled=use_mixed_precision):
            outputs  = model(images)
            loss_out = loss_fn(outputs, masks)
        running_loss += float(loss_out.total.item())
        n_batches    += 1
        if progress is not None:
            progress.set_postfix(val_loss=f"{running_loss / n_batches:.4f}")

    if progress is not None:
        progress.close()
    return running_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Preview helpers
# ---------------------------------------------------------------------------

def save_seg_preview(loader, class_names, path: str, max_images: int = 4) -> None:
    """Save a side-by-side image / coloured-mask preview grid."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap
        import numpy as np

        IMAGENET_MEAN_T = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        IMAGENET_STD_T  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        n_cls = max(len(class_names), 1)
        palette = plt.cm.get_cmap("tab20", n_cls)
        cmap = ListedColormap(palette(np.arange(n_cls)))
        norm = BoundaryNorm(np.arange(-0.5, n_cls + 0.5, 1.0), cmap.N)

        batch = next(iter(loader))
        images, targets, _ = batch
        n = min(max_images, images.shape[0])

        fig, axes = plt.subplots(n, 2, figsize=(8, 4 * n))
        if n == 1:
            axes = [axes]

        palette = plt.cm.get_cmap("tab20", max(len(class_names), 20))
        for i in range(n):
            img = (images[i].cpu() * IMAGENET_STD_T + IMAGENET_MEAN_T).clamp(0, 1)
            axes[i][0].imshow(img.permute(1, 2, 0).numpy())
            axes[i][0].set_title("Image")
            axes[i][0].axis("off")
            msk = targets[i]["mask"].cpu().numpy()
            axes[i][1].imshow(msk, cmap=cmap, norm=norm, interpolation="nearest")
            axes[i][1].set_title("Mask")
            axes[i][1].axis("off")

        fig.tight_layout()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"  Preview saved → {path}")
    except Exception as exc:
        print(f"  Preview generation skipped: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = resolve_args(parse_args())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*70}")
    print("DenseSeg Training")
    print(f"{'='*70}")
    print(f"Device       : {device}")
    print(f"Variant      : {args.variant}")
    print(f"Backbone     : dims={args.backbone_dims}  depths={args.backbone_depths}")
    print(f"Head         : {args.head_type}")
    if args.head_type == "aerofusion":
        print(f"Head cfg     : hidden={args.head_hidden_channels or SEG_VARIANTS[args.variant].decode_channels}  top_k={args.head_top_k_percent:.3f}")
    print(f"PFDR         : {args.use_pfdr}")
    print(f"Classes      : {args.num_classes}  ({', '.join(args.class_names[:6])}{'...' if len(args.class_names) > 6 else ''})")
    print(f"Image size   : {args.imgsz}")
    print(f"Batch        : {args.batch}  (accum={args.accumulation_steps})")
    print(f"LR           : {args.lr}  |  WD={args.weight_decay}")
    print(f"Epochs       : {args.epochs}  (warmup={args.warmup_epochs})")
    print(f"Mixed prec   : {args.use_mixed_precision}")
    print(f"EMA          : {args.use_ema}")
    print(f"Ignore index : {args.ignore_index}")
    print(f"Save dir     : {args.save_dir}")
    print(f"{'='*70}")

    # Verify paths
    require_existing_paths(
        train_images=args.train_images_dir,
        val_images=args.val_images_dir,
    )

    # --- Augmenter ---
    augmenter = None
    if args.augment:
        augmenter = SegmentationAugmenter(
            enabled=True,
            close_after_epochs=args.aug_close_after_epochs,
            image_size=args.imgsz,
            ignore_index=args.ignore_index,
            fliplr=args.aug_fliplr,
            flipud=args.aug_flipud,
            rotate_deg=args.aug_rotate_deg,
            hsv_h=args.aug_hsv_h,
            hsv_s=args.aug_hsv_s,
            hsv_v=args.aug_hsv_v,
            cutout_prob=args.aug_cutout_prob,
        )

    # --- Data loaders ---
    print("\nBuilding data loaders...")
    train_loader = build_seg_train_loader(
        images_dir=args.train_images_dir,
        masks_dir=args.train_masks_dir,
        batch_size=args.batch,
        image_size=args.imgsz,
        num_workers=args.workers,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        class_names=args.class_names,
        augmenter=augmenter,
        balanced=args.balanced_sampler,
        yolo_polygons=args.yolo_polygons,
    )
    val_loader = build_seg_val_loader(
        images_dir=args.val_images_dir,
        masks_dir=args.val_masks_dir,
        batch_size=args.batch,
        image_size=args.imgsz,
        num_workers=args.workers,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        class_names=args.class_names,
        yolo_polygons=args.yolo_polygons,
    )

    # --- Model ---
    model_config = {
        "num_classes":      args.num_classes,
        "variant":          args.variant,
        "backbone_dims":    args.backbone_dims,
        "backbone_depths":  args.backbone_depths,
        "head_type":        args.head_type,
        "head_hidden_channels": args.head_hidden_channels,
        "head_top_k_percent": args.head_top_k_percent,
        "use_pfdr":         args.use_pfdr,
    }
    print("\nBuilding DenseSeg...")
    model = DenseSeg(**model_config).to(device)
    print(f"  Parameters: {model.param_count()}")

    if args.use_compile and hasattr(torch, "compile"):
        print("  Compiling model (torch.compile)...")
        model = torch.compile(model)

    ema = ModelEMA(model, decay=args.ema_decay) if args.use_ema else None

    # --- Loss ---
    loss_fn = DenseSegLoss(
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        ce_weight=args.loss_ce_weight,
        dice_weight=args.loss_dice_weight,
        boundary_weight=args.loss_boundary_weight,
        coarse_weight=args.loss_coarse_weight,
        label_smoothing=args.label_smoothing,
        log_dice=args.log_dice,
    )
    print(f"  Loss: {loss_fn}")

    # --- Optimiser & scheduler ---
    optimizer = AdamW(
        build_param_groups(model, args.weight_decay),
        lr=args.lr,
    )
    scheduler = WarmupCosineScheduler(
        optimizer,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        min_lr_ratio=args.min_lr_ratio,
    )
    scaler = amp.GradScaler(enabled=args.use_mixed_precision)

    # --- Resume ---
    start_epoch              = 1
    best_val                 = float("inf")
    best_epoch               = 0
    best_checkpoint_score    = float("-inf")
    epochs_without_improvement = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if ema is not None and "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_epoch              = int(ckpt["epoch"]) + 1
        best_val                 = float(ckpt.get("best_val",   ckpt.get("val_loss", float("inf"))))
        best_epoch               = int(ckpt.get("best_epoch", 0))
        best_checkpoint_score    = float(ckpt.get("best_checkpoint_score", float("-inf")))
        epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        print(f"\nResumed from epoch {ckpt['epoch']}")

    # --- Training loop ---
    print(f"\nStarting training for {args.epochs} epochs...")
    os.makedirs(args.save_dir, exist_ok=True)
    history_path = os.path.join(args.save_dir, "results.csv")
    csv_fields   = [
        "epoch", "train_loss", "val_loss", "lr", "elapsed_sec",
        "best_val", "best_epoch", "epochs_without_improvement",
        "miou", "pixel_acc", "mean_acc", "boundary_f1",
    ]
    print_train_header()
    save_seg_preview(train_loader, args.class_names,
                     os.path.join(args.save_dir, "train_batch.jpg"))
    save_seg_preview(val_loader,   args.class_names,
                     os.path.join(args.save_dir, "val_batch.jpg"))

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        if augmenter is not None:
            augmenter.set_epoch(epoch)

        train_stats = train_one_epoch(
            model, train_loader, optimizer, loss_fn, scaler, device, epoch,
            total_epochs=args.epochs,
            ema=ema,
            accumulation_steps=args.accumulation_steps,
            use_mixed_precision=args.use_mixed_precision,
            log_every_batches=args.log_every_batches,
            max_batches=args.train_max_batches,
        )
        train_loss = train_stats["loss"]

        eval_model = (
            ema.ema
            if args.eval_use_ema and ema is not None and epoch > args.warmup_epochs
            else model
        )

        val_loss = validate(
            eval_model, val_loader, loss_fn, device, epoch,
            use_mixed_precision=args.use_mixed_precision,
            max_batches=args.eval_max_batches,
        )

        # --- Full metric evaluation ---
        seg_metrics = None
        if args.eval_every_epochs and epoch % args.eval_every_epochs == 0:
            seg_metrics = run_seg_evaluation(
                eval_model, val_loader, device,
                num_classes=args.num_classes,
                ignore_index=args.ignore_index,
                max_batches=args.eval_max_batches,
                verbose=False,
                progress_label=f"Eval {epoch}/{args.epochs}",
            )

        scheduler.step()
        elapsed = time.time() - t0

        # --- Checkpoint scoring ---
        if val_loss < best_val:
            best_val = val_loss
        checkpoint_score = -float(val_loss) if args.checkpoint_metric == "val_loss" else None
        if seg_metrics is not None and args.checkpoint_metric == "miou":
            checkpoint_score = float(seg_metrics.get("miou", 0.0))

        improved = checkpoint_score is not None and checkpoint_score > best_checkpoint_score
        if improved:
            best_checkpoint_score  = float(checkpoint_score)
            best_epoch             = epoch
            epochs_without_improvement = 0
        elif epoch > args.warmup_epochs and seg_metrics is not None:
            epochs_without_improvement += 1

        miou      = seg_metrics["miou"]      if seg_metrics else ""
        pixel_acc = seg_metrics["pixel_acc"] if seg_metrics else ""
        mean_acc  = seg_metrics["mean_acc"]  if seg_metrics else ""
        bnd_f1    = seg_metrics.get("boundary_f1", "")  if seg_metrics else ""

        print_epoch_summary(
            epoch, args.epochs, train_loss, val_loss,
            miou, pixel_acc, elapsed,
            checkpoint_improved=improved,
            best_score=best_checkpoint_score if improved else None,
        )

        # --- CSV ---
        row = {
            "epoch":                    epoch,
            "train_loss":               train_loss,
            "val_loss":                 val_loss,
            "lr":                       scheduler.get_last_lr()[0],
            "elapsed_sec":              elapsed,
            "best_val":                 best_val,
            "best_epoch":               best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "miou":                     miou,
            "pixel_acc":                pixel_acc,
            "mean_acc":                 mean_acc,
            "boundary_f1":              bnd_f1,
        }
        append_csv_row(history_path, csv_fields, row)
        save_history_plot(history_path, os.path.join(args.save_dir, "results.png"))

        # --- Checkpoints ---
        save_checkpoint(
            model, optimizer, scheduler, epoch, val_loss, args.save_dir, "last",
            model_config, best_val, best_epoch,
            epochs_without_improvement, best_checkpoint_score,
            train_loss=train_loss, ema=ema, ema_decay=args.ema_decay,
        )
        if improved:
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_loss, args.save_dir, "best",
                model_config, best_val, best_epoch,
                epochs_without_improvement, best_checkpoint_score,
                train_loss=train_loss, ema=ema, ema_decay=args.ema_decay,
            )

        # --- Early stopping ---
        if (args.patience and epoch > args.warmup_epochs
                and epochs_without_improvement >= args.patience):
            print(
                f"  Early stopping at epoch {epoch}: "
                f"no improvement for {epochs_without_improvement} epochs "
                f"(best epoch={best_epoch}, best={best_checkpoint_score:.4f})"
            )
            break

    print(f"\nTraining complete.  Best val loss: {best_val:.4f}")
    print(f"Checkpoints : {args.save_dir}")
    print(f"History     : {history_path}")


if __name__ == "__main__":
    main()
