"""Evaluate the lightweight PRISM-based DenseSeg segmentation model."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping

import numpy as np
import torch

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from data.loader_seg import build_seg_val_loader
from model.dense_segmentor import DenseSeg, SEG_VARIANTS
from model.seg_metrics import SegMetricAccumulator, print_seg_results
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


# ---------------------------------------------------------------------------
# Benchmark comparison
# ---------------------------------------------------------------------------

def print_benchmark_comparison(
    metrics: dict,
    benchmark: dict,
    class_names: list[str] | None = None,
) -> None:
    if not isinstance(benchmark, Mapping) or not benchmark:
        return

    bm_metrics = benchmark.get("metrics", {})
    if not isinstance(bm_metrics, Mapping):
        bm_metrics = {}

    name = benchmark.get("name", "benchmark")
    current = {
        "miou":      float(metrics.get("miou", 0.0)),
        "pixel_acc": float(metrics.get("pixel_acc", 0.0)),
        "mean_acc":  float(metrics.get("mean_acc", 0.0)),
    }
    if "boundary_f1" in metrics:
        current["boundary_f1"] = float(metrics["boundary_f1"])

    print("\n" + "=" * 74)
    print(f"BENCHMARK COMPARISON: {name}")
    print("-" * 74)
    print(f"{'Metric':<16} {'DenseSeg':>10} {'Benchmark':>10} {'Delta':>10} {'Status':>8}")

    for key in ("miou", "pixel_acc", "mean_acc", "boundary_f1"):
        if key not in bm_metrics or key not in current:
            continue
        base  = float(bm_metrics[key])
        delta = current[key] - base
        status = "PASS" if delta >= 0.0 else "MISS"
        print(f"  {key:<14} {current[key]:>10.4f} {base:>10.4f} {delta:>+10.4f} {status:>8}")

    cls_bench = benchmark.get("classes", {})
    if isinstance(cls_bench, Mapping) and class_names:
        per_class = metrics.get("per_class_iou", {})
        print("-" * 74)
        print(f"{'Class':<22} {'IoU delta':>10}")
        for cls_id, cls_name in enumerate(class_names):
            target = cls_bench.get(cls_name)
            if not isinstance(target, Mapping):
                continue
            delta = float(per_class.get(cls_id, 0.0)) - float(target.get("iou", 0.0))
            print(f"  {cls_name:<20} {delta:>+10.4f}")

    print("=" * 74)


# ---------------------------------------------------------------------------
# Segmentation diagnostics
# ---------------------------------------------------------------------------

def print_prediction_diagnostics(
    all_preds: list[dict[str, torch.Tensor]],
    num_classes: int,
) -> None:
    class_pixel_counts = torch.zeros(num_classes, dtype=torch.long)
    total_pixels = 0
    for pred in all_preds:
        mask = pred["mask"]
        total_pixels += mask.numel()
        for cls in range(num_classes):
            class_pixel_counts[cls] += int((mask == cls).sum().item())

    if total_pixels == 0:
        return

    print("\nPrediction diagnostics:")
    print(f"  Total pixels   : {total_pixels:,}")
    top = class_pixel_counts.argsort(descending=True)[:5].tolist()
    print(f"  Top-5 pred cls : {top}  "
          f"({[(int(class_pixel_counts[c].item()), f'{100*class_pixel_counts[c].item()/total_pixels:.1f}%') for c in top]})")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the DenseSeg segmentation model")
    parser.add_argument("--config",          type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--checkpoint",      type=str, default=None)
    parser.add_argument("--split",           type=str, default="val",
                        choices=["val", "test"])
    parser.add_argument("--dataset_root",    type=str, default=None)
    parser.add_argument("--data_config",     type=str, default=None)
    parser.add_argument("--val_images",      type=str, default=None)
    parser.add_argument("--test_images",     type=str, default=None)
    parser.add_argument("--val_masks",       type=str, default=None)
    parser.add_argument("--test_masks",      type=str, default=None)
    parser.add_argument("--ignore_index",    type=int, default=None)
    parser.add_argument("--batch",           type=int, default=None)
    parser.add_argument("--imgsz",           type=int, default=None)
    parser.add_argument("--workers",         type=int, default=None)
    parser.add_argument("--max_batches",     type=int, default=None)
    parser.add_argument("--boundary_thresh", type=float, default=0.5)
    parser.add_argument("--use_refined",     dest="use_refined", action="store_true",
                        help="Use BER-refined logits (default: True)")
    parser.add_argument("--use_coarse",      dest="use_refined", action="store_false",
                        help="Use coarse logits only")
    parser.add_argument("--variant",         type=str, default=None,
                        choices=sorted(SEG_VARIANTS))
    parser.add_argument("--backbone_dims",   type=str, default=None)
    parser.add_argument("--backbone_depths", type=str, default=None)
    parser.add_argument("--head_type",       type=str, default=None,
                        choices=["ber_pfdr", "aerofusion"])
    parser.add_argument("--head_hidden_channels", type=int, default=None)
    parser.add_argument("--head_top_k_percent", type=float, default=None)
    parser.add_argument("--pfdr",            dest="use_pfdr", action="store_true")
    parser.add_argument("--no_pfdr",         dest="use_pfdr", action="store_false")
    parser.add_argument("--weights",         type=str, default="auto",
                        choices=["auto", "ema", "model"])
    parser.add_argument("--save_results",    type=str, default=None)
    parser.add_argument("--artifact_dir",    type=str, default=None)
    parser.add_argument("--strict",          dest="strict_load", action="store_true")
    parser.add_argument("--no_strict",       dest="strict_load", action="store_false")
    parser.add_argument("--yolo_polygons",   dest="yolo_polygons", action="store_true")
    parser.set_defaults(use_refined=True, strict_load=True, use_pfdr=None, yolo_polygons=False)
    return parser.parse_args()


def resolve_checkpoint_path(checkpoint_arg: str, save_dir: str) -> str:
    aliases = {
        "best":   os.path.join(save_dir, "dense_seg_best.pt"),
        "last":   os.path.join(save_dir, "dense_seg_last.pt"),
        "latest": os.path.join(save_dir, "dense_seg_last.pt"),
    }
    candidate = aliases.get(checkpoint_arg, checkpoint_arg)
    if os.path.exists(candidate):
        return candidate
    raise FileNotFoundError(f"Checkpoint not found: '{candidate}'")


def resolve_args(args):
    config        = load_yaml_config(args.config)
    model_cfg     = config_section(config, "model")
    data_cfg      = config_section(config, "data")
    train_cfg     = config_section(config, "train")
    benchmark_cfg = config_section(config, "benchmark")

    val_paths  = resolve_detection_paths(
        args.data_config, args.dataset_root, "val",
        args.val_images, args.val_masks,
    )
    test_paths = resolve_detection_paths(
        args.data_config, val_paths["dataset_root"], "test",
        args.test_images, args.test_masks,
    )
    active = test_paths if args.split == "test" else val_paths

    class_names = coalesce(
        active["class_names"],
        normalize_class_names(data_cfg.get("class_names")),
    )
    num_classes = coalesce(
        active["num_classes"],
        data_cfg.get("nc"),
        data_cfg.get("num_classes"),
    )
    if num_classes is None and class_names:
        num_classes = len(class_names)
    if num_classes is None:
        raise ValueError(
            "num_classes could not be inferred. Pass --data_config with 'nc:'."
        )

    args.images_dir  = active["images_dir"]
    args.masks_dir   = coalesce(
        args.val_masks if args.split == "val" else args.test_masks,
        active["labels_dir"],
    )
    args.class_names = class_names or [str(i) for i in range(int(num_classes))]
    args.num_classes = int(num_classes)
    args.ignore_index = coalesce(args.ignore_index, data_cfg.get("ignore_index"), -1)

    args.batch   = coalesce(args.batch,   train_cfg.get("batch"),  8)
    args.imgsz   = coalesce(args.imgsz,   train_cfg.get("imgsz"),  512)
    args.workers = coalesce(args.workers, train_cfg.get("workers"), 4)
    args.save_dir = coalesce(train_cfg.get("save_dir"), "runs/seg")

    args.variant         = coalesce(args.variant, model_cfg.get("variant"), "small")
    raw_dims   = coalesce(args.backbone_dims,   model_cfg.get("backbone_dims"))
    raw_depths = coalesce(args.backbone_depths, model_cfg.get("backbone_depths"))
    args.backbone_dims   = parse_int_tuple(raw_dims,   "backbone_dims",   4) or (16, 32, 64, 128)
    args.backbone_depths = parse_int_tuple(raw_depths, "backbone_depths", 4) or (2, 2, 4, 2)
    args.head_type       = coalesce(args.head_type, model_cfg.get("head_type"), "ber_pfdr")
    args.head_hidden_channels = coalesce(args.head_hidden_channels, model_cfg.get("head_hidden_channels"), None)
    args.head_top_k_percent = float(coalesce(args.head_top_k_percent, model_cfg.get("head_top_k_percent"), 0.1))
    args.use_pfdr        = coalesce(args.use_pfdr, model_cfg.get("use_pfdr"), True)

    args.benchmark = benchmark_cfg if isinstance(benchmark_cfg, Mapping) else {}

    # Absorb model config from checkpoint if available
    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model_config = ckpt.get("model_config", {})
        for key in (
            "variant", "backbone_dims", "backbone_depths", "num_classes",
            "head_type", "head_hidden_channels", "head_top_k_percent", "use_pfdr",
        ):
            if key in model_config and getattr(args, key, None) is None:
                setattr(args, key, model_config[key])

    return args


# ---------------------------------------------------------------------------
# Core evaluation function (also used by train_seg.py)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_seg_evaluation(
    model,
    loader,
    device,
    num_classes: int,
    ignore_index: int = -1,
    boundary_threshold: float = 0.5,
    use_refined: bool = True,
    max_batches: int | None = None,
    verbose: bool = True,
    progress_label: str | None = None,
) -> dict:
    """Run evaluation and return a metrics dict.

    Returns the same dict structure as SegMetricAccumulator.compute().
    """
    model.eval()
    accumulator  = SegMetricAccumulator(
        num_classes=num_classes, ignore_index=ignore_index
    )
    all_preds: list[dict[str, torch.Tensor]] = []

    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    progress = (
        tqdm(loader, total=total_batches,
             desc=progress_label or "Eval",
             dynamic_ncols=True, leave=False, disable=(not verbose or tqdm is None))
        if tqdm else None
    )
    iterator = progress or loader

    for batch_idx, (images, targets, _) in enumerate(iterator):
        if max_batches is not None and batch_idx >= max_batches:
            break

        preds = model.predict(
            images.to(device),
            use_refined=use_refined,
        )

        gt_masks = torch.stack([t["mask"] for t in targets])  # [B, H, W]
        pred_masks    = torch.stack([p["mask"] for p in preds]).cpu()
        pred_boundary = torch.stack([p["boundary"] for p in preds]).cpu()

        # Resize GT to match predictions if needed
        if gt_masks.shape != pred_masks.shape:
            gt_masks = torch.nn.functional.interpolate(
                gt_masks.unsqueeze(1).float(),
                size=pred_masks.shape[-2:],
                mode="nearest",
            ).squeeze(1).long()

        accumulator.update(
            pred_masks, gt_masks,
            pred_boundary=pred_boundary,
            boundary_threshold=boundary_threshold,
        )
        for pred in preds:
            all_preds.append({"mask": pred["mask"].cpu()})

    if progress is not None:
        progress.close()

    if verbose:
        print_prediction_diagnostics(all_preds, num_classes)

    return accumulator.compute()


# ---------------------------------------------------------------------------
# Segmentation visualisation artifacts
# ---------------------------------------------------------------------------

def save_seg_artifacts(
    model,
    loader,
    class_names: list[str],
    save_dir: str,
    device,
    max_images: int = 16,
    use_refined: bool = True,
) -> None:
    """Save qualitative predictions as an image grid."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import BoundaryNorm, ListedColormap

        IMAGENET_MEAN_T = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        IMAGENET_STD_T  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        n_cls = max(len(class_names), 1)
        palette = matplotlib.colormaps.get_cmap("tab20").resampled(n_cls)
        cmap = ListedColormap(palette(np.arange(n_cls)))
        norm = BoundaryNorm(np.arange(-0.5, n_cls + 0.5, 1.0), cmap.N)

        def _save_index_mask(path: str, mask: torch.Tensor) -> None:
            mask_np = mask.detach().cpu().numpy().astype(np.int64)
            if mask_np.min() >= 0 and mask_np.max() < 255:
                from PIL import Image
                Image.fromarray(mask_np.astype(np.uint8), mode="L").save(path)
            else:
                from PIL import Image
                Image.fromarray(mask_np.astype(np.uint16), mode="I;16").save(path)

        model.eval()
        saved = 0
        os.makedirs(save_dir, exist_ok=True)
        raw_mask_dir = os.path.join(save_dir, "masks")
        os.makedirs(raw_mask_dir, exist_ok=True)

        with torch.no_grad():
            for images, targets, ids in loader:
                if saved >= max_images:
                    break
                preds = model.predict(images.to(device), use_refined=use_refined)
                for i in range(images.shape[0]):
                    if saved >= max_images:
                        break
                    show_gate = "detail_gate" in preds[i]
                    n_cols = 4 if show_gate else 3
                    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
                    img = (images[i].cpu() * IMAGENET_STD_T + IMAGENET_MEAN_T).clamp(0, 1)
                    axes[0].imshow(img.permute(1, 2, 0).numpy())
                    axes[0].set_title("Image"); axes[0].axis("off")
                    axes[1].imshow(targets[i]["mask"].cpu().numpy(),
                                   cmap=cmap, norm=norm, interpolation="nearest")
                    axes[1].set_title("Ground Truth"); axes[1].axis("off")
                    axes[2].imshow(preds[i]["mask"].cpu().numpy(),
                                   cmap=cmap, norm=norm, interpolation="nearest")
                    axes[2].set_title("Prediction"); axes[2].axis("off")
                    if show_gate:
                        axes[3].imshow(preds[i]["detail_gate"].cpu().numpy(),
                                       cmap="magma", vmin=0.0, vmax=1.0)
                        axes[3].set_title("PFDR Gate"); axes[3].axis("off")
                    fig.tight_layout()
                    stem = os.path.splitext(os.path.basename(str(ids[i])))[0]
                    fig.savefig(os.path.join(save_dir, f"pred_{stem}.jpg"), dpi=100)
                    _save_index_mask(os.path.join(raw_mask_dir, f"{stem}.png"), preds[i]["mask"])
                    plt.close(fig)
                    saved += 1

        print(f"  Saved {saved} prediction images → {save_dir}")
    except Exception as exc:
        print(f"  Artifact save skipped: {exc}")


def save_iou_bar_chart(
    per_class_iou: dict[int, float],
    class_names: list[str],
    path: str,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cls_ids = sorted(per_class_iou.keys())
        names   = [class_names[c] if c < len(class_names) else str(c) for c in cls_ids]
        ious    = [per_class_iou[c] for c in cls_ids]

        fig, ax = plt.subplots(figsize=(max(6, len(cls_ids) * 0.6), 5))
        bars = ax.bar(range(len(cls_ids)), ious, color="steelblue", edgecolor="white")
        ax.set_xticks(range(len(cls_ids)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("IoU")
        ax.set_title("Per-class IoU")
        ax.axhline(float(np.mean(ious)), color="red", linestyle="--",
                   linewidth=1.5, label=f"mIoU={np.mean(ious):.3f}")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        for bar, iou in zip(bars, ious):
            ax.text(bar.get_x() + bar.get_width() / 2, iou + 0.01,
                    f"{iou:.2f}", ha="center", va="bottom", fontsize=7)
        fig.tight_layout()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"  IoU bar chart skipped: {exc}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = resolve_args(parse_args())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*70}")
    print("DenseSeg Evaluation")
    print(f"{'='*70}")
    print(f"Device       : {device}")
    print(f"Variant      : {args.variant}")
    print(f"Backbone cfg : dims={args.backbone_dims}  depths={args.backbone_depths}")
    print(f"Head         : {args.head_type}")
    if args.head_type == "aerofusion":
        print(f"Head cfg     : hidden={args.head_hidden_channels or SEG_VARIANTS[args.variant].decode_channels}  top_k={args.head_top_k_percent:.3f}")
    print(f"PFDR         : {args.use_pfdr}")
    print(f"Classes      : {args.num_classes}  ({', '.join(args.class_names[:6])}...)")
    print(f"Data split   : {args.split}  →  {args.images_dir}")
    print(f"Image size   : {args.imgsz}")
    print(f"Ignore idx   : {args.ignore_index}")
    print(f"Use refined  : {args.use_refined}")
    print(f"{'='*70}")

    artifact_dir = args.artifact_dir or (
        os.path.dirname(args.checkpoint) if args.checkpoint else args.save_dir
    )

    # --- Build model ---
    print("\nBuilding DenseSeg...")
    model = DenseSeg(
        num_classes=args.num_classes,
        variant=args.variant,
        backbone_dims=args.backbone_dims,
        backbone_depths=args.backbone_depths,
        head_type=args.head_type,
        head_hidden_channels=args.head_hidden_channels,
        head_top_k_percent=args.head_top_k_percent,
        use_pfdr=args.use_pfdr,
    ).to(device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state_key = (
            "ema"
            if args.weights == "ema"
            or (args.weights == "auto" and ckpt.get("ema") is not None)
            else "model"
        )
        if args.strict_load:
            model.load_state_dict(ckpt[state_key])
        else:
            missing, unexpected = model.load_state_dict(ckpt[state_key], strict=False)
            if missing:
                print(f"  Warning: {len(missing)} missing keys: {missing[:5]}")
            if unexpected:
                print(f"  Warning: {len(unexpected)} unexpected keys: {unexpected[:5]}")
        print(f"Loaded checkpoint: {args.checkpoint}  [{state_key} weights]")
    else:
        print("No checkpoint – evaluating random weights")

    print(f"Parameters: {model.param_count()}")

    # --- Data loader ---
    loader = build_seg_val_loader(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        batch_size=args.batch,
        image_size=args.imgsz,
        num_workers=args.workers,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        class_names=args.class_names,
        yolo_polygons=args.yolo_polygons,
    )
    print(f"Eval batches : {len(loader)}")

    # --- Run evaluation ---
    seg_metrics = run_seg_evaluation(
        model, loader, device,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        boundary_threshold=args.boundary_thresh,
        use_refined=args.use_refined,
        max_batches=args.max_batches,
        verbose=True,
    )

    print_seg_results(seg_metrics, class_names=args.class_names)
    print(
        f"\nmIoU={seg_metrics['miou']:.4f}  "
        f"PixelAcc={seg_metrics['pixel_acc']:.4f}  "
        f"MeanAcc={seg_metrics['mean_acc']:.4f}"
    )
    if "boundary_f1" in seg_metrics:
        print(
            f"BoundaryF1={seg_metrics['boundary_f1']:.4f}  "
            f"(P={seg_metrics['boundary_precision']:.3f} "
            f"R={seg_metrics['boundary_recall']:.3f})"
        )

    print_benchmark_comparison(seg_metrics, args.benchmark, args.class_names)

    # --- Artifacts ---
    save_iou_bar_chart(
        seg_metrics.get("per_class_iou", {}),
        args.class_names,
        os.path.join(artifact_dir, "iou_per_class.png"),
    )
    save_seg_artifacts(
        model, loader, args.class_names,
        save_dir=os.path.join(artifact_dir, "predictions"),
        device=device,
        use_refined=args.use_refined,
    )

    # --- JSON export ---
    if args.save_results:
        export = {
            "miou":        seg_metrics["miou"],
            "pixel_acc":   seg_metrics["pixel_acc"],
            "mean_acc":    seg_metrics["mean_acc"],
            "boundary_f1": seg_metrics.get("boundary_f1", None),
            "per_class_iou": {str(k): v
                               for k, v in seg_metrics.get("per_class_iou", {}).items()},
            "checkpoint":  args.checkpoint,
            "split":       args.split,
        }
        with open(args.save_results, "w", encoding="utf-8") as fh:
            json.dump(export, fh, indent=2)
        print(f"\nResults saved → {args.save_results}")


if __name__ == "__main__":
    main()
