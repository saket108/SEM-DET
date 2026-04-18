"""Segmentation evaluation metrics for DenseSeg.

Provides
--------
SegMetricAccumulator
    Online accumulator: call .update() per batch, .compute() at epoch end.
    Returns mIoU, per-class IoU, pixel accuracy, mean accuracy, and
    boundary F1 (if boundary predictions are supplied).

evaluate_segmentation
    One-shot evaluation over a full prediction / target list.

print_seg_results
    Formatted console table matching the style of detection_metrics.print_results.
"""

from __future__ import annotations

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Confusion-matrix accumulator
# ---------------------------------------------------------------------------

class SegMetricAccumulator:
    """Incrementally accumulates a per-class confusion matrix.

    Parameters
    ----------
    num_classes : number of semantic categories
    ignore_index : label value excluded from the matrix (e.g. 255 or -1)
    """

    def __init__(self, num_classes: int, ignore_index: int = -1) -> None:
        self.num_classes  = int(num_classes)
        self.ignore_index = int(ignore_index)
        self._matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

        # Boundary metrics (optional)
        self._bnd_tp  = 0.0
        self._bnd_fp  = 0.0
        self._bnd_fn  = 0.0
        self._has_bnd = False

    def reset(self) -> None:
        self._matrix[:] = 0
        self._bnd_tp = self._bnd_fp = self._bnd_fn = 0.0
        self._has_bnd = False

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(
        self,
        pred_masks: torch.Tensor,          # [B, H, W] long  (argmax of logits)
        gt_masks: torch.Tensor,            # [B, H, W] long
        pred_boundary: torch.Tensor | None = None,  # [B, H, W] float probs ∈ [0,1]
        boundary_threshold: float = 0.5,
    ) -> None:
        pred_np = pred_masks.cpu().numpy().astype(np.int64).ravel()
        gt_np   = gt_masks.cpu().numpy().astype(np.int64).ravel()

        valid   = gt_np != self.ignore_index
        pred_np = pred_np[valid]
        gt_np   = gt_np[valid]

        # Clamp out-of-range predictions defensively
        pred_np = pred_np.clip(0, self.num_classes - 1)
        gt_np   = gt_np.clip(0, self.num_classes - 1)

        # Flatten to linear index for fast bincount
        flat = gt_np * self.num_classes + pred_np
        counts = np.bincount(flat, minlength=self.num_classes ** 2)
        self._matrix += counts.reshape(self.num_classes, self.num_classes)

        # Optional boundary F1
        if pred_boundary is not None:
            self._has_bnd = True
            bnd_pred = (pred_boundary.cpu() >= boundary_threshold).numpy().astype(np.int64)
            bnd_gt   = self._derive_boundary_gt(gt_masks).numpy().astype(np.int64)
            valid_b  = (gt_masks.cpu().numpy() != self.ignore_index).astype(np.int64)
            bnd_pred = (bnd_pred * valid_b).ravel()
            bnd_gt   = (bnd_gt   * valid_b).ravel()
            self._bnd_tp  += float((bnd_pred & bnd_gt).sum())
            self._bnd_fp  += float((bnd_pred & ~bnd_gt.astype(bool)).sum())
            self._bnd_fn  += float((~bnd_pred.astype(bool) & bnd_gt).sum())

    @staticmethod
    def _derive_boundary_gt(gt: torch.Tensor) -> torch.Tensor:
        """4-connectivity boundary map from integer mask [B, H, W] → [B, H, W]."""
        import torch.nn.functional as F
        pad = F.pad(gt.unsqueeze(1).float(), (1, 1, 1, 1), mode="replicate")
        dx  = (pad[:, :, 1:-1, :-2] != pad[:, :, 1:-1, 2:])
        dy  = (pad[:, :, :-2, 1:-1] != pad[:, :, 2:, 1:-1])
        return (dx | dy).squeeze(1).long()

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def compute(self) -> dict[str, float | dict[int, float]]:
        M = self._matrix.astype(np.float64)

        # Per-class IoU
        tp        = np.diag(M)
        row_sum   = M.sum(axis=1)   # predicted as class c
        col_sum   = M.sum(axis=0)   # ground-truth class c
        union     = row_sum + col_sum - tp

        iou_per_class = np.where(union > 0, tp / union.clip(min=1e-12), np.nan)
        present       = ~np.isnan(iou_per_class)
        mean_iou      = float(np.nanmean(iou_per_class))

        # Pixel accuracy
        pixel_acc    = float(tp.sum() / M.sum().clip(min=1))

        # Per-class accuracy (mean accuracy)
        cls_acc      = np.where(row_sum > 0, tp / row_sum.clip(min=1e-12), np.nan)
        mean_acc     = float(np.nanmean(cls_acc))

        per_class_iou = {
            cls: float(iou_per_class[cls])
            for cls in range(self.num_classes)
            if present[cls]
        }

        result: dict[str, float | dict[int, float]] = {
            "miou":         mean_iou,
            "pixel_acc":    pixel_acc,
            "mean_acc":     mean_acc,
            "per_class_iou": per_class_iou,
        }

        if self._has_bnd:
            prec = self._bnd_tp / max(self._bnd_tp + self._bnd_fp, 1)
            rec  = self._bnd_tp / max(self._bnd_tp + self._bnd_fn, 1)
            f1   = 2 * prec * rec / max(prec + rec, 1e-12)
            result["boundary_f1"]        = float(f1)
            result["boundary_precision"] = float(prec)
            result["boundary_recall"]    = float(rec)

        return result


# ---------------------------------------------------------------------------
# One-shot evaluation
# ---------------------------------------------------------------------------

def evaluate_segmentation(
    all_preds: list[dict[str, torch.Tensor]],
    all_targets: list[dict[str, torch.Tensor]],
    num_classes: int,
    ignore_index: int = -1,
    boundary_threshold: float = 0.5,
) -> dict[str, float | dict[int, float]]:
    """Compute segmentation metrics over a full dataset.

    Parameters
    ----------
    all_preds   : list of dicts with keys 'mask' [H,W] long and optionally
                  'boundary' [H,W] float prob.
    all_targets : list of dicts with key 'mask' [H,W] long.
    """
    acc = SegMetricAccumulator(num_classes=num_classes, ignore_index=ignore_index)
    for preds, targets in zip(all_preds, all_targets):
        pred_mask = preds["mask"].unsqueeze(0)
        gt_mask   = targets["mask"].unsqueeze(0)
        bnd       = preds.get("boundary")
        if bnd is not None:
            bnd = bnd.unsqueeze(0)
        acc.update(pred_mask, gt_mask, pred_boundary=bnd,
                   boundary_threshold=boundary_threshold)
    return acc.compute()


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

def print_seg_results(
    metrics: dict[str, float | dict[int, float]],
    class_names: list[str] | None = None,
) -> None:
    """Print a formatted segmentation results table."""
    print("\n" + "=" * 70)
    print(f"{'Class':<24} {'IoU':>8}")
    print("-" * 70)

    per_class: dict[int, float] = metrics.get("per_class_iou", {})  # type: ignore[assignment]
    num_cls = max(
        len(class_names or []),
        max(per_class.keys(), default=-1) + 1,
    )
    iou_vals = []
    for cls_id in range(num_cls):
        name = (class_names[cls_id] if class_names and cls_id < len(class_names)
                else str(cls_id))
        iou  = per_class.get(cls_id, float("nan"))
        iou_vals.append(iou)
        iou_str = f"{iou:.4f}" if not np.isnan(iou) else "  n/a"
        print(f"  {name:<22} {iou_str:>8}")

    print("-" * 70)
    print(f"  {'mIoU':<22} {float(metrics['miou']):>8.4f}")
    print(f"  {'Pixel Acc':<22} {float(metrics['pixel_acc']):>8.4f}")
    print(f"  {'Mean Acc':<22} {float(metrics['mean_acc']):>8.4f}")

    if "boundary_f1" in metrics:
        print(
            f"  {'Boundary F1':<22} {float(metrics['boundary_f1']):>8.4f}  "
            f"(P={float(metrics['boundary_precision']):.3f} "
            f"R={float(metrics['boundary_recall']):.3f})"
        )

    print("=" * 70)
