"""Loss function for DenseSeg.

Combined loss
-------------
L = λ_ce   · CrossEntropy(refined, y)
  + λ_dice  · Dice(refined, y)
  + λ_bnd   · BCE(boundary_logit, boundary_GT)
  + λ_coarse· CrossEntropy(coarse, y)          [auxiliary, decayed during training]

boundary_GT is derived analytically from the segmentation labels by detecting
locations where horizontally or vertically adjacent pixels have different
class indices (4-connectivity).  No extra annotation is needed.

DiceLogLoss
-----------
A numerically stable log-dice variant is available alongside the standard
soft-dice.  Log-dice penalises confident wrong predictions more strongly,
which is useful when boundary pixels are a tiny fraction of the image.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass
class SegLossOutput:
    total:    torch.Tensor
    ce:       torch.Tensor
    dice:     torch.Tensor
    boundary: torch.Tensor
    coarse:   torch.Tensor


# ---------------------------------------------------------------------------
# Soft-Dice loss
# ---------------------------------------------------------------------------

def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    smooth: float = 1.0,
    ignore_index: int = -1,
    log_loss: bool = False,
) -> torch.Tensor:
    """Per-class soft-Dice loss, macro-averaged over present classes.

    Parameters
    ----------
    logits      : [B, C, H, W] raw classification logits
    targets     : [B, H, W] integer class labels
    num_classes : C
    smooth      : Laplace smoothing term
    ignore_index: pixels with this label are excluded
    log_loss    : if True, return -log(dice) (log-Dice variant)
    """
    valid = (targets != ignore_index).view(-1)
    probs = logits.softmax(dim=1)                   # [B, C, H, W]
    # Flatten spatial dims → [B*H*W, C]
    probs_flat = probs.permute(0, 2, 3, 1).reshape(-1, num_classes)
    targets_flat = targets.reshape(-1)

    probs_flat  = probs_flat[valid]
    targets_flat = targets_flat[valid]

    dice_sum   = probs_flat.new_tensor(0.0)
    class_count = 0

    for cls in range(num_classes):
        gt  = (targets_flat == cls).float()
        if gt.sum() == 0:
            continue
        p            = probs_flat[:, cls]
        intersection = (p * gt).sum()
        cardinality  = p.sum() + gt.sum()
        dice_score   = (2.0 * intersection + smooth) / (cardinality + smooth)
        if log_loss:
            dice_sum = dice_sum + (-torch.log(dice_score.clamp(min=1e-7)))
        else:
            dice_sum = dice_sum + (1.0 - dice_score)
        class_count += 1

    return dice_sum / max(class_count, 1)


# ---------------------------------------------------------------------------
# Boundary loss
# ---------------------------------------------------------------------------

def boundary_bce_loss(
    boundary_logits: torch.Tensor,    # [B, 1, H, W]
    seg_targets: torch.Tensor,        # [B, H, W] integer class labels
    ignore_index: int = -1,
    pos_weight_scale: float = 3.0,
) -> torch.Tensor:
    """Binary cross-entropy on analytically derived boundary GT.

    Boundary pixels are defined as locations where at least one of the four
    4-connected neighbours belongs to a different class.  A positive-class
    weight is applied because boundaries are a small minority of pixels.
    """
    with torch.no_grad():
        valid = (seg_targets != ignore_index)

        # Detect horizontal and vertical transitions
        pad   = F.pad(seg_targets.unsqueeze(1).float(), (1, 1, 1, 1), mode="replicate")
        dx    = (pad[:, :, 1:-1, :-2] != pad[:, :, 1:-1, 2:])
        dy    = (pad[:, :, :-2, 1:-1] != pad[:, :, 2:, 1:-1])
        bnd_gt = ((dx | dy).squeeze(1) & valid).float()           # [B, H, W]

        # Ignore pixels where either neighbour is the ignore index
        bnd_gt[~valid] = 0.0

        # Dynamic positive weight
        n_pos = bnd_gt.sum().clamp(min=1)
        n_tot = valid.float().sum().clamp(min=1)
        pos_w = (n_tot / n_pos).clamp(max=50.0) * pos_weight_scale
        pw    = torch.full_like(bnd_gt, fill_value=float(pos_w))

    return F.binary_cross_entropy_with_logits(
        boundary_logits.squeeze(1),
        bnd_gt,
        weight=valid.float(),
        pos_weight=pw,
        reduction="sum",
    ) / valid.float().sum().clamp(min=1)


# ---------------------------------------------------------------------------
# Main loss module
# ---------------------------------------------------------------------------

class DenseSegLoss(nn.Module):
    """Combined segmentation loss for DenseSeg.

    Parameters
    ----------
    num_classes       : number of semantic classes
    ignore_index      : label value to ignore (typically 255 or -1)
    ce_weight         : weight for cross-entropy on refined logits
    dice_weight       : weight for soft-dice on refined logits
    boundary_weight   : weight for boundary BCE loss
    coarse_weight     : weight for auxiliary CE on coarse logits
    label_smoothing   : CE label smoothing factor
    log_dice          : use log-Dice instead of standard Dice
    pos_weight_scale  : extra multiplier for boundary positive weight
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = -1,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        boundary_weight: float = 0.5,
        coarse_weight: float = 0.4,
        label_smoothing: float = 0.0,
        log_dice: bool = False,
        pos_weight_scale: float = 3.0,
    ) -> None:
        super().__init__()
        self.num_classes       = int(num_classes)
        self.ignore_index      = int(ignore_index)
        self.ce_weight         = float(ce_weight)
        self.dice_weight       = float(dice_weight)
        self.boundary_weight   = float(boundary_weight)
        self.coarse_weight     = float(coarse_weight)
        self.label_smoothing   = float(label_smoothing)
        self.log_dice          = bool(log_dice)
        self.pos_weight_scale  = float(pos_weight_scale)

    # ------------------------------------------------------------------

    def _resize_targets(
        self,
        targets: torch.Tensor,
        size: tuple[int, int],
    ) -> torch.Tensor:
        if targets.shape[-2:] == size:
            return targets
        return F.interpolate(
            targets.unsqueeze(1).float(), size=size, mode="nearest"
        ).squeeze(1).long()

    # ------------------------------------------------------------------

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,              # [B, H, W] integer class labels
    ) -> SegLossOutput:
        """Compute the combined loss.

        Parameters
        ----------
        outputs : model output dict (keys: refined, coarse, boundary)
        targets : ground-truth segmentation map [B, H, W]
        """
        refined  = outputs["refined"]    # [B, C, H, W]
        coarse   = outputs["coarse"]     # [B, C, H, W]
        boundary = outputs["boundary"]   # [B, 1, H, W]

        H, W = refined.shape[-2:]
        tgt  = self._resize_targets(targets, (H, W))

        # Primary cross-entropy
        ce = F.cross_entropy(
            refined, tgt,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )

        # Soft-Dice (or log-Dice)
        dice = soft_dice_loss(
            refined, tgt,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            log_loss=self.log_dice,
        )

        # Boundary
        bnd = boundary_bce_loss(
            boundary, tgt,
            ignore_index=self.ignore_index,
            pos_weight_scale=self.pos_weight_scale,
        )

        # Auxiliary coarse loss (helps gradient flow to early decoder layers)
        coarse_ce = F.cross_entropy(
            coarse, tgt,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )

        total = (
            self.ce_weight       * ce
            + self.dice_weight   * dice
            + self.boundary_weight * bnd
            + self.coarse_weight * coarse_ce
        )

        return SegLossOutput(
            total=total,
            ce=ce,
            dice=dice,
            boundary=bnd,
            coarse=coarse_ce,
        )

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"num_classes={self.num_classes}, "
            f"ce={self.ce_weight}, dice={self.dice_weight}, "
            f"boundary={self.boundary_weight}, coarse={self.coarse_weight})"
        )
