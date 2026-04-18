"""DenseSeg: PRISM-based dense segmentation model.

Architecture overview
---------------------

    Input image (H × W × 3)
          │
    ┌─────▼───────────────────────────────────────────────────────┐
    │  PRISMBackbone  (unchanged from DenseDet)                   │
    │  DisorderBottleneckBlock at every stage routes features      │
    │  between strip (texture) and local (smooth) paths.          │
    │  Outputs: P2(s4), P3(s8), P4(s16), P5(s32)                 │
    └──────┬──────────────┬───────────────┬──────────────┬────────┘
           │ skip         │ skip          │ skip         │ skip
    ┌──────▼──────────────▼───────────────▼──────────────▼────────┐
    │  Disorder-Guided Adaptive Decoder (DGAD)                    │
    │                                                              │
    │  lat5 → DGDB → SkipFusion(lat4, d5) → DGDB                 │
    │               → SkipFusion(lat3, d4) → DGDB                 │
    │               → SkipFusion(lat2, d3) → DGDB → aggregate     │
    │                                                              │
    │  DGDB: disorder gate routes per-pixel to strip or context   │
    └─────────────────────────────────┬────────────────────────────┘
                                      │ decode feature (s4)
    ┌─────────────────────────────────▼────────────────────────────┐
    │  SegHead (selectable)                                        │
    │  ber_pfdr   : coarse → BER → PFDR → refined logits          │
    │  aerofusion: freq split → prototype snap → sparse refine    │
    │                both variants also emit auxiliary maps        │
    └─────────────────────────────────┬────────────────────────────┘
                                      │ ×4 bilinear upsample
                                 segmentation mask (H × W)

Novel contributions
-------------------
1. Disorder-Guided Adaptive Decoder (DGAD)
   The same analytical local-variance signal used to route features inside
   PRISMBackbone is reused at decode time.  Each DisorderGuidedDecodeBlock
   blends a strip (boundary-sensitive) and a dilated-context (semantic) path
   per pixel without any extra learned gate parameters.

2. Boundary Entropy Refinement (BER)
   After the coarse classification head a lightweight branch predicts
   boundary logits and combines them with per-pixel prediction entropy to
   form a spatial refinement gate.  Only uncertain / edge pixels receive
   the residual correction, keeping FLOPs low on easy interior regions.
   The boundary logits can also be supervised with GT boundaries derived
   from the segmentation labels (see DenseSegLoss).

3. Parameter-Free Detail Recycling (PFDR)
   A zero-parameter post-refinement stage reuses directional neighbouring
   class evidence only at uncertain, edge-rich, detail-heavy pixels.  The
   gate is built analytically from entropy, boundary probability, local
   disorder, and fixed Sobel edges, so the model gets an extra thin/small
   object booster without adding trainable weights.

4. AeroFusion Synergy Head (optional)
   A frequency-split semantic head separates high-frequency kinematic cues
   from low-frequency region semantics, classifies pixels via prototype
   similarity, and spends extra connectivity refinement only on the top-k
   most uncertain pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from model.dense_blocks import ConvBNAct, DilatedContextBridge
from model.prism_backbone import PRISMBackbone
from model.seg_blocks import (
    AeroFusionSynergyHead,
    BoundaryEntropyRefinement,
    DisorderGuidedDecodeBlock,
    ParameterFreeDetailRecycling,
    SkipFusion,
)


# ---------------------------------------------------------------------------
# Variant registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SegVariantConfig:
    decode_channels: int


SEG_VARIANTS: dict[str, SegVariantConfig] = {
    "tiny":  SegVariantConfig(decode_channels=96),
    "small": SegVariantConfig(decode_channels=128),
    "base":  SegVariantConfig(decode_channels=192),
}


# ---------------------------------------------------------------------------
# Disorder-Guided Adaptive Decoder (DGAD)
# ---------------------------------------------------------------------------

class DenseSegDecoder(nn.Module):
    """Top-down decoder with disorder-guided feature routing.

    Progressively upsamples P5 → P4 → P3 → P2 while fusing encoder
    skip connections.  Each level applies a DisorderGuidedDecodeBlock that
    directs high-disorder (textured) regions through the strip path and
    smooth regions through the dilated-context path.

    Parameters
    ----------
    backbone_channels : (C2, C3, C4, C5) output channel widths from backbone
    decode_channels   : unified channel width throughout the decoder
    strip_k           : asymmetric strip kernel size (default 7)
    """

    def __init__(
        self,
        backbone_channels: tuple[int, int, int, int],
        decode_channels: int,
        strip_k: int = 7,
    ) -> None:
        super().__init__()
        c2, c3, c4, c5 = backbone_channels
        d = decode_channels

        # 1×1 lateral projections align backbone widths → decode width
        self.lat5 = ConvBNAct(c5, d, kernel_size=1)
        self.lat4 = ConvBNAct(c4, d, kernel_size=1)
        self.lat3 = ConvBNAct(c3, d, kernel_size=1)
        self.lat2 = ConvBNAct(c2, d, kernel_size=1)

        # Encoder–decoder skip fusions
        self.fuse4 = SkipFusion(d, d, d)
        self.fuse3 = SkipFusion(d, d, d)
        self.fuse2 = SkipFusion(d, d, d)

        # Disorder-guided processing at each level
        self.dgdb5 = DisorderGuidedDecodeBlock(d, strip_k=strip_k)
        self.dgdb4 = DisorderGuidedDecodeBlock(d, strip_k=strip_k)
        self.dgdb3 = DisorderGuidedDecodeBlock(d, strip_k=strip_k)
        self.dgdb2 = DisorderGuidedDecodeBlock(d, strip_k=strip_k)

        # Final context aggregation at P2 resolution
        self.aggregate = nn.Sequential(
            ConvBNAct(d, d),
            DilatedContextBridge(d),
        )

    def forward(self, backbone_features: tuple[torch.Tensor, ...]) -> torch.Tensor:
        p2, p3, p4, p5 = backbone_features

        # Lateral projections
        lat2 = self.lat2(p2)
        lat3 = self.lat3(p3)
        lat4 = self.lat4(p4)
        lat5 = self.lat5(p5)

        # Top-down path with disorder-guided decode blocks
        d5 = self.dgdb5(lat5)
        d4 = self.dgdb4(self.fuse4(lat4, d5))
        d3 = self.dgdb3(self.fuse3(lat3, d4))
        d2 = self.dgdb2(self.fuse2(lat2, d3))

        return self.aggregate(d2)


# ---------------------------------------------------------------------------
# Segmentation head
# ---------------------------------------------------------------------------

class SegHead(nn.Module):
    """Selectable semantic head: either BER/PFDR or AeroFusion.

    Outputs
    -------
    coarse   : initial per-pixel class logits [B, C, H, W]
    refined  : final per-pixel class logits [B, C, H, W]
    boundary : auxiliary boundary logits [B, 1, H, W]
    detail_gate : refinement activity map [B, 1, H, W]
    """

    def __init__(
        self,
        channels: int,
        num_classes: int,
        head_type: str = "ber_pfdr",
        use_pfdr: bool = True,
        hidden_channels: int | None = None,
        top_k_percent: float = 0.1,
    ) -> None:
        super().__init__()
        self.head_type = str(head_type)
        self.use_pfdr = bool(use_pfdr)

        if self.head_type == "ber_pfdr":
            self.coarse_head = nn.Sequential(
                ConvBNAct(channels, channels),
                nn.Conv2d(channels, num_classes, kernel_size=1),
            )
            self.ber = BoundaryEntropyRefinement(channels, num_classes)
            self.pfdr = ParameterFreeDetailRecycling()
            nn.init.constant_(self.coarse_head[-1].bias, -2.0)  # type: ignore[index]
        elif self.head_type == "aerofusion":
            self.aerofusion = AeroFusionSynergyHead(
                in_channels=channels,
                num_classes=num_classes,
                hidden_channels=hidden_channels,
                top_k_percent=top_k_percent,
            )
        else:
            raise ValueError(
                f"Unknown head_type '{self.head_type}'. Expected 'ber_pfdr' or 'aerofusion'."
            )

    def forward(
        self, features: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if self.head_type == "aerofusion":
            return self.aerofusion(features)

        coarse = self.coarse_head(features)
        refined, boundary = self.ber(features, coarse)
        if self.use_pfdr:
            refined, detail_gate = self.pfdr(features, refined, boundary)
        else:
            detail_gate = refined.new_zeros((refined.shape[0], 1, refined.shape[2], refined.shape[3]))
        return {
            "coarse": coarse,
            "refined": refined,
            "boundary": boundary,
            "detail_gate": detail_gate,
        }


# ---------------------------------------------------------------------------
# DenseSeg
# ---------------------------------------------------------------------------

class DenseSeg(nn.Module):
    """Lightweight dense segmentation model built on PRISMBackbone.

    Parameters
    ----------
    num_classes   : number of semantic categories
    variant       : model size – "tiny" | "small" | "base"
    backbone_dims : per-stage channel widths (4 values)
    backbone_depths : number of DisorderBottleneckBlocks per stage (4 values)
    use_gradient_checkpointing : trade memory for compute in the backbone
    """

    def __init__(
        self,
        num_classes: int,
        variant: str = "small",
        backbone_dims: tuple[int, int, int, int] = (16, 32, 64, 128),
        backbone_depths: tuple[int, int, int, int] = (2, 2, 4, 2),
        use_gradient_checkpointing: bool = False,
        head_type: str = "ber_pfdr",
        head_hidden_channels: int | None = None,
        head_top_k_percent: float = 0.1,
        use_pfdr: bool = True,
    ) -> None:
        super().__init__()
        if variant not in SEG_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. Expected one of {sorted(SEG_VARIANTS)}."
            )

        cfg = SEG_VARIANTS[variant]
        self.num_classes = int(num_classes)
        self.variant     = variant
        self.head_type   = str(head_type)
        self.head_hidden_channels = head_hidden_channels
        self.head_top_k_percent = float(head_top_k_percent)
        self.use_pfdr    = bool(use_pfdr)

        self.backbone = PRISMBackbone(
            dims=backbone_dims,
            depths=backbone_depths,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
        self.decoder = DenseSegDecoder(
            backbone_channels=self.backbone.channels,
            decode_channels=cfg.decode_channels,
        )
        self.head = SegHead(
            cfg.decode_channels,
            self.num_classes,
            head_type=self.head_type,
            use_pfdr=self.use_pfdr,
            hidden_channels=self.head_hidden_channels,
            top_k_percent=self.head_top_k_percent,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return a dict with keys: coarse, refined, boundary, detail_gate, image_size.

        All spatial outputs are upsampled to the input image resolution
        (bilinear, align_corners=False).
        """
        H, W = images.shape[-2:]
        features   = self.backbone(images)          # (P2, P3, P4, P5)
        decode_out = self.decoder(features)          # [B, D, H/4, W/4]
        head_out   = self.head(decode_out)

        # Upsample every spatial tensor output to the input resolution.
        for key, value in list(head_out.items()):
            if not isinstance(value, torch.Tensor) or value.dim() != 4:
                continue
            if value.shape[-2:] == (H, W):
                continue
            mode = "nearest" if key in {"uncertain_mask"} else "bilinear"
            kwargs = {} if mode == "nearest" else {"align_corners": False}
            head_out[key] = F.interpolate(value, size=(H, W), mode=mode, **kwargs)

        head_out["image_size"] = (H, W)
        return head_out

    # ------------------------------------------------------------------
    # Inference helper
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        use_refined: bool = True,
    ) -> list[dict[str, torch.Tensor]]:
        """Return a list of per-image predictions.

        Each entry contains:
            mask     : [H, W] long tensor of predicted class indices
            probs    : [C, H, W] softmax probabilities (refined logits)
            boundary : [H, W] float tensor, sigmoid boundary probability
            detail_gate : [H, W] float tensor, PFDR activation map
        """
        was_training = self.training
        self.eval()
        outputs = self(images)
        logits  = outputs["refined"] if use_refined else outputs["coarse"]
        probs   = logits.softmax(dim=1)
        masks   = logits.argmax(dim=1)

        results = [
            {
                "mask":     masks[i],
                "probs":    probs[i],
                "boundary": outputs["boundary"][i].squeeze(0).sigmoid(),
                "detail_gate": outputs["detail_gate"][i].squeeze(0),
                **(
                    {"skeleton": outputs["skeleton_logits"][i].squeeze(0).sigmoid()}
                    if "skeleton_logits" in outputs else {}
                ),
                **(
                    {"uncertain_mask": outputs["uncertain_mask"][i].squeeze(0)}
                    if "uncertain_mask" in outputs else {}
                ),
            }
            for i in range(images.shape[0])
        ]
        if was_training:
            self.train()
        return results

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def param_count(self) -> dict[str, int]:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    def enable_gradient_checkpointing(self) -> None:
        self.backbone.enable_gradient_checkpointing()


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = DenseSeg(num_classes=6, variant="small")
    model.eval()
    images = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out  = model(images)
        preds = model.predict(images)

    print("Output keys         :", list(out.keys()))
    print("Coarse logits shape :", out["coarse"].shape)
    print("Refined logits shape:", out["refined"].shape)
    print("Boundary shape      :", out["boundary"].shape)
    print("Detail gate shape   :", out["detail_gate"].shape)
    print("Pred mask shape     :", preds[0]["mask"].shape)
    print("Params              :", model.param_count())
