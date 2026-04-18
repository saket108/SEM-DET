"""Novel building blocks for DenseSeg segmentation model.

Novel contributions
-------------------
DisorderGuidedDecodeBlock (DGDB)
    Extends the backbone's analytical texture-disorder routing philosophy
    into the decoder.  At each decode level a local-variance map (computed
    on the skip feature) gates between two spatial paths:
        • Strip path  – sequential 1×K / K×1 depthwise convolutions that are
          sensitive to oriented edges and fine structure (high-disorder pixels).
        • Context path – DilatedContextBridge with multi-scale receptive fields
          that integrates surrounding semantics (low-disorder / smooth pixels).
    The gate is parameter-free (pure signal analysis), so the routing adapts
    automatically without extra learned weights.

BoundaryEntropyRefinement (BER)
    Uses prediction entropy as a free boundary prior.  High-entropy pixels
    (uncertain, near class transitions) receive targeted residual refinement
    from a lightweight branch conditioned on both the feature map and a
    learned boundary logit.  The gate = σ(boundary_logit + λ·entropy_norm),
    so uncertain regions get more correction while easy interior pixels
    are left unchanged.  The auxiliary boundary logit can also be supervised
    with a GT boundary map derived from the segmentation labels.

ParameterFreeDetailRecycling (PFDR)
    A zero-parameter post-refinement stage for small / thin structures.
    It combines four analytical cues already available at inference time:
        • prediction entropy,
        • boundary probability,
        • decoder-feature local disorder,
        • fixed Sobel edge magnitude on the class-probability volume.
    Those cues build a spatial gate that activates only on uncertain,
    detail-rich pixels.  At those locations, class evidence is recycled from
    horizontal, vertical, and diagonal neighbours using directional max
    support.  No additional trainable weights are introduced.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from model.dense_blocks import ConvBNAct, DilatedContextBridge, SpatialChannelGate


# ---------------------------------------------------------------------------
# Shared utility
# ---------------------------------------------------------------------------

def _group_count(channels: int, max_groups: int = 32) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def _local_disorder(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Spatial local-variance map normalised to [0, 1].

    Identical formula to PRISMBackbone._local_disorder; reproduced here so
    the decoder does not import from the backbone module.
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        pad = kernel_size // 2
        mu = F.avg_pool2d(xf, kernel_size, stride=1, padding=pad, count_include_pad=False)
        mu2 = F.avg_pool2d(xf.pow(2), kernel_size, stride=1, padding=pad, count_include_pad=False)
        var = (mu2 - mu.pow(2)).clamp(min=0.0)
        disorder = var.mean(dim=1, keepdim=True)
        mean_d = disorder.mean(dim=(2, 3), keepdim=True).clamp(min=1e-8)
        score = disorder / mean_d - 1.0
    return torch.sigmoid(score.to(dtype=x.dtype))


# ---------------------------------------------------------------------------
# DisorderGuidedDecodeBlock
# ---------------------------------------------------------------------------

class _StripPath(nn.Module):
    """Sequential 1×K then K×1 depthwise convolutions (boundary-sensitive)."""

    def __init__(self, channels: int, strip_k: int = 7) -> None:
        super().__init__()
        g = _group_count(channels)
        self.dw_h = nn.Conv2d(channels, channels, (1, strip_k),
                               padding=(0, strip_k // 2), groups=channels, bias=False)
        self.dw_v = nn.Conv2d(channels, channels, (strip_k, 1),
                               padding=(strip_k // 2, 0), groups=channels, bias=False)
        self.norm_h = nn.GroupNorm(g, channels)
        self.norm_v = nn.GroupNorm(g, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.norm_h(self.dw_h(x)))
        return F.gelu(self.norm_v(self.dw_v(x)))


class DisorderGuidedDecodeBlock(nn.Module):
    """Decoder block that routes features by local texture complexity.

    Parameters
    ----------
    channels    : feature map width (in and out)
    strip_k     : kernel length for the strip path
    disorder_k  : kernel size for the local variance computation
    """

    def __init__(
        self,
        channels: int,
        strip_k: int = 7,
        disorder_k: int = 3,
    ) -> None:
        super().__init__()
        self.disorder_k = disorder_k

        # High-disorder path: strip convolutions capture edge / boundary detail
        self.strip = _StripPath(channels, strip_k=strip_k)

        # Low-disorder path: dilated multi-scale context
        self.context = DilatedContextBridge(channels)

        # Mix and residual
        self.fuse = ConvBNAct(channels, channels, kernel_size=1)
        self.layer_scale = nn.Parameter(torch.full((channels, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate ∈ [0,1]: 1 = high disorder → strip path, 0 = smooth → context path
        gate = _local_disorder(x, self.disorder_k)
        mixed = gate * self.strip(x) + (1.0 - gate) * self.context(x)
        return x + self.layer_scale * self.fuse(mixed)


# ---------------------------------------------------------------------------
# SkipFusion (encoder↔decoder alignment)
# ---------------------------------------------------------------------------

class SkipFusion(nn.Module):
    """Fuse an upsampled decoder tensor with an encoder skip connection.

    Both inputs are projected to *out_channels*, concatenated and refined.
    A SpatialChannelGate selects which spatial positions and channels to
    emphasise after fusion.
    """

    def __init__(
        self,
        skip_channels: int,
        decode_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.skip_proj   = ConvBNAct(skip_channels,   out_channels, kernel_size=1)
        self.decode_proj = ConvBNAct(decode_channels, out_channels, kernel_size=1)
        self.fuse  = ConvBNAct(out_channels * 2, out_channels)
        self.gate  = SpatialChannelGate(out_channels)

    def forward(self, skip: torch.Tensor, decode: torch.Tensor) -> torch.Tensor:
        decode = F.interpolate(decode, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        fused  = self.fuse(torch.cat([self.skip_proj(skip), self.decode_proj(decode)], dim=1))
        return self.gate(fused)


# ---------------------------------------------------------------------------
# BoundaryEntropyRefinement
# ---------------------------------------------------------------------------

class BoundaryEntropyRefinement(nn.Module):
    """Boundary-focused residual sharpening via prediction entropy.

    Forward pass
    ------------
    1. Compute per-pixel prediction entropy H from *coarse* logits (no-grad).
    2. Run a lightweight branch to predict a boundary logit B from features.
    3. Refinement gate: G = σ(B + λ·H_norm)   ∈ [0, 1]
       High-entropy / predicted-boundary pixels → G ≈ 1 → full residual.
       Confident interior pixels               → G ≈ 0 → no change.
    4. refined = coarse + G * residual(features ∥ G)

    Returns
    -------
    refined_logits  : [B, C, H, W]  final per-pixel class logits
    boundary_logits : [B, 1, H, W]  auxiliary boundary predictions for loss
    """

    def __init__(self, channels: int, num_classes: int) -> None:
        super().__init__()
        half = max(channels // 2, 16)

        # Boundary predictor (lightweight)
        self.boundary_head = nn.Sequential(
            ConvBNAct(channels, half),
            nn.Conv2d(half, 1, kernel_size=1),
        )

        # Refinement conditioned on features + gate
        self.refine_head = nn.Sequential(
            ConvBNAct(channels + 1, channels),
            ConvBNAct(channels, half),
            nn.Conv2d(half, num_classes, kernel_size=1),
        )

        # Learnable entropy temperature
        self.entropy_scale = nn.Parameter(torch.ones(1))

        self._init_biases()

    def _init_biases(self) -> None:
        nn.init.constant_(self.boundary_head[-1].bias, 0.0)  # type: ignore[arg-type]
        nn.init.zeros_(self.refine_head[-1].weight)           # type: ignore[index]
        nn.init.zeros_(self.refine_head[-1].bias)             # type: ignore[index]

    def forward(
        self,
        features: torch.Tensor,
        coarse_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # --- boundary logit (always computed for the auxiliary loss) ---
        boundary_logits = self.boundary_head(features)   # [B, 1, H, W]

        # --- entropy prior (detached: used only as a spatial hint) ---
        with torch.no_grad():
            probs = coarse_logits.detach().softmax(dim=1).clamp(min=1e-7)
            entropy = -(probs * probs.log()).sum(dim=1, keepdim=True)
            max_h   = torch.log(
                torch.tensor(float(coarse_logits.shape[1]), device=coarse_logits.device)
            ).clamp(min=1e-8)
            entropy_norm = (entropy / max_h).clamp(0.0, 1.0)

        # --- refinement gate ---
        gate = torch.sigmoid(boundary_logits + self.entropy_scale * entropy_norm)

        # --- residual correction at gated locations ---
        residual = self.refine_head(torch.cat([features, gate], dim=1))
        refined  = coarse_logits + gate * residual

        return refined, boundary_logits


# ---------------------------------------------------------------------------
# Parameter-Free Detail Recycling
# ---------------------------------------------------------------------------

class ParameterFreeDetailRecycling(nn.Module):
    """Zero-parameter thin/small-object booster for the final logits.

    The module does not introduce trainable weights.  It builds a detached
    gate from analytical cues, then reuses directional neighbourhood evidence
    already present in the refined logits.  This mainly helps where the model
    is uncertain but nearby pixels carry strong class support, which is a
    common failure mode for thin cracks, narrow scratches, and tiny defects.
    """

    def __init__(
        self,
        support_scale: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.support_scale = float(support_scale)
        self.eps = float(eps)

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0],
             [-2.0, 0.0, 2.0],
             [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0],
             [0.0, 0.0, 0.0],
             [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        # Non-persistent buffers keep old checkpoints loadable with strict mode.
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

    def _normalize_map(self, x: torch.Tensor) -> torch.Tensor:
        denom = x.amax(dim=(2, 3), keepdim=True).clamp(min=self.eps)
        return x / denom

    def _edge_strength(self, probs: torch.Tensor) -> torch.Tensor:
        channels = probs.shape[1]
        sobel_x = self.sobel_x.to(device=probs.device, dtype=probs.dtype).expand(channels, 1, 3, 3)
        sobel_y = self.sobel_y.to(device=probs.device, dtype=probs.dtype).expand(channels, 1, 3, 3)
        grad_x = F.conv2d(probs, sobel_x, padding=1, groups=channels)
        grad_y = F.conv2d(probs, sobel_y, padding=1, groups=channels)
        grad = (grad_x.square() + grad_y.square() + self.eps).sqrt()
        return self._normalize_map(grad.amax(dim=1, keepdim=True))

    @staticmethod
    def _shift_replicate(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        pad_left = max(dx, 0)
        pad_right = max(-dx, 0)
        pad_top = max(dy, 0)
        pad_bottom = max(-dy, 0)
        x_pad = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
        h, w = x.shape[-2:]
        y0 = pad_bottom
        x0 = pad_right
        return x_pad[:, :, y0:y0 + h, x0:x0 + w]

    def _directional_support(self, logits: torch.Tensor) -> torch.Tensor:
        horizontal = torch.maximum(
            self._shift_replicate(logits, 0, -1),
            self._shift_replicate(logits, 0, 1),
        )
        vertical = torch.maximum(
            self._shift_replicate(logits, -1, 0),
            self._shift_replicate(logits, 1, 0),
        )
        diag_main = torch.maximum(
            self._shift_replicate(logits, -1, -1),
            self._shift_replicate(logits, 1, 1),
        )
        diag_anti = torch.maximum(
            self._shift_replicate(logits, -1, 1),
            self._shift_replicate(logits, 1, -1),
        )
        neighbour_support = torch.maximum(
            torch.maximum(horizontal, vertical),
            torch.maximum(diag_main, diag_anti),
        )
        return torch.tanh((neighbour_support - logits).clamp(min=0.0))

    def forward(
        self,
        features: torch.Tensor,
        refined_logits: torch.Tensor,
        boundary_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            probs = refined_logits.detach().softmax(dim=1).clamp(min=1e-7)
            entropy = -(probs * probs.log()).sum(dim=1, keepdim=True)
            entropy = (entropy / max(math.log(max(probs.shape[1], 2)), self.eps)).clamp(0.0, 1.0)

            boundary_prob = boundary_logits.detach().sigmoid().clamp(0.0, 1.0)
            disorder = _local_disorder(features.detach())
            edge = self._edge_strength(probs)
            detail_gate = ((entropy + boundary_prob + disorder + edge) * 0.25).clamp(0.0, 1.0).square()

        recycled_support = self._directional_support(refined_logits)
        boosted_logits = refined_logits + self.support_scale * detail_gate * recycled_support
        return boosted_logits, detail_gate


# ---------------------------------------------------------------------------
# AeroFusion Synergy Head
# ---------------------------------------------------------------------------

class AeroFusionSynergyHead(nn.Module):
    """Frequency-split semantic head with prototype snapping and sparse refinement.

    This adapts the user-proposed head to the current repo contract:
        • keeps a semantic prototype branch for region reasoning,
        • keeps a kinematic branch for thin-structure cues,
        • adds an explicit boundary logit so the existing loss still applies,
        • exposes the top-k uncertainty mask through `detail_gate`.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_channels: int | None = None,
        top_k_percent: float = 0.1,
    ) -> None:
        super().__init__()
        hidden = int(hidden_channels or in_channels)
        if not 0.0 < float(top_k_percent) <= 1.0:
            raise ValueError("top_k_percent must be in (0, 1].")

        self.num_classes = int(num_classes)
        self.top_k_percent = float(top_k_percent)

        # Skeleton + direction + boundary
        self.kinematic_conv = nn.Sequential(
            ConvBNAct(in_channels, hidden),
            nn.Conv2d(hidden, 4, kernel_size=1),
        )

        # Low-frequency semantic branch
        self.semantic_conv = ConvBNAct(in_channels, hidden)
        self.prototypes = nn.Parameter(torch.randn(self.num_classes, hidden))

        # Context used only on uncertain pixels
        self.connectivity_conv = nn.Sequential(
            ConvBNAct(in_channels + 4 + self.num_classes, hidden),
            nn.Conv2d(hidden, self.num_classes, kernel_size=1),
        )

        nn.init.normal_(self.prototypes, mean=0.0, std=0.02)

    @staticmethod
    def frequency_split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        low_freq = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high_freq = x - low_freq
        return low_freq, high_freq

    def _uncertainty_mask(self, coarse_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = coarse_logits.softmax(dim=1).clamp(min=1e-8)
        entropy = -(probs * probs.log()).sum(dim=1, keepdim=True)

        batch, _, height, width = entropy.shape
        total_pixels = height * width
        k_pixels = min(max(int(round(total_pixels * self.top_k_percent)), 1), total_pixels)

        entropy_flat = entropy.view(batch, -1)
        threshold = torch.topk(entropy_flat, k_pixels, dim=1).values[:, -1]
        threshold = threshold.view(batch, 1, 1, 1)
        mask = (entropy >= threshold).to(dtype=coarse_logits.dtype)
        return entropy, mask

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        low_freq_feats, high_freq_feats = self.frequency_split(features)

        kinematic_out = self.kinematic_conv(high_freq_feats)
        skeleton_logits = kinematic_out[:, 0:1]
        direction_field = kinematic_out[:, 1:3]
        boundary_logits = kinematic_out[:, 3:4]

        semantic_feats = self.semantic_conv(low_freq_feats)
        norm_semantic = F.normalize(semantic_feats, p=2, dim=1)
        norm_prototypes = F.normalize(self.prototypes, p=2, dim=1)
        prototype_logits = torch.einsum("bchw,kc->bkhw", norm_semantic, norm_prototypes)

        # The original broadcast addition would not change class ranking.
        # Use the skeleton branch as a spatial confidence amplifier instead.
        skeleton_gate = skeleton_logits.sigmoid()
        coarse_logits = prototype_logits * (1.0 + skeleton_gate)

        entropy, uncertain_mask = self._uncertainty_mask(coarse_logits)
        concat_context = torch.cat([features, kinematic_out, coarse_logits], dim=1)
        refinement_logits = self.connectivity_conv(concat_context)
        final_logits = coarse_logits + uncertain_mask * (refinement_logits - coarse_logits)

        return {
            "coarse": coarse_logits,
            "refined": final_logits,
            "boundary": boundary_logits,
            "detail_gate": uncertain_mask,
            "uncertain_mask": uncertain_mask,
            "entropy": entropy,
            "skeleton_logits": skeleton_logits,
            "direction_field": direction_field,
            "prototype_logits": prototype_logits,
        }
