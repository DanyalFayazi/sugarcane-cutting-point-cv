"""Lightweight edge-ready PyTorch CNN for sugarcane base bounding box & cutting-point detection."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class ConvBlock(nn.Module):
    """Residual-ready Conv2d + BatchNorm + SiLU downsampling block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CuttingPointDetectorNet(nn.Module):
    """Multi-task CNN predicting stalk-base bounding box [cx, cy, w, h] and cutting point [x, y].

    Uses coordinate-preserving Spatial Soft-Argmax alongside global context so exact pixel
    localization of the soil-stalk interface is preserved without heavy Transformer overhead.
    """

    def __init__(self, base_ch: int = 24) -> None:
        super().__init__()
        self.stem = ConvBlock(3, base_ch, stride=2)              # 128x128
        self.stage2 = ConvBlock(base_ch, base_ch * 2, stride=2)  # 64x64
        self.stage3 = ConvBlock(base_ch * 2, base_ch * 4, stride=2)  # 32x32
        self.stage4 = ConvBlock(base_ch * 4, base_ch * 6, stride=2)  # 16x16

        # Spatial attention heatmap for exact cutting-point localization (16x16)
        self.kp_heatmap = nn.Conv2d(base_ch * 6, 1, kernel_size=1)

        # Keypoint-anchored bounding box head: predicts [dx, dy] offset from cutting point + [w, h]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.bbox_offset_head = nn.Sequential(
            nn.Linear(base_ch * 6 + 2, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.bbox_size_head = nn.Sequential(
            nn.Linear(base_ch * 6 + 2, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
            nn.Sigmoid(),
        )
        self.kp_refine = nn.Sequential(
            nn.Linear(base_ch * 6 + 2, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 2),
            nn.Tanh(),
        )

    def _spatial_soft_argmax(self, logits: torch.Tensor) -> torch.Tensor:
        """Differentiable 2D soft-argmax returning normalized (x, y) in [0, 1]."""
        b, _, h, w = logits.shape
        probs = torch.softmax(logits.view(b, -1), dim=-1).view(b, h, w)
        xs = torch.linspace(0.0, 1.0, w, device=logits.device, dtype=logits.dtype)
        ys = torch.linspace(0.0, 1.0, h, device=logits.device, dtype=logits.dtype)
        exp_x = (probs.sum(dim=1) * xs).sum(dim=-1)
        exp_y = (probs.sum(dim=2) * ys).sum(dim=-1)
        return torch.stack([exp_x, exp_y], dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.stage4(self.stage3(self.stage2(self.stem(x))))
        coarse_kp = self._spatial_soft_argmax(self.kp_heatmap(feat))
        pooled = self.pool(feat).flatten(1)
        fused = torch.cat([pooled, coarse_kp], dim=-1)

        kp_delta = 0.08 * self.kp_refine(fused)
        pred_kp = torch.clamp(coarse_kp + kp_delta, 0.0, 1.0)
        box_center = torch.clamp(pred_kp + 0.12 * self.bbox_offset_head(fused), 0.0, 1.0)
        box_wh = 0.08 + 0.45 * self.bbox_size_head(fused)
        pred_bbox = torch.cat([box_center, box_wh], dim=-1)
        return pred_bbox, pred_kp


def compute_detection_loss(
    pred_bbox: torch.Tensor,
    pred_kp: torch.Tensor,
    target_bbox: torch.Tensor,
    target_kp: torch.Tensor,
) -> torch.Tensor:
    """Joint multi-task loss emphasizing cutting-point vertical accuracy for blade control."""
    loss_bbox = nn.functional.smooth_l1_loss(pred_bbox, target_bbox, beta=0.05)
    loss_kp = nn.functional.smooth_l1_loss(pred_kp, target_kp, beta=0.02)
    return 1.0 * loss_bbox + 2.5 * loss_kp


def compute_bbox_iou(pred_cxcywh: np.ndarray, true_cxcywh: np.ndarray) -> np.ndarray:
    """Compute element-wise IoU for arrays of normalized [cx, cy, w, h] boxes."""
    px1 = pred_cxcywh[:, 0] - pred_cxcywh[:, 2] / 2.0
    py1 = pred_cxcywh[:, 1] - pred_cxcywh[:, 3] / 2.0
    px2 = pred_cxcywh[:, 0] + pred_cxcywh[:, 2] / 2.0
    py2 = pred_cxcywh[:, 1] + pred_cxcywh[:, 3] / 2.0

    tx1 = true_cxcywh[:, 0] - true_cxcywh[:, 2] / 2.0
    ty1 = true_cxcywh[:, 1] - true_cxcywh[:, 3] / 2.0
    tx2 = true_cxcywh[:, 0] + true_cxcywh[:, 2] / 2.0
    ty2 = true_cxcywh[:, 1] + true_cxcywh[:, 3] / 2.0

    ix1 = np.maximum(px1, tx1)
    iy1 = np.maximum(py1, ty1)
    ix2 = np.minimum(px2, tx2)
    iy2 = np.minimum(py2, ty2)

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_p = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
    area_t = np.maximum(0.0, tx2 - tx1) * np.maximum(0.0, ty2 - ty1)
    return inter / np.maximum(area_p + area_t - inter, 1e-6)
