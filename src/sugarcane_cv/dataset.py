"""Configurable low-light night-time sugarcane harvesting benchmark dataset generator.

Note: Original field camera footage collected on commercial harvesters in Khuzestan is proprietary.
This module provides a physically modeled low-light synthetic benchmark (uneven soil ridge,
segmented stalks with internodes, dry leaf trash, LED floodlight cone, harvest dust, glare,
and CMOS noise) so the full OpenCV + PyTorch + Kalman pipeline is reproducible end-to-end.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from sugarcane_cv.preprocessing import NightLightPreprocessor

REGIMES = ("clear_night", "heavy_dust", "led_glare", "leaning_row")

# Camera calibration scale: 1 pixel vertical at base-cutter focal plane ≈ 0.25 cm
CM_PER_PIXEL = 0.25


@dataclass(frozen=True)
class SampleRecord:
    raw_bgr: np.ndarray
    enhanced_bgr: np.ndarray
    bbox_norm: np.ndarray      # [cx, cy, w, h] in [0, 1]
    cut_point_norm: np.ndarray  # [x_cut, y_cut] in [0, 1]
    soil_y_px: float
    regime: str


def render_night_sugarcane_scene(
    rng: np.random.Generator,
    img_size: int = 256,
    regime: str | None = None,
    override_soil_y: float | None = None,
    override_target_x: float | None = None,
) -> SampleRecord:
    """Render one synthetic low-light harvester frame with ground-truth stalk bbox and cutting point."""
    chosen_regime = regime or str(rng.choice(REGIMES))
    h, w = img_size, img_size

    # Dark night sky / deep field background (BGR)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :, 0] = rng.uniform(8, 16)
    img[:, :, 1] = rng.uniform(11, 20)
    img[:, :, 2] = rng.uniform(10, 18)

    # Uneven dark soil ridge at bottom of frame
    soil_y = float(override_soil_y) if override_soil_y is not None else float(rng.uniform(0.68 * h, 0.84 * h))
    xs = np.arange(w)
    ridge_wave = (
        4.0 * np.sin(2.0 * np.pi * xs / rng.uniform(90, 180) + rng.uniform(0, 6.28))
        + rng.normal(0.0, 1.2, size=w)
    )
    soil_contour = np.clip(soil_y + ridge_wave, int(0.55 * h), h - 10)

    # Draw soil texture
    soil_color = np.array([rng.uniform(22, 34), rng.uniform(32, 46), rng.uniform(44, 62)], dtype=np.float32)
    for x in range(w):
        y0 = int(soil_contour[x])
        img[y0:, x] = soil_color + rng.normal(0, 5.5, size=(h - y0, 3))

    # Draw background stalks (out of focal plane, dimmer)
    n_bg = int(rng.integers(5, 9))
    for _ in range(n_bg):
        bx = float(rng.uniform(15, w - 15))
        tilt = float(rng.uniform(-0.18, 0.18))
        if chosen_regime == "leaning_row":
            tilt = float(rng.uniform(0.15, 0.32) * rng.choice([-1, 1]))
        by = float(soil_contour[int(np.clip(bx, 0, w - 1))]) + rng.uniform(-6, 4)
        top_x = bx + tilt * (by - 10)
        thickness = int(rng.integers(5, 9))
        color = (int(rng.integers(24, 38)), int(rng.integers(45, 68)), int(rng.integers(32, 48)))
        cv2.line(img, (int(bx), int(by)), (int(top_x), 5), color, thickness, lineType=cv2.LINE_AA)

    # Primary foreground sugarcane stalk cluster (target for base-cutter blade)
    target_x = float(override_target_x) if override_target_x is not None else float(rng.uniform(0.28 * w, 0.72 * w))
    base_y = float(soil_contour[int(np.clip(target_x, 0, w - 1))])
    tilt_fg = float(rng.uniform(-0.12, 0.12))
    if chosen_regime == "leaning_row":
        tilt_fg = float(rng.uniform(0.18, 0.30) * rng.choice([-1, 1]))

    stalk_w = int(rng.integers(14, 22))
    n_clustered = int(rng.integers(2, 4))
    offsets = np.linspace(-stalk_w * 0.7, stalk_w * 0.7, n_clustered)

    min_x, max_x = w, 0
    for off in offsets:
        sx = target_x + float(off)
        sy = base_y + float(rng.uniform(-3, 3))
        tx = sx + tilt_fg * (sy - 8)
        stalk_col = (
            int(rng.integers(42, 65)),
            int(rng.integers(95, 138)),
            int(rng.integers(68, 102)),
        )
        cv2.line(img, (int(sx), int(sy)), (int(tx), 4), stalk_col, max(stalk_w // 2, 7), lineType=cv2.LINE_AA)

        # Draw characteristic sugarcane internode rings
        for seg_y in range(int(sy) - 18, 20, -int(rng.integers(22, 30))):
            frac = (sy - seg_y) / max(sy - 4, 1.0)
            rx = int(sx + tilt_fg * (sy - 4) * frac)
            cv2.line(
                img,
                (rx - stalk_w // 3, seg_y),
                (rx + stalk_w // 3, seg_y),
                (30, 58, 48),
                2,
                lineType=cv2.LINE_AA,
            )
        min_x = min(min_x, int(sx - stalk_w // 2))
        max_x = max(max_x, int(sx + stalk_w // 2))

    # Dry lower leaves / field trash near cutting zone
    for _ in range(int(rng.integers(4, 9))):
        lx = int(target_x + rng.uniform(-35, 35))
        ly = int(base_y - rng.uniform(5, 40))
        lx2 = int(lx + rng.uniform(-25, 25))
        ly2 = int(ly + rng.uniform(-15, 20))
        cv2.line(img, (lx, ly), (lx2, ly2), (35, 62, 78), 2, lineType=cv2.LINE_AA)

    # Ground-truth cutting point: 6-10 px (~1.5-2.5 cm) above the soil-stalk collar
    cut_y = float(np.clip(base_y - 8.0, 20.0, h - 12.0))
    cut_x = float(np.clip(target_x + tilt_fg * 8.0, 20.0, w - 20.0))

    # Ground-truth cutting-zone bounding box centered around lower stalk base
    box_w = float(np.clip((max_x - min_x) + 18, 36, 92))
    box_h = float(np.clip(58.0, 44, 76))
    box_cx = float(np.clip(cut_x, box_w / 2, w - box_w / 2))
    box_cy = float(np.clip(cut_y - 10.0, box_h / 2, h - box_h / 2))

    # Harvester LED floodlight cone (brighter near center-bottom, dark vignetting at corners)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light_cx = float(w * 0.5 + rng.uniform(-25, 25))
    light_cy = float(h * 0.72 + rng.uniform(-18, 18))
    dist2 = ((xx - light_cx) / (0.65 * w)) ** 2 + ((yy - light_cy) / (0.75 * h)) ** 2
    vignette = np.clip(1.05 * np.exp(-0.95 * dist2) + 0.14, 0.12, 1.15)
    img *= vignette[:, :, None]

    # Regime-specific harsh night conditions
    if chosen_regime == "heavy_dust":
        dust_layer = np.full_like(img, [28.0, 36.0, 44.0])
        dust_alpha = float(rng.uniform(0.28, 0.42))
        img = (1.0 - dust_alpha) * img + dust_alpha * dust_layer
        # Floating dust specks catching floodlight
        for _ in range(35):
            dx, dy = int(rng.integers(0, w)), int(rng.integers(0, h))
            cv2.circle(img, (dx, dy), int(rng.integers(1, 3)), (95, 105, 115), -1)
    elif chosen_regime == "led_glare":
        glare_x = float(rng.uniform(0.2 * w, 0.8 * w))
        glare_y = float(rng.uniform(0.12 * h, 0.38 * h))
        g_dist2 = ((xx - glare_x) / 38.0) ** 2 + ((yy - glare_y) / 38.0) ** 2
        glare = 185.0 * np.exp(-g_dist2)
        img += glare[:, :, None]

    # Dim overall exposure (night-time low-light camera) + sensor noise
    exposure = float(rng.uniform(0.45, 0.68))
    img = img * exposure + rng.normal(0.0, rng.uniform(4.0, 7.5), size=img.shape)
    raw_bgr = np.clip(img, 0, 255).astype(np.uint8)

    preprocessor = NightLightPreprocessor()
    enhanced_bgr = preprocessor.enhance(raw_bgr)

    bbox_norm = np.array([box_cx / w, box_cy / h, box_w / w, box_h / h], dtype=np.float32)
    cut_point_norm = np.array([cut_x / w, cut_y / h], dtype=np.float32)

    return SampleRecord(
        raw_bgr=raw_bgr,
        enhanced_bgr=enhanced_bgr,
        bbox_norm=bbox_norm,
        cut_point_norm=cut_point_norm,
        soil_y_px=base_y,
        regime=chosen_regime,
    )


class SugarcaneNightDataset(Dataset):
    """In-memory deterministic PyTorch dataset of night-time sugarcane harvesting frames."""

    def __init__(
        self,
        n_samples: int,
        seed: int = 42,
        img_size: int = 128,
        use_enhancement: bool = True,
        records: list[SampleRecord] | None = None,
    ) -> None:
        self.img_size = img_size
        self.use_enhancement = use_enhancement
        if records is not None:
            self.records = records
        else:
            rng = np.random.default_rng(seed)
            self.records = [
                render_night_sugarcane_scene(rng, img_size=256) for _ in range(n_samples)
            ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        img = rec.enhanced_bgr if self.use_enhancement else rec.raw_bgr
        if img.shape[0] != self.img_size or img.shape[1] != self.img_size:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(np.transpose(rgb, (2, 0, 1)))
        bbox = torch.from_numpy(rec.bbox_norm)
        kp = torch.from_numpy(rec.cut_point_norm)
        return x, bbox, kp
