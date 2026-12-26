"""OpenCV low-light preprocessing for night-time harvester floodlight footage."""

from __future__ import annotations

import cv2
import numpy as np


class NightLightPreprocessor:
    """Enhances dark/dusty night camera frames using LAB-space CLAHE and edge-preserving denoising."""

    def __init__(
        self,
        clip_limit: float = 2.8,
        tile_grid_size: tuple[int, int] = (8, 8),
        glare_percentile: float = 99.2,
    ) -> None:
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.glare_percentile = glare_percentile

    def enhance(self, bgr_image: np.ndarray) -> np.ndarray:
        """Apply glare compression, LAB CLAHE contrast enhancement, and bilateral denoising."""
        if bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 BGR image, got shape {bgr_image.shape}")

        # 1. Softly compress specular LED floodlight highlights
        img_f = bgr_image.astype(np.float32)
        hi = float(np.percentile(img_f, self.glare_percentile))
        if hi > 10.0:
            img_f = np.clip(img_f / max(hi / 235.0, 1.0), 0.0, 255.0)
        clipped = img_f.astype(np.uint8)

        # 2. Enhance local luminance contrast in CIELAB space without distorting stalk hue
        lab = cv2.cvtColor(clipped, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        l_eq = clahe.apply(l_ch)
        enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

        # 3. Edge-preserving denoising to reduce night CMOS sensor grain while keeping stalk edges sharp
        denoised = cv2.bilateralFilter(enhanced, d=5, sigmaColor=35, sigmaSpace=35)
        return denoised
