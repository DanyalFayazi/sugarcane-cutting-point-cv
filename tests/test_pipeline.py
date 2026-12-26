"""Unit tests for OpenCV night preprocessor, PyTorch detector, IoU, and Kalman controller."""

from __future__ import annotations

import numpy as np
import torch

from sugarcane_cv.controller import BladeHeightKalmanController
from sugarcane_cv.dataset import render_night_sugarcane_scene
from sugarcane_cv.model import (
    CuttingPointDetectorNet,
    compute_bbox_iou,
    compute_detection_loss,
)
from sugarcane_cv.preprocessing import NightLightPreprocessor


def test_night_preprocessor_preserves_shape_and_improves_contrast() -> None:
    rng = np.random.default_rng(1)
    rec = render_night_sugarcane_scene(rng, img_size=128, regime="clear_night")
    prep = NightLightPreprocessor()
    out = prep.enhance(rec.raw_bgr)
    assert out.shape == rec.raw_bgr.shape
    assert out.dtype == np.uint8
    assert float(out.std()) > float(rec.raw_bgr.std())


def test_detector_forward_and_loss_bounds() -> None:
    model = CuttingPointDetectorNet(base_ch=16).eval()
    x = torch.rand(4, 3, 128, 128)
    with torch.no_grad():
        p_box, p_kp = model(x)
    assert p_box.shape == (4, 4)
    assert p_kp.shape == (4, 2)
    assert float(p_box.min().item()) >= 0.0 and float(p_box.max().item()) <= 1.0
    assert float(p_kp.min().item()) >= 0.0 and float(p_kp.max().item()) <= 1.0

    # Verify modern PyTorch 2.x ExportedProgram edge export parity
    exported = torch.export.export(model, (x[:1],))
    with torch.no_grad():
        tb, tk = exported.module()(x[:1])
    assert torch.allclose(p_box[:1], tb, atol=1e-4)
    assert torch.allclose(p_kp[:1], tk, atol=1e-4)

    model.train()
    pb_tr, pk_tr = model(x)
    loss = compute_detection_loss(pb_tr, pk_tr, torch.rand(4, 4), torch.rand(4, 2))
    assert float(loss.item()) > 0.0


def test_bbox_iou_identity_and_disjoint() -> None:
    box = np.array([[0.5, 0.5, 0.2, 0.2]], dtype=np.float32)
    far = np.array([[0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    assert abs(float(compute_bbox_iou(box, box)[0]) - 1.0) < 1e-5
    assert float(compute_bbox_iou(box, far)[0]) == 0.0


def test_kalman_controller_reduces_measurement_jitter_and_respects_slew() -> None:
    rng = np.random.default_rng(11)
    true_h = 14.0
    noisy = true_h + rng.normal(0.0, 2.5, size=80)
    ctrl = BladeHeightKalmanController(initial_height_cm=14.0, max_slew_cm_per_frame=1.0)
    cmds = np.array([ctrl.update(float(m)) for m in noisy])

    assert float(np.max(np.abs(np.diff(cmds)))) <= 1.0 + 1e-6
    assert float(np.std(cmds)) < float(np.std(noisy))
