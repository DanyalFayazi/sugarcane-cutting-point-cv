"""Train PyTorch cutting-point detector, evaluate across night regimes, and render visual outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from sugarcane_cv.controller import BladeHeightKalmanController
from sugarcane_cv.dataset import (
    CM_PER_PIXEL,
    REGIMES,
    SugarcaneNightDataset,
    render_night_sugarcane_scene,
)
from sugarcane_cv.model import (
    CuttingPointDetectorNet,
    compute_bbox_iou,
    compute_detection_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


def draw_overlay(
    bgr: np.ndarray,
    pred_bbox: np.ndarray,
    pred_kp: np.ndarray,
    true_kp: np.ndarray,
    regime: str,
) -> np.ndarray:
    """Draw predicted bounding box, cutting-point crosshair, ground truth, and blade target line."""
    vis = bgr.copy()
    h, w = vis.shape[:2]

    # Predicted bounding box (bright cyan-blue)
    cx, cy, bw, bh = pred_bbox * np.array([w, h, w, h])
    x1, y1 = int(cx - bw / 2), int(cy - bh / 2)
    x2, y2 = int(cx + bw / 2), int(cy + bh / 2)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 185, 30), 2)

    # Predicted blade-height horizontal line (bright green)
    px, py = int(pred_kp[0] * w), int(pred_kp[1] * h)
    tx, ty = int(true_kp[0] * w), int(true_kp[1] * h)
    cv2.line(vis, (0, py), (w - 1, py), (60, 230, 90), 1, lineType=cv2.LINE_AA)

    # Ground-truth marker (yellow ring) & Predicted crosshair (red-orange dot)
    cv2.circle(vis, (tx, ty), 7, (0, 225, 255), 2, lineType=cv2.LINE_AA)
    cv2.drawMarker(vis, (px, py), (50, 70, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)

    err_cm = abs(py - ty) * CM_PER_PIXEL
    blade_h_cm = (h - py) * CM_PER_PIXEL
    cv2.rectangle(vis, (4, 4), (w - 4, 42), (15, 20, 28), -1)
    cv2.putText(
        vis,
        f"Regime: {regime.replace('_', ' ').title()}",
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (225, 235, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Blade Target: {blade_h_cm:.1f} cm | Err: {err_cm:.2f} cm",
        (10, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (90, 240, 130),
        1,
        cv2.LINE_AA,
    )
    return vis


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    img_size = 128
    cm_per_px = CM_PER_PIXEL * (256.0 / img_size)
    train_ds = SugarcaneNightDataset(n_samples=640, seed=42, img_size=img_size)
    val_ds = SugarcaneNightDataset(n_samples=200, seed=999, img_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CuttingPointDetectorNet(base_ch=20).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    epochs = 18
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"Training CuttingPointDetectorNet ({n_params:,} params) on {device} for {epochs} epochs...", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, b_box, b_kp in train_loader:
            bx, b_box, b_kp = bx.to(device), b_box.to(device), b_kp.to(device)
            optimizer.zero_grad()
            p_box, p_kp = model(bx)
            loss = compute_detection_loss(p_box, p_kp, b_box, b_kp)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()
        if epoch in (1, 6, 12, epochs):
            print(f"  Epoch {epoch:02d}/{epochs} | train_loss={total_loss / len(train_ds):.5f}", flush=True)

    # Evaluate on held-out validation scenes + measure real inference FPS
    model.eval()
    pred_boxes_all, pred_kps_all = [], []
    true_boxes_all, true_kps_all = [], []

    t0 = time.perf_counter()
    with torch.no_grad():
        for bx, b_box, b_kp in val_loader:
            p_box, p_kp = model(bx.to(device))
            pred_boxes_all.append(p_box.cpu().numpy())
            pred_kps_all.append(p_kp.cpu().numpy())
            true_boxes_all.append(b_box.numpy())
            true_kps_all.append(b_kp.numpy())
    elapsed = time.perf_counter() - t0

    pred_boxes = np.vstack(pred_boxes_all)
    pred_kps = np.vstack(pred_kps_all)
    true_boxes = np.vstack(true_boxes_all)
    true_kps = np.vstack(true_kps_all)

    ious = compute_bbox_iou(pred_boxes, true_boxes)
    y_err_px = np.abs(pred_kps[:, 1] - true_kps[:, 1]) * img_size
    x_err_px = np.abs(pred_kps[:, 0] - true_kps[:, 0]) * img_size
    y_err_cm = y_err_px * cm_per_px
    euclid_px = np.sqrt(x_err_px**2 + y_err_px**2)
    fps = len(val_ds) / max(elapsed, 1e-6)
    latency_ms = 1000.0 / fps

    regimes_val = [rec.regime for rec in val_ds.records]
    regime_stats = {}
    for r in REGIMES:
        mask = np.array([rv == r for rv in regimes_val])
        regime_stats[r] = {
            "count": int(mask.sum()),
            "height_mae_cm": round(float(y_err_cm[mask].mean()), 3),
            "mean_iou": round(float(ious[mask].mean()), 3),
        }

    # 1. Visual Output #1: 4-Regime Night Detection Showcase (render crisp 256x256, run detector at 128x128)
    showcase_rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for idx, regime in enumerate(REGIMES):
        rec = render_night_sugarcane_scene(showcase_rng, img_size=256, regime=regime)
        resized = cv2.resize(rec.enhanced_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb_in = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x_t = torch.from_numpy(np.transpose(rgb_in, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            pb, pk = model(x_t)
        pb_np, pk_np = pb.cpu().numpy()[0], pk.cpu().numpy()[0]

        overlay_bgr = draw_overlay(rec.enhanced_bgr, pb_np, pk_np, rec.cut_point_norm, regime)
        row_top = 0 if idx < 2 else 1
        col_pair = (idx % 2) * 2

        ax_raw = axes[row_top, col_pair]
        ax_det = axes[row_top, col_pair + 1]
        ax_raw.imshow(cv2.cvtColor(rec.raw_bgr, cv2.COLOR_BGR2RGB))
        ax_raw.set_title(f"Raw Night Input ({regime.replace('_', ' ').title()})", color="white", fontsize=9.5)
        ax_raw.axis("off")

        ax_det.imshow(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB))
        ax_det.set_title("OpenCV CLAHE + PyTorch Cutting Point", color="#86efac", fontsize=9.5)
        ax_det.axis("off")

    fig.suptitle(
        "Night-Time Sugarcane Cutting-Point Detection  |  Cyan: Stalk-Base Box   Red Cross: Predicted Cut   Yellow Ring: Ground Truth   Green Line: Blade Height",
        color="white",
        fontsize=10.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(ASSETS_DIR / "01_night_detection_showcase.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Visual Output #2: 120-Frame Temporal Field-Row Hydraulic Blade Control Trace
    row_rng = np.random.default_rng(77)
    n_frames = 120
    frames = np.arange(n_frames)
    # Smooth uneven furrow profile in 256px frame coordinates (soil moves up/down as harvester drives)
    true_soil_seq = (
        195.0
        + 14.0 * np.sin(2.0 * np.pi * frames / 55.0)
        + 6.0 * np.cos(2.0 * np.pi * frames / 23.0)
    )
    true_cut_cm, raw_pred_cm, kalman_cmd_cm = [], [], []
    controller = BladeHeightKalmanController(
        initial_height_cm=(256.0 - (true_soil_seq[0] - 8.0)) * CM_PER_PIXEL
    )

    for i in range(n_frames):
        reg = "heavy_dust" if (40 <= i <= 65) else ("led_glare" if (85 <= i <= 100) else "clear_night")
        rec = render_night_sugarcane_scene(
            row_rng,
            img_size=256,
            regime=reg,
            override_soil_y=float(true_soil_seq[i]),
            override_target_x=128.0 + 18.0 * np.sin(i / 12.0),
        )
        resized = cv2.resize(rec.enhanced_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb_in = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x_t = torch.from_numpy(np.transpose(rgb_in, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            _, pk = model(x_t)
        pred_y_px = float(pk.cpu().numpy()[0, 1] * 256.0)
        true_y_px = float(rec.cut_point_norm[1] * 256.0)

        t_cm = (256.0 - true_y_px) * CM_PER_PIXEL
        p_cm = (256.0 - pred_y_px) * CM_PER_PIXEL
        k_cm = controller.update(p_cm)

        true_cut_cm.append(t_cm)
        raw_pred_cm.append(p_cm)
        kalman_cmd_cm.append(k_cm)

    true_cut_arr = np.array(true_cut_cm)
    raw_pred_arr = np.array(raw_pred_cm)
    kalman_arr = np.array(kalman_cmd_cm)

    raw_jitter = float(np.mean(np.abs(np.diff(raw_pred_arr))))
    kalman_jitter = float(np.mean(np.abs(np.diff(kalman_arr))))
    raw_track_mae = float(np.mean(np.abs(raw_pred_arr - true_cut_arr)))
    kalman_track_mae = float(np.mean(np.abs(kalman_arr - true_cut_arr)))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(11.5, 4.4), dpi=160)
    ax.axvspan(40, 65, color="#f59e0b", alpha=0.14, label="Heavy Dust Burst")
    ax.axvspan(85, 100, color="#ef4444", alpha=0.12, label="LED Floodlight Glare")
    ax.plot(frames, true_cut_arr, color="#0f172a", linewidth=2.0, label="True Cutting Height (cm)")
    ax.plot(frames, raw_pred_arr, color="#94a3b8", linewidth=1.2, linestyle=":", label=f"Raw Frame Detection (MAE {raw_track_mae:.2f} cm)")
    ax.plot(frames, kalman_arr, color="#16a34a", linewidth=2.4, label=f"Kalman Hydraulic Command (MAE {kalman_track_mae:.2f} cm, -{100*(1-kalman_jitter/max(raw_jitter,1e-6)):.0f}% jitter)")
    ax.set_xlabel("Field-Row Video Frame Index (30 FPS Harvester Pass)")
    ax.set_ylabel("Base-Cutter Blade Height Above Datum (cm)")
    ax.set_title("Closed-Loop Temporal Blade-Height Tracking Under Dust & LED Glare", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower left", frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "02_blade_height_control_trace.png")
    plt.close(fig)

    # 3. Visual Output #3: Evaluation Metrics Summary (Height Error + Regime Breakdown)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=160)
    ax1.hist(y_err_cm, bins=24, color="#2563eb", alpha=0.82, edgecolor="white")
    ax1.axvline(float(y_err_cm.mean()), color="#dc2626", linestyle="--", linewidth=1.8, label=f"Mean MAE: {y_err_cm.mean():.2f} cm")
    ax1.axvline(float(np.percentile(y_err_cm, 95)), color="#f59e0b", linestyle=":", linewidth=1.8, label=f"95th Pct: {np.percentile(y_err_cm, 95):.2f} cm")
    ax1.set_xlabel("Vertical Cutting-Point Error (cm)")
    ax1.set_ylabel("Validation Frames")
    ax1.set_title(f"Cutting-Height Error Distribution (n={len(val_ds)} Held-Out Scenes)", fontweight="bold")
    ax1.legend(frameon=True)

    r_labels = [r.replace("_", " ").title() for r in REGIMES]
    r_maes = [regime_stats[r]["height_mae_cm"] for r in REGIMES]
    r_ious = [regime_stats[r]["mean_iou"] for r in REGIMES]
    bars = ax2.barh(r_labels, r_maes, color="#0ea5e9", height=0.55)
    for bar, iou_v in zip(bars, r_ious, strict=True):
        ax2.text(
            bar.get_width() + 0.04,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.2f} cm  (IoU={iou_v:.2f})",
            va="center",
            fontsize=9.5,
        )
    ax2.set_xlim(0, max(r_maes) * 1.55)
    ax2.set_xlabel("Vertical Height MAE (cm) — Lower is Better")
    ax2.set_title("Accuracy Breakdown Across Harsh Night Regimes", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "03_evaluation_metrics.png")
    plt.close(fig)

    metrics = {
        "model_params": int(n_params),
        "val_samples": len(val_ds),
        "cutting_height_mae_cm": round(float(y_err_cm.mean()), 3),
        "cutting_height_p95_cm": round(float(np.percentile(y_err_cm, 95)), 3),
        "keypoint_euclidean_mae_px": round(float(euclid_px.mean()), 2),
        "bbox_mean_iou": round(float(ious.mean()), 3),
        "inference_fps": round(float(fps), 1),
        "inference_latency_ms": round(float(latency_ms), 2),
        "kalman_track_mae_cm": round(kalman_track_mae, 3),
        "kalman_jitter_reduction_pct": round(100.0 * (1.0 - kalman_jitter / max(raw_jitter, 1e-6)), 1),
        "regime_breakdown": regime_stats,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), ARTIFACTS_DIR / "cutting_point_net.pt")
    print("\nEVALUATION SUMMARY:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
