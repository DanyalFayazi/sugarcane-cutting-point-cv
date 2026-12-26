"""Train PyTorch cutting-point detector, run CLAHE ablation, export TorchScript, and render outputs + GIF."""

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
from PIL import Image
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
from sugarcane_cv.preprocessing import NightLightPreprocessor

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


def draw_overlay(
    bgr: np.ndarray,
    pred_bbox: np.ndarray,
    pred_kp: np.ndarray,
    true_kp: np.ndarray,
    regime: str,
    blade_cm_override: float | None = None,
    latency_ms: float | None = None,
) -> np.ndarray:
    """Draw predicted bounding box, cutting-point crosshair, ground truth, and blade target line."""
    vis = bgr.copy()
    h, w = vis.shape[:2]

    # Predicted bounding box (cyan)
    cx, cy, bw, bh = pred_bbox * np.array([w, h, w, h])
    x1, y1 = int(cx - bw / 2), int(cy - bh / 2)
    x2, y2 = int(cx + bw / 2), int(cy + bh / 2)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 185, 30), 2)

    px, py = int(pred_kp[0] * w), int(pred_kp[1] * h)
    tx, ty = int(true_kp[0] * w), int(true_kp[1] * h)

    # Blade-height horizontal line (uses Kalman-smoothed height when provided)
    if blade_cm_override is not None:
        blade_y = int(np.clip(h - blade_cm_override / CM_PER_PIXEL, 0, h - 1))
        blade_h_cm = blade_cm_override
    else:
        blade_y = py
        blade_h_cm = (h - py) * CM_PER_PIXEL

    cv2.line(vis, (0, blade_y), (w - 1, blade_y), (60, 230, 90), 2, lineType=cv2.LINE_AA)

    # Ground-truth ring (yellow) & predicted crosshair (red-orange)
    cv2.circle(vis, (tx, ty), 7, (0, 225, 255), 2, lineType=cv2.LINE_AA)
    cv2.drawMarker(vis, (px, py), (50, 70, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)

    err_cm = abs(py - ty) * CM_PER_PIXEL
    cv2.rectangle(vis, (4, 4), (w - 4, 44), (15, 20, 28), -1)
    header_line = f"{regime.replace('_', ' ').title()}"
    if latency_ms is not None:
        header_line += f" | {latency_ms:.1f} ms"
    cv2.putText(
        vis,
        header_line,
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (225, 235, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Blade: {blade_h_cm:.1f} cm | Err: {err_cm:.2f} cm",
        (10, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (90, 240, 130),
        1,
        cv2.LINE_AA,
    )
    return vis


def train_detector(
    train_ds: SugarcaneNightDataset,
    device: torch.device,
    epochs: int = 18,
    seed: int = 42,
    label: str = "full",
) -> CuttingPointDetectorNet:
    """Train CuttingPointDetectorNet deterministically."""
    torch.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    model = CuttingPointDetectorNet(base_ch=20).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"[{label}] Training for {epochs} epochs on {device}...", flush=True)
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
        if epoch in (1, 9, epochs):
            print(f"  [{label}] Epoch {epoch:02d}/{epochs} | loss={total_loss / len(train_ds):.5f}", flush=True)
    model.eval()
    return model


def evaluate_detector(
    model: CuttingPointDetectorNet,
    val_ds: SugarcaneNightDataset,
    device: torch.device,
) -> dict:
    """Evaluate cutting-height error (cm) and bbox IoU overall and by night regime."""
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    pred_boxes_all, pred_kps_all = [], []
    true_boxes_all, true_kps_all = [], []
    with torch.no_grad():
        for bx, b_box, b_kp in val_loader:
            p_box, p_kp = model(bx.to(device))
            pred_boxes_all.append(p_box.cpu().numpy())
            pred_kps_all.append(p_kp.cpu().numpy())
            true_boxes_all.append(b_box.numpy())
            true_kps_all.append(b_kp.numpy())

    pred_boxes = np.vstack(pred_boxes_all)
    pred_kps = np.vstack(pred_kps_all)
    true_boxes = np.vstack(true_boxes_all)
    true_kps = np.vstack(true_kps_all)

    ious = compute_bbox_iou(pred_boxes, true_boxes)
    y_err_px_256 = np.abs(pred_kps[:, 1] - true_kps[:, 1]) * 256.0
    x_err_px_256 = np.abs(pred_kps[:, 0] - true_kps[:, 0]) * 256.0
    y_err_cm = y_err_px_256 * CM_PER_PIXEL
    euclid_px = np.sqrt(x_err_px_256**2 + y_err_px_256**2)

    regimes_val = [rec.regime for rec in val_ds.records]
    regime_stats = {}
    for r in REGIMES:
        mask = np.array([rv == r for rv in regimes_val])
        regime_stats[r] = {
            "count": int(mask.sum()),
            "height_mae_cm": round(float(y_err_cm[mask].mean()), 3),
            "mean_iou": round(float(ious[mask].mean()), 3),
        }

    return {
        "y_err_cm": y_err_cm,
        "ious": ious,
        "cutting_height_mae_cm": round(float(y_err_cm.mean()), 3),
        "cutting_height_p95_cm": round(float(np.percentile(y_err_cm, 95)), 3),
        "keypoint_euclidean_mae_px": round(float(euclid_px.mean()), 2),
        "bbox_mean_iou": round(float(ious.mean()), 3),
        "regime_breakdown": regime_stats,
    }


def benchmark_single_frame_edge_latency(
    model: CuttingPointDetectorNet,
    exported_module: torch.nn.Module,
    sample_bgr: np.ndarray,
    img_size: int,
    device: torch.device,
    n_runs: int = 80,
) -> dict:
    """Measure genuine batch=1 single-frame latency (OpenCV + PyTorch/ExportedProgram + Kalman)."""
    preprocessor = NightLightPreprocessor()
    controller = BladeHeightKalmanController()

    # Warmup
    for _ in range(10):
        enh = preprocessor.enhance(sample_bgr)
        res = cv2.resize(enh, (img_size, img_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.transpose(cv2.cvtColor(res, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            _ = model(x)
            _ = exported_module(x)

    t_cv, t_eager, t_exp, t_kf = [], [], [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        enh = preprocessor.enhance(sample_bgr)
        res = cv2.resize(enh, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(res, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0).to(device)
        t1 = time.perf_counter()

        with torch.no_grad():
            _ = model(x)
        t2 = time.perf_counter()

        with torch.no_grad():
            _, pk = exported_module(x)
        t3 = time.perf_counter()

        _ = controller.update(float((256.0 - pk[0, 1].item() * 256.0) * CM_PER_PIXEL))
        t4 = time.perf_counter()

        t_cv.append((t1 - t0) * 1000.0)
        t_eager.append((t2 - t1) * 1000.0)
        t_exp.append((t3 - t2) * 1000.0)
        t_kf.append((t4 - t3) * 1000.0)

    cv_ms = float(np.median(t_cv))
    eager_ms = float(np.median(t_eager))
    exp_ms = float(np.median(t_exp))
    kf_ms = float(np.median(t_kf))
    total_ms = cv_ms + exp_ms + kf_ms

    return {
        "opencv_clahe_ms": round(cv_ms, 2),
        "pytorch_eager_b1_ms": round(eager_ms, 2),
        "exported_program_b1_ms": round(exp_ms, 2),
        "kalman_update_ms": round(kf_ms, 3),
        "end_to_end_b1_ms": round(total_ms, 2),
        "end_to_end_b1_fps": round(1000.0 / max(total_ms, 1e-6), 1),
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    img_size = 128
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Shared deterministic scenes for fair CLAHE ablation (Raw Night vs OpenCV CLAHE Enhanced)
    train_ds_clahe = SugarcaneNightDataset(n_samples=640, seed=42, img_size=img_size, use_enhancement=True)
    val_ds_clahe = SugarcaneNightDataset(n_samples=200, seed=999, img_size=img_size, use_enhancement=True)
    train_ds_raw = SugarcaneNightDataset(n_samples=640, img_size=img_size, use_enhancement=False, records=train_ds_clahe.records)
    val_ds_raw = SugarcaneNightDataset(n_samples=200, img_size=img_size, use_enhancement=False, records=val_ds_clahe.records)

    # Train both models on the exact same scenes
    model_raw = train_detector(train_ds_raw, device=device, epochs=18, seed=42, label="ablation_raw")
    model_clahe = train_detector(train_ds_clahe, device=device, epochs=18, seed=42, label="full_clahe")

    eval_raw = evaluate_detector(model_raw, val_ds_raw, device)
    eval_clahe = evaluate_detector(model_clahe, val_ds_clahe, device)

    # Export modern PyTorch 2.x ExportedProgram (.pt2) for edge deployment
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    exported_prog = torch.export.export(model_clahe, (dummy,))
    pt2_path = ARTIFACTS_DIR / "cutting_point_net.pt2"
    torch.export.save(exported_prog, str(pt2_path))
    pt2_size_mb = round(pt2_path.stat().st_size / (1024 * 1024), 2)
    traced = exported_prog.module()

    latency = benchmark_single_frame_edge_latency(
        model_clahe, traced, val_ds_clahe.records[0].raw_bgr, img_size, device
    )

    # 1. Visual Output #1: 4-Regime Night Detection Showcase
    showcase_rng = np.random.default_rng(2026)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for idx, regime in enumerate(REGIMES):
        rec = render_night_sugarcane_scene(showcase_rng, img_size=256, regime=regime)
        resized = cv2.resize(rec.enhanced_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb_in = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x_t = torch.from_numpy(np.transpose(rgb_in, (2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad():
            pb, pk = traced(x_t)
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

    # 2. Visual Output #2 & Animated GIF: 120-Frame Temporal Pass + 60-Frame Looping Demo GIF
    row_rng = np.random.default_rng(77)
    n_frames = 120
    frames = np.arange(n_frames)
    true_soil_seq = (
        195.0
        + 14.0 * np.sin(2.0 * np.pi * frames / 55.0)
        + 6.0 * np.cos(2.0 * np.pi * frames / 23.0)
    )
    true_cut_cm, raw_pred_cm, kalman_cmd_cm = [], [], []
    gif_frames: list[Image.Image] = []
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
            pb, pk = traced(x_t)
        pb_np, pk_np = pb.cpu().numpy()[0], pk.cpu().numpy()[0]

        pred_y_px = float(pk_np[1] * 256.0)
        true_y_px = float(rec.cut_point_norm[1] * 256.0)
        t_cm = (256.0 - true_y_px) * CM_PER_PIXEL
        p_cm = (256.0 - pred_y_px) * CM_PER_PIXEL
        k_cm = controller.update(p_cm)

        true_cut_cm.append(t_cm)
        raw_pred_cm.append(p_cm)
        kalman_cmd_cm.append(k_cm)

        # Sample every 2nd frame -> crisp 60-frame looping GIF covering clear, dust, and glare
        if i % 2 == 0:
            left = rec.raw_bgr.copy()
            cv2.rectangle(left, (4, 4), (252, 26), (15, 20, 28), -1)
            cv2.putText(
                left,
                f"Raw Night Cam | Frame {i:03d}/120",
                (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (225, 235, 245),
                1,
                cv2.LINE_AA,
            )
            right = draw_overlay(
                rec.enhanced_bgr,
                pb_np,
                pk_np,
                rec.cut_point_norm,
                reg,
                blade_cm_override=k_cm,
                latency_ms=latency["end_to_end_b1_ms"],
            )
            # Combine side-by-side with dark 6px divider
            divider = np.full((256, 6, 3), (20, 28, 40), dtype=np.uint8)
            banner = np.full((28, 518, 3), (15, 23, 42), dtype=np.uint8)
            cv2.putText(
                banner,
                "Harvester Night Vision: Raw Camera  vs.  CLAHE + PyTorch + Kalman Blade Control",
                (12, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (240, 248, 255),
                1,
                cv2.LINE_AA,
            )
            panel = np.vstack([banner, np.hstack([left, divider, right])])
            gif_frames.append(Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)))

    gif_path = ASSETS_DIR / "00_live_tracking_demo.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=110,
        loop=0,
        optimize=True,
    )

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

    # 3. Visual Output #3: Evaluation Metrics + CLAHE Ablation Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=160)
    y_err_cm = eval_clahe["y_err_cm"]
    ax1.hist(y_err_cm, bins=24, color="#2563eb", alpha=0.82, edgecolor="white")
    ax1.axvline(float(y_err_cm.mean()), color="#dc2626", linestyle="--", linewidth=1.8, label=f"Mean MAE: {y_err_cm.mean():.2f} cm")
    ax1.axvline(float(np.percentile(y_err_cm, 95)), color="#f59e0b", linestyle=":", linewidth=1.8, label=f"95th Pct: {np.percentile(y_err_cm, 95):.2f} cm")
    ax1.set_xlabel("Vertical Cutting-Point Error (cm)")
    ax1.set_ylabel("Validation Frames")
    ax1.set_title(f"Cutting-Height Error Distribution (n={len(val_ds_clahe)} Held-Out Scenes)", fontweight="bold")
    ax1.legend(frameon=True)

    y_pos = np.arange(len(REGIMES))
    r_labels = [r.replace("_", " ").title() for r in REGIMES]
    raw_maes = [eval_raw["regime_breakdown"][r]["height_mae_cm"] for r in REGIMES]
    clahe_maes = [eval_clahe["regime_breakdown"][r]["height_mae_cm"] for r in REGIMES]
    ax2.barh(y_pos - 0.18, raw_maes, height=0.34, color="#94a3b8", label="Raw Night Frames (No CLAHE)")
    ax2.barh(y_pos + 0.18, clahe_maes, height=0.34, color="#0ea5e9", label="OpenCV LAB CLAHE + Bilateral")
    for idx_r, (rm, cm) in enumerate(zip(raw_maes, clahe_maes, strict=True)):
        ax2.text(rm + 0.02, idx_r - 0.18, f"{rm:.2f}", va="center", fontsize=8.5, color="#475569")
        ax2.text(cm + 0.02, idx_r + 0.18, f"{cm:.2f}", va="center", fontsize=8.5, fontweight="bold", color="#0369a1")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(r_labels)
    ax2.set_xlim(0, max(max(raw_maes), max(clahe_maes)) * 1.32)
    ax2.set_xlabel("Vertical Height MAE (cm) — Lower is Better")
    ax2.set_title("Ablation Study: Raw Night Input vs. OpenCV CLAHE", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "03_evaluation_metrics.png")
    plt.close(fig)

    n_params = sum(p.numel() for p in model_clahe.parameters())
    metrics = {
        "model_params": int(n_params),
        "exported_pt2_size_mb": pt2_size_mb,
        "val_samples": len(val_ds_clahe),
        "single_frame_latency": latency,
        "ablation_raw_no_clahe": {
            k: v for k, v in eval_raw.items() if k not in ("y_err_cm", "ious")
        },
        "full_with_clahe": {
            k: v for k, v in eval_clahe.items() if k not in ("y_err_cm", "ious")
        },
        "kalman_track_mae_cm": round(kalman_track_mae, 3),
        "kalman_jitter_reduction_pct": round(100.0 * (1.0 - kalman_jitter / max(raw_jitter, 1e-6)), 1),
        "demo_gif_size_kb": round(gif_path.stat().st_size / 1024.0, 1),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save(model_clahe.state_dict(), ARTIFACTS_DIR / "cutting_point_net.pt")
    print("\nUPGRADED EVALUATION SUMMARY:", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
