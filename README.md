# Night-Time Sugarcane Cutting-Point Detection (`OpenCV` + `PyTorch`)

[![CI](https://github.com/DanyalFayazi/sugarcane-cutting-point-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/DanyalFayazi/sugarcane-cutting-point-cv/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)

Computer vision, image analysis, and cutting-point decision pipeline for night-time sugarcane harvesting. Originally developed as a final-year B.Sc. team project with Agricultural Sciences and Natural Resources University of Khuzestan to enable night harvesting instead of daytime field operation in temperatures above 50 °C. In the original team project, my responsibility was the vision detection, scene analysis, and cutting-point decision output; the physical hardware and hydraulic actuation were implemented separately by another teammate.

![Live Night-Time Tracking Demo](docs/assets/00_live_tracking_demo.gif)

> **Data & Scope Note:** Original harvester camera recordings collected in Khuzestan are proprietary to the harvesting company and cannot be published. This repository is a public synthetic follow-up benchmark demonstrating the OpenCV low-light preprocessing, lightweight PyTorch cutting-point detector (`torch.export` `.pt2` edge export), and a software Kalman signal-smoothing prototype (added to simulate how per-frame detections map to a stable target-height signal under dust bursts, LED floodlight glare, leaning stalks, and uneven furrow profiles).

## Pipeline

```mermaid
flowchart LR
    A["Low-Light Night Camera\n(Harvester LED Floodlight)"] --> B["OpenCV Preprocessing\nGlare Clip + LAB CLAHE + Bilateral"]
    B --> C["PyTorch CuttingPointDetectorNet\nSpatial Soft-Argmax + Anchored Box (351k params)"]
    C --> D["Target-Height Smoothing Prototype\n2-State Kalman Filter + Slew Limit"]
    D --> E["Target Cutting-Height Signal (cm)"]
```

- **Low-Light Enhancement (`src/sugarcane_cv/preprocessing.py`):** Compresses specular LED floodlight highlights, applies CLAHE on the `L` channel in CIELAB space to expose the soil-stalk boundary under low exposure, and uses bilateral filtering to suppress CMOS noise while preserving stalk edges.
- **Cutting-Point & Stalk-Base Detection (`src/sugarcane_cv/model.py`):** 351k-parameter CNN combining a differentiable 2D **Spatial Soft-Argmax** heatmap for sub-pixel cutting-point localization `(x_cut, y_cut)` with a keypoint-anchored bounding box head `[cx, cy, w, h]`. Exported to PyTorch 2.x `ExportedProgram` (`.pt2`, `1.68 MB`).
- **Target-Height Signal Smoothing (`src/sugarcane_cv/controller.py`):** Software constant-velocity 1D Kalman filter prototype with slew-rate bounds added in this public benchmark to smooth frame-by-frame height predictions into a stable downstream target signal (cm).

## Ablation Study & Regime Accuracy (`n = 200` Held-Out Night Scenes)

Both models share the exact same architecture, seed, and 640 training / 200 validation frames:

| Night Condition | Raw Night Input MAE (cm) | OpenCV LAB CLAHE MAE (cm) | Error Reduction | Stalk-Base Mean IoU |
| :--- | :---: | :---: | :---: | :---: |
| Clear Night (`n=48`) | 0.406 cm | **0.329 cm** | -19.0% | 0.866 |
| Heavy Dust (`n=46`) | 0.403 cm | **0.366 cm** | -9.2% | 0.856 |
| LED Floodlight Glare (`n=52`) | 0.381 cm | **0.344 cm** | -9.7% | 0.858 |
| Leaning Row (`n=54`) | 0.379 cm | **0.321 cm** | -15.3% | 0.858 |
| **Overall Mean MAE** | **0.392 cm** | **0.339 cm** | **-13.5%** | **0.859** |
| **95th Percentile Tail Error** | **1.093 cm** | **0.854 cm** | **-21.9%** | - |

## Real-Time Single-Frame Edge Latency (`batch_size = 1`, CPU)

Measured across 80 warm-started single frames (median latency per stage) to reflect real-time 30 FPS harvester camera execution rather than batched throughput:

| Pipeline Stage | Median Latency (`batch = 1`) | Notes |
| :--- | :---: | :--- |
| OpenCV Glare Clip + LAB CLAHE + Resize | 4.29 ms | `256x256` -> `128x128` |
| PyTorch `ExportedProgram` (`.pt2`, 1.68 MB) | 3.32 ms | vs. `3.56 ms` eager mode |
| 2-State Kalman Filter + Slew Limit | 0.18 ms | Software target-height smoothing |
| **Total End-to-End Pipeline** | **7.78 ms (128.5 FPS)** | **>4x faster than 30 FPS camera** |

- **Temporal tracking (120-frame furrow pass with dust & glare):** Software Kalman smoothing prototype reduced frame-to-frame target jitter by **50.2%** while tracking uneven soil elevation within **0.57 cm MAE**.

## Visual Outputs

### 1. Low-Light Preprocessing & PyTorch Cutting-Point Detection

![Night-Time Detection Showcase](docs/assets/01_night_detection_showcase.png)

### 2. Simulated Target-Height Signal Smoothing Under Dust & Glare

![Blade Height Control Trace](docs/assets/02_blade_height_control_trace.png)

### 3. Error Distribution & CLAHE Ablation Breakdown

![Evaluation Metrics](docs/assets/03_evaluation_metrics.png)

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# Train ablation & full models, export .pt2, benchmark batch=1 latency & render charts + GIF
python scripts/train_and_visualize.py

# Lint and unit tests
ruff check src tests scripts
pytest
```
