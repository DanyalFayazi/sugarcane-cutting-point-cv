# Night-Time Sugarcane Cutting-Point Detection (`OpenCV` + `PyTorch`)

[![CI](https://github.com/DanyalFayazi/sugarcane-cutting-point-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/DanyalFayazi/sugarcane-cutting-point-cv/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)

Computer vision and closed-loop blade-height control pipeline for night-time sugarcane harvesting. Originally developed as a final-year B.Sc. team project with Agricultural Sciences and Natural Resources University of Khuzestan to enable night harvesting instead of daytime field operation in temperatures above 50 °C.

> **Data Note:** Original harvester camera recordings collected in Khuzestan are proprietary to the harvesting company and cannot be published. This repository provides a clean, reproducible implementation of the OpenCV low-light preprocessing, lightweight PyTorch cutting-point detector, and Kalman blade-height controller evaluated on a configurable synthetic night-harvesting benchmark (dust bursts, LED floodlight glare, leaning stalks, and uneven furrow profiles).

## Pipeline

```mermaid
flowchart LR
    A["Low-Light Night Camera\n(Harvester LED Floodlight)"] --> B["OpenCV Preprocessing\nGlare Clip + LAB CLAHE + Bilateral"]
    B --> C["PyTorch CuttingPointDetectorNet\nSpatial Soft-Argmax + Anchored Box (351k params)"]
    C --> D["BladeHeightKalmanController\n2-State Kalman Filter + Hydraulic Slew Limit"]
    D --> E["Base-Cutter Height Command (cm)"]
```

- **Low-Light Enhancement (`src/sugarcane_cv/preprocessing.py`):** Compresses specular LED floodlight highlights, applies CLAHE on the `L` channel in CIELAB space to expose the soil-stalk boundary under low exposure, and uses bilateral filtering to suppress CMOS noise while preserving stalk edges.
- **Cutting-Point & Stalk-Base Detection (`src/sugarcane_cv/model.py`):** 351k-parameter CNN combining a differentiable 2D **Spatial Soft-Argmax** heatmap for sub-pixel cutting-point localization `(x_cut, y_cut)` with a keypoint-anchored bounding box head `[cx, cy, w, h]`.
- **Hydraulic Blade Control (`src/sugarcane_cv/controller.py`):** Constant-velocity 1D Kalman filter with physical hydraulic slew-rate bounds converting noisy frame-by-frame cutting-point heights into smooth base-cutter height commands (cm).

## Benchmark Results (Held-Out Synthetic Night Suite, `n = 200`)

| Night Condition | Validation Frames | Vertical Height MAE (cm) | Stalk-Base Mean IoU |
| :--- | :---: | :---: | :---: |
| Clear Night | 48 | 0.329 cm | 0.866 |
| Heavy Dust | 46 | 0.366 cm | 0.856 |
| LED Floodlight Glare | 52 | 0.344 cm | 0.858 |
| Leaning Row | 54 | 0.321 cm | 0.858 |
| **Overall** | **200** | **0.339 cm (P95: 0.85 cm)** | **0.859** |

- **Model footprint & speed:** 351,307 parameters; ~1.15 ms/frame batched CPU inference (~869 FPS on desktop CPU).
- **Temporal tracking (120-frame furrow pass with dust & glare):** Kalman controller reduced frame-to-frame hydraulic jitter by **50.2%** while tracking uneven soil elevation within **0.57 cm MAE**.

## Visual Outputs

### 1. Low-Light Preprocessing & PyTorch Cutting-Point Detection

![Night-Time Detection Showcase](docs/assets/01_night_detection_showcase.png)

### 2. Closed-Loop Kalman Blade-Height Control Under Dust & Glare

![Blade Height Control Trace](docs/assets/02_blade_height_control_trace.png)

### 3. Validation Error Distribution & Regime Breakdown

![Evaluation Metrics](docs/assets/03_evaluation_metrics.png)

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# Train PyTorch detector, run benchmark, simulate 120-frame Kalman pass & render visual outputs
python scripts/train_and_visualize.py

# Lint and unit tests
ruff check src tests scripts
pytest
```
