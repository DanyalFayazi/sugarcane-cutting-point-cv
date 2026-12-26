"""1D Kalman filter + hydraulic slew-rate limiter for harvester base-cutter blade height."""

from __future__ import annotations

import numpy as np


class BladeHeightKalmanController:
    """Smooths noisy frame-by-frame cutting-point heights into stable hydraulic blade commands (cm)."""

    def __init__(
        self,
        initial_height_cm: float = 12.0,
        process_noise: float = 0.08,
        measurement_noise: float = 1.6,
        max_slew_cm_per_frame: float = 1.2,
        min_height_cm: float = 2.0,
        max_height_cm: float = 28.0,
    ) -> None:
        self.x = np.array([initial_height_cm, 0.0], dtype=float)  # [height_cm, velocity]
        self.P = np.eye(2, dtype=float) * 4.0
        self.F = np.array([[1.0, 1.0], [0.0, 0.85]], dtype=float)
        self.H = np.array([[1.0, 0.0]], dtype=float)
        self.Q = np.array([[process_noise, 0.0], [0.0, process_noise * 0.5]], dtype=float)
        self.R = np.array([[measurement_noise]], dtype=float)
        self.max_slew = max_slew_cm_per_frame
        self.min_h = min_height_cm
        self.max_h = max_height_cm
        self.last_command_cm = initial_height_cm

    def update(self, measured_height_cm: float) -> float:
        """Ingest one vision cutting-point height measurement and return rate-limited command (cm)."""
        # Predict
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # Update
        y = float(measured_height_cm) - float((self.H @ x_pred)[0])
        S = float((self.H @ P_pred @ self.H.T + self.R)[0, 0])
        K = (P_pred @ self.H.T) / S
        self.x = x_pred + K.flatten() * y
        self.P = (np.eye(2) - K @ self.H) @ P_pred

        # Apply physical hydraulic slew-rate and ground-safety bounds
        target = float(np.clip(self.x[0], self.min_h, self.max_h))
        delta = float(np.clip(target - self.last_command_cm, -self.max_slew, self.max_slew))
        self.last_command_cm = float(np.clip(self.last_command_cm + delta, self.min_h, self.max_h))
        return self.last_command_cm
