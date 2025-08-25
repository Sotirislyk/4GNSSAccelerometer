GNSS–IMU Fusion for a Floating Platform with 4 GNSS Antennas and a 3‑Axis Accelerometer
--------------------------------------------------------------------------------------
This module implements an end‑to‑end pipeline:
  1) GNSS geometric center + orientation (via Kabsch/Procrustes)
  2) Transform accelerometer to navigation frame, gravity removal
  3) Dead‑reckoning prediction
  4) Fusion via Complementary Filter and/or Kalman Filter

Coordinate convention: local ENU; gravity is g_n = [0, 0, +9.80665] (Up positive)
Author: (you)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np

# =========================
# Utility: Kabsch rotation
# =========================

def kabsch_rotation(P: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Compute rotation matrix R that best aligns body points B (m x 3)
    to navigation points P (m x 3) in least squares sense, assuming
    a proper rotation (no scaling). Handles m >= 3 non-collinear points.

    Steps: center both sets, SVD of H = P^T B, R = U V^T with det correction.
    Returns R such that: P ≈ B @ R^T  (or equivalently R ≈ argmin ||P - B R^T||)
    Here we use navigation-from-body: p ≈ R b.
    """
    assert P.shape[1] == 3 and B.shape[1] == 3
    m = P.shape[0]
    if m < 3:
        raise ValueError("Kabsch needs at least 3 points")

    Pc = P - P.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)

    H = Pc.T @ Bc
    U, S, Vt = np.linalg.svd(H)
    R = U @ Vt
    # Reflection handling
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    return R

# =====================================
# Geometry: body-fixed GNSS lever arms
# =====================================

def body_square_points(a: float = 1.24) -> np.ndarray:
    """Return the 4 GNSS offsets (4 x 3) in body frame for a square of side a centered at origin."""
    h = a / 2.0
    return np.array([
        [ +h, +h, 0.0 ],  # r1
        [ +h, -h, 0.0 ],  # r2
        [ -h, +h, 0.0 ],  # r3
        [ -h, -h, 0.0 ],  # r4
    ], dtype=float)

# ============================
# GNSS center & orientation
# ============================

def gnss_center_and_rotation(P4: np.ndarray, R_prev: Optional[np.ndarray],
                             a: float = 1.24, min_pts: int = 3) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Given GNSS positions for current epoch as (4 x 3) array P4 with possible NaNs,
    compute:
      - c_gnss: geometric center (mean of available antennas)
      - R: orientation matrix (navigation <- body) via Kabsch using available antennas (≥ min_pts)
      - mask: boolean vector of which antennas were valid

    If fewer than min_pts antennas are valid, R is returned as R_prev (or None if not available).
    """
    assert P4.shape == (4, 3)
    mask = ~np.isnan(P4).any(axis=1)
    valid = P4[mask]

    if valid.size == 0:
        c_gnss = np.full(3, np.nan)
    else:
        c_gnss = valid.mean(axis=0)

    R = None
    if valid.shape[0] >= min_pts:
        # Use the corresponding body points subset
        r_all = body_square_points(a)
        r_subset = r_all[mask]
        R = kabsch_rotation(valid, r_subset)
    else:
        R = R_prev  # fallback

    return c_gnss, R, mask

# ======================
# Strapdown utilities
# ======================

def rotate_and_remove_gravity(f_b: np.ndarray, R: Optional[np.ndarray], g: float = 9.80665) -> np.ndarray:
    """Return navigation-frame translational acceleration a_n = R f_b - g_n.
    If R is None, returns NaNs.
    """
    if R is None:
        return np.full(3, np.nan)
    g_n = np.array([0.0, 0.0, g])  # ENU: Up positive
    return R @ f_b - g_n

# ======================
# Complementary Filter
# ======================

@dataclass
class ComplementaryConfig:
    alpha_pos: float = 0.25  # blend for position
    beta_vel: float = 0.4    # blend for velocity

class ComplementaryFilter:
    def __init__(self, dt: float, cfg: ComplementaryConfig = ComplementaryConfig()):
        self.dt = float(dt)
        self.cfg = cfg
        self.c = np.zeros(3)
        self.v = np.zeros(3)
        self.initialized = False

    def step(self, c_gnss: np.ndarray, a_n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dt = self.dt
        if not self.initialized:
            if not np.any(np.isnan(c_gnss)):
                self.c = c_gnss.copy()
                self.v[:] = 0.0
                self.initialized = True
            else:
                # cannot initialize yet
                return np.full(3, np.nan), np.full(3, np.nan)

        # Prediction
        v_pred = self.v + a_n * dt if not np.any(np.isnan(a_n)) else self.v
        c_pred = self.c + self.v * dt + 0.5 * a_n * dt * dt if not np.any(np.isnan(a_n)) else (self.c + self.v * dt)

        # GNSS-centered velocity estimate (finite difference)
        if not np.any(np.isnan(c_gnss)):
            v_gnss = (c_gnss - self.c) / dt
        else:
            v_gnss = np.full(3, np.nan)

        # Blend
        c_out = c_pred.copy()
        v_out = v_pred.copy()
        if not np.any(np.isnan(c_gnss)):
            c_out = self.cfg.alpha_pos * c_gnss + (1.0 - self.cfg.alpha_pos) * c_pred
        if not np.any(np.isnan(v_gnss)):
            v_out = self.cfg.beta_vel * v_gnss + (1.0 - self.cfg.beta_vel) * v_pred

        self.c, self.v = c_out, v_out
        return c_out, v_out

# ================
# Kalman Filter
# ================

@dataclass
class KalmanConfig:
    sigma_a: float = 0.20          # m/s^2 (accelerometer / process noise level)
    sigma_gnss: float = 0.03       # m (GNSS position std)

class KalmanFilterCV:
    """
    Discrete Kalman filter with state x = [c; v] (6x1).
    Dynamics: x_t = F x_{t-1} + G a_n + w,   y_t = H x_t + v
    Q built from continuous white-accel model parameterized by sigma_a.
    """
    def __init__(self, dt: float, cfg: KalmanConfig = KalmanConfig()):
        self.dt = float(dt)
        self.cfg = cfg
        I3 = np.eye(3)
        Z3 = np.zeros((3, 3))
        self.F = np.block([[I3, dt * I3], [Z3, I3]])
        self.G = np.block([[0.5 * dt * dt * I3], [dt * I3]])
        self.H = np.block([ [I3, Z3] ])

        # Process noise from white-acceleration spectral density (discretized)
        s2 = cfg.sigma_a ** 2
        Q11 = (dt**4) / 4.0 * s2 * I3
        Q12 = (dt**3) / 2.0 * s2 * I3
        Q22 = (dt**2) * s2 * I3
        self.Q = np.block([[Q11, Q12], [Q12, Q22]])

        self.R = (cfg.sigma_gnss ** 2) * I3

        self.x = np.zeros(6)
        self.P = np.eye(6) * 1e3  # large initial uncertainty
        self.initialized = False

    def initialize_with_position(self, c0: np.ndarray):
        self.x[:3] = c0
        self.x[3:] = 0.0
        self.P = np.eye(6)
        self.initialized = True

    def step(self, c_gnss: np.ndarray, a_n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dt = self.dt
        if not self.initialized:
            if not np.any(np.isnan(c_gnss)):
                self.initialize_with_position(c_gnss)
            else:
                return np.full(3, np.nan), np.full(3, np.nan)

        # Predict
        self.x = self.F @ self.x + self.G @ a_n
        self.P = self.F @ self.P @ self.F.T + self.Q

        # Update (if GNSS available)
        if not np.any(np.isnan(c_gnss)):
            y = c_gnss
            S = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S)
            innovation = y - (self.H @ self.x)
            self.x = self.x + K @ innovation
            self.P = (np.eye(6) - K @ self.H) @ self.P

        c = self.x[:3].copy()
        v = self.x[3:].copy()
        return c, v

# ======================================
# Main runner: end-to-end fusion
# ======================================

@dataclass
class FusionConfig:
    dt: float = 0.1  # 10 Hz
    a_side: float = 1.24
    gravity: float = 9.80665
    # Orientation smoothing (exponential). 0 = use raw R, 1 = keep previous R.
    R_smoothing: float = 0.1
    # Filters
    use_complementary: bool = True
    use_kalman: bool = True
    complementary: ComplementaryConfig = ComplementaryConfig()
    kalman: KalmanConfig = KalmanConfig()


def slerp_R(R_prev: np.ndarray, R_new: np.ndarray, lam: float) -> np.ndarray:
    """Simple exponential smoothing in SO(3) using matrix log/exp approximation.
    lam in [0,1]: 0 keeps new, 1 keeps previous. For small angles it acts like lerp.
    """
    if R_prev is None or R_new is None:
        return R_new
    # Log map via skew-symmetric part of relative rotation
    R_rel = R_prev.T @ R_new
    # Ensure numerical stability
    U, _, Vt = np.linalg.svd(R_rel)
    R_rel = U @ Vt
    # Convert to axis-angle (approx via logarithm)
    theta = np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))
    if theta < 1e-9:
        return R_prev
    k = (R_rel - R_rel.T) / (2.0 * np.sin(theta))
    w = np.array([k[2,1], k[0,2], k[1,0]])  # axial vector
    theta_blend = (1.0 - lam) * theta
    # Rodrigues formula for blended rotation
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    R_blend = np.eye(3) + np.sin(theta_blend) * K + (1 - np.cos(theta_blend)) * (K @ K)
    return R_prev @ R_blend


def fuse_gnss_imu(
    gnss_positions: np.ndarray,
    accel_body: np.ndarray,
    cfg: FusionConfig = FusionConfig(),
) -> Dict[str, np.ndarray]:
    """
    Run the full pipeline.

    Parameters
    ----------
    gnss_positions : np.ndarray
        Shape (N, 4, 3). May contain NaNs for missing antennas at given epochs.
    accel_body : np.ndarray
        Shape (N, 3). Specific force in body frame (m/s^2).
    cfg : FusionConfig
        Configuration parameters.

    Returns
    -------
    dict with keys (arrays of shape (N,3)):
        'c_gnss'        : GNSS geometric center per epoch
        'R'             : rotation matrices flattened (N, 3, 3)
        'a_nav'         : navigation accelerations
        'comp_pos'      : complementary-filter position (if enabled)
        'comp_vel'      : complementary-filter velocity (if enabled)
        'kf_pos'        : Kalman-filter position (if enabled)
        'kf_vel'        : Kalman-filter velocity (if enabled)
    """
    N = gnss_positions.shape[0]
    assert gnss_positions.shape == (N, 4, 3)
    assert accel_body.shape == (N, 3)

    c_gnss = np.full((N, 3), np.nan)
    R_all = np.full((N, 3, 3), np.nan)
    a_nav = np.full((N, 3), np.nan)

    comp_pos = np.full((N, 3), np.nan)
    comp_vel = np.full((N, 3), np.nan)
    kf_pos = np.full((N, 3), np.nan)
    kf_vel = np.full((N, 3), np.nan)

    R_prev = None
    # Initialize filters
    if cfg.use_complementary:
        comp = ComplementaryFilter(cfg.dt, cfg.complementary)
    else:
        comp = None
    if cfg.use_kalman:
        kf = KalmanFilterCV(cfg.dt, cfg.kalman)
    else:
        kf = None

    for t in range(N):
        P4 = gnss_positions[t]
        f_b = accel_body[t]
        c_t, R_t, mask = gnss_center_and_rotation(P4, R_prev, a=cfg.a_side)

        # Smooth orientation if both prev and new exist
        if R_t is not None and R_prev is not None:
            R_t = slerp_R(R_prev, R_t, cfg.R_smoothing)
        if R_t is not None:
            R_prev = R_t

        c_gnss[t] = c_t
        if R_t is not None:
            R_all[t] = R_t

        a_n = rotate_and_remove_gravity(f_b, R_t, cfg.gravity)
        a_nav[t] = a_n

        # Complementary filter
        if comp is not None and not np.any(np.isnan(a_n)):
            c_comp, v_comp = comp.step(c_t, a_n)
            comp_pos[t] = c_comp
            comp_vel[t] = v_comp

        # Kalman filter
        if kf is not None and not np.any(np.isnan(a_n)):
            c_kf, v_kf = kf.step(c_t, a_n)
            kf_pos[t] = c_kf
            kf_vel[t] = v_kf

    out = {
        'c_gnss': c_gnss,
        'R': R_all,
        'a_nav': a_nav,
    }
    if cfg.use_complementary:
        out['comp_pos'] = comp_pos
        out['comp_vel'] = comp_vel
    if cfg.use_kalman:
        out['kf_pos'] = kf_pos
        out['kf_vel'] = kf_vel
    return out

# ======================
# Example usage (stub)
# ======================
if __name__ == "__main__":
    # Example with synthetic placeholders (replace with real data arrays)
    N = 1000
    dt = 0.1

    # Create dummy circular motion + small heave
    t = np.arange(N) * dt
    true_c = np.stack([
        2.0 * np.cos(0.2 * t),
        2.0 * np.sin(0.2 * t),
        0.3 * np.sin(0.5 * t)
    ], axis=1)
    true_v = np.gradient(true_c, dt, axis=0)
    true_a = np.gradient(true_v, dt, axis=0)

    # Body orientation: slow yawing (for demo only)
    yaw = 0.3 * np.sin(0.1 * t)
    def Rz(th):
        c, s = np.cos(th), np.sin(th)
        return np.array([[c, -s, 0],[s, c, 0],[0,0,1]])

    # Body points
    r_all = body_square_points(1.24)  # (4,3)

    # Generate GNSS antenna positions (navigation frame)
    gnss_positions = np.zeros((N, 4, 3))
    for i in range(N):
        Rbi = Rz(yaw[i])
        for k in range(4):
            gnss_positions[i, k] = true_c[i] + (Rbi @ r_all[k])
    # Add GNSS noise
    gnss_positions += np.random.normal(0, 0.03, size=gnss_positions.shape)

    # Accelerometer specific force: a_b = R^T (a_n + g)
    g_n = np.array([0,0,9.80665])
    accel_body = np.zeros((N,3))
    for i in range(N):
        Rbi = Rz(yaw[i])
        accel_body[i] = Rbi.T @ (true_a[i] + g_n)
    # Add IMU noise
    accel_body += np.random.normal(0, 0.15, size=accel_body.shape)

    # Run fusion
    cfg = FusionConfig(dt=dt, use_complementary=True, use_kalman=True)
    result = fuse_gnss_imu(gnss_positions, accel_body, cfg)

    # Print last estimates
    print("Final comp pos:", result.get('comp_pos', np.nan)[-1])
    print("Final kf pos:", result.get('kf_pos', np.nan)[-1])
