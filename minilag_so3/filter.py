"""Strictly causal SO(3) Geodesic ADRC-MiniLag filter (MiniLag-v3-SO3) for SMPL/SMPL-X HMR.

Adapted and extended from Minilag Filter (Song et al., ISMAR 2023) with:
  1. Direct SO(3) Lie-group geodesic filtering (log/exp tangent space).
  2. Dual speed + acceleration adaptive bandwidth (eliminating startup & peak-turnaround lag).
  3. ADRC-inspired nonlinear innovation gain + C-infinity turnaround brake (eliminating abrupt-stop overshoot).
  4. Critically-damped 2nd-order vector filter for 3D root translation.

Zero lookahead, zero neural weights, pure NumPy (~0.4 ms/frame for 24 SMPL joints).
"""
from __future__ import annotations

import numpy as np


def _alpha_from_cutoff(cutoff: np.ndarray | float, dt: float):
    return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6) * max(float(dt), 1e-6)))


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Singularity-free Rodrigues exponential map so(3) -> SO(3). w: (..., 3) -> (..., 3, 3)."""
    w = np.asarray(w, dtype=np.float64)
    theta2 = np.sum(w * w, axis=-1)
    theta = np.sqrt(np.maximum(theta2, 0.0))
    small = theta < 1e-4
    t2 = theta2
    t4 = t2 * t2
    a = np.where(small, 1.0 - t2 / 6.0 + t4 / 120.0, np.sin(theta) / np.where(small, 1.0, theta))
    b = np.where(small, 0.5 - t2 / 24.0 + t4 / 720.0, (1.0 - np.cos(theta)) / np.where(small, 1.0, t2))
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]
    R = np.empty(w.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1.0 - b * (wy * wy + wz * wz)
    R[..., 0, 1] = b * wx * wy - a * wz
    R[..., 0, 2] = b * wx * wz + a * wy
    R[..., 1, 0] = b * wx * wy + a * wz
    R[..., 1, 1] = 1.0 - b * (wx * wx + wz * wz)
    R[..., 1, 2] = b * wy * wz - a * wx
    R[..., 2, 0] = b * wx * wz - a * wy
    R[..., 2, 1] = b * wy * wz + a * wx
    R[..., 2, 2] = 1.0 - b * (wx * wx + wy * wy)
    return R


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Shepperd rotation matrix -> canonical unit quaternion (w >= 0)."""
    R = np.asarray(R, dtype=np.float64)
    orig_shape = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)
    m00, m01, m02 = Rm[:, 0, 0], Rm[:, 0, 1], Rm[:, 0, 2]
    m10, m11, m12 = Rm[:, 1, 0], Rm[:, 1, 1], Rm[:, 1, 2]
    m20, m21, m22 = Rm[:, 2, 0], Rm[:, 2, 1], Rm[:, 2, 2]
    tr = m00 + m11 + m22
    q = np.empty((len(Rm), 4), dtype=np.float64)
    c0 = tr > 0.0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = (~c0) & (~c1) & (~c2)
    if np.any(c0):
        s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-16)) * 2.0
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (m21[c0] - m12[c0]) / s
        q[c0, 2] = (m02[c0] - m20[c0]) / s
        q[c0, 3] = (m10[c0] - m01[c0]) / s
    if np.any(c1):
        s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-16)) * 2.0
        q[c1, 0] = (m21[c1] - m12[c1]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (m01[c1] + m10[c1]) / s
        q[c1, 3] = (m02[c1] + m20[c1]) / s
    if np.any(c2):
        s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-16)) * 2.0
        q[c2, 0] = (m02[c2] - m20[c2]) / s
        q[c2, 1] = (m01[c2] + m10[c2]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (m12[c2] + m21[c2]) / s
    if np.any(c3):
        s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-16)) * 2.0
        q[c3, 0] = (m10[c3] - m01[c3]) / s
        q[c3, 1] = (m02[c3] + m20[c3]) / s
        q[c3, 2] = (m12[c3] + m21[c3]) / s
        q[c3, 3] = 0.25 * s
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-16)
    neg = q[:, 0] < 0.0
    q[neg] = -q[neg]
    return q.reshape(orig_shape + (4,))


def so3_log(R: np.ndarray) -> np.ndarray:
    """Singularity-free logarithm map SO(3) -> so(3). R: (..., 3, 3) -> (..., 3)."""
    q = _rotmat_to_quat(R)
    w = np.clip(q[..., 0], 0.0, 1.0)
    v = q[..., 1:4]
    vn = np.linalg.norm(v, axis=-1)
    small = vn < 1e-7
    half_theta = np.arctan2(vn, w)
    scale = np.where(small, 2.0 / np.maximum(w, 1e-8), 2.0 * half_theta / np.where(small, 1.0, vn))
    return v * scale[..., None]


class MiniLagV3SO3:
    """Strictly causal SO(3) Geodesic ADRC-MiniLag filter for multi-joint rotations.

    Supports both online frame-by-frame `step(R_t, timestamp_s)` and offline
    batch `filter_sequence(R_seq, fps=30.0)`.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta_v: float = 1.2,
        beta_a: float = 0.10,
        d_cutoff: float = 2.0,
        pred_rho: float = 0.45,
        vel_alpha: float = 0.45,
        delta_noise: float = 0.085,
        adrc_boost: float = 0.40,
        brake_gain: float = 3.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta_v = float(beta_v)
        self.beta_a = float(beta_a)
        self.d_cutoff = float(d_cutoff)
        self.pred_rho = float(pred_rho)
        self.vel_alpha = float(vel_alpha)
        self.delta_noise = float(delta_noise)
        self.adrc_boost = float(adrc_boost)
        self.brake_gain = float(brake_gain)
        self.reset()

    def reset(self):
        self._R_hat: np.ndarray | None = None
        self._omega_hat: np.ndarray | None = None
        self._omega_prev: np.ndarray | None = None
        self._alpha_hat: np.ndarray | None = None
        self._last_ts: float | None = None

    def step(self, R_raw: np.ndarray, timestamp_s: float) -> np.ndarray:
        """Filter one frame of (J, 3, 3) rotation matrices strictly causally."""
        R_in = np.asarray(R_raw, dtype=np.float64)
        ts = float(timestamp_s)
        if self._R_hat is None or self._last_ts is None:
            J = R_in.shape[0]
            self._R_hat = R_in.copy()
            self._omega_hat = np.zeros((J, 3), dtype=np.float64)
            self._omega_prev = np.zeros((J, 3), dtype=np.float64)
            self._alpha_hat = np.zeros((J, 3), dtype=np.float64)
            self._last_ts = ts
            return self._R_hat.astype(np.float32)

        te = float(np.clip(ts - self._last_ts, 1.0 / 240.0, 0.25))
        self._last_ts = ts
        a_d = float(_alpha_from_cutoff(self.d_cutoff, te))

        R_hat = self._R_hat
        omega_hat = self._omega_hat

        # 1. Geodesic forward velocity prediction
        step_pred = (self.pred_rho * te) * omega_hat
        R_pred = np.matmul(R_hat, so3_exp(step_pred))

        # 2. Tangent-space innovations
        e_hat = so3_log(np.matmul(np.swapaxes(R_hat, -1, -2), R_in))
        e_pred = so3_log(np.matmul(np.swapaxes(R_pred, -1, -2), R_in))

        # 3. C-infinity turnaround / abrupt-stop brake
        w_norm = np.linalg.norm(omega_hat, axis=-1, keepdims=True)
        ep_norm = np.linalg.norm(e_pred, axis=-1, keepdims=True)
        cos_align = np.sum(omega_hat * e_pred, axis=-1, keepdims=True) / (w_norm * ep_norm + 1e-4)
        overshoot_gate = 0.5 * (1.0 + np.tanh(self.brake_gain * cos_align))

        R_base = np.matmul(R_hat, so3_exp(overshoot_gate * step_pred))
        e_base = so3_log(np.matmul(np.swapaxes(R_base, -1, -2), R_in))
        eb_norm = np.linalg.norm(e_base, axis=-1, keepdims=True)

        # 4. Dual speed + acceleration adaptive cutoff (eliminates onset & peak-turnaround lag)
        omega_meas = e_hat / te
        alpha_meas = (omega_meas - self._omega_prev) / te
        self._alpha_hat = a_d * alpha_meas + (1.0 - a_d) * self._alpha_hat

        accel = np.linalg.norm(self._alpha_hat, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta_v * w_norm + self.beta_a * accel
        lam_base = _alpha_from_cutoff(cutoff, te)

        # 5. ADRC-inspired nonlinear innovation gain
        r = eb_norm / max(self.delta_noise, 1e-6)
        s_adrc = (r * r) / (1.0 + r * r)
        lam = lam_base + (1.0 - lam_base) * (self.adrc_boost * s_adrc)

        # 6. Geodesic update (bounded between R_base and R_in -> physically prevents overshoot)
        R_new = np.matmul(R_base, so3_exp(lam * e_base))
        omega_post = so3_log(np.matmul(np.swapaxes(R_hat, -1, -2), R_new)) / te
        self._omega_hat = self.vel_alpha * omega_post + (1.0 - self.vel_alpha) * (overshoot_gate * omega_hat)
        self._omega_prev = omega_meas
        self._R_hat = R_new
        return R_new.astype(np.float32)

    def filter_sequence(self, R_seq: np.ndarray, fps: float = 30.0) -> np.ndarray:
        """Filter an entire (T, J, 3, 3) rotation sequence strictly causally."""
        self.reset()
        T = len(R_seq)
        out = np.empty_like(R_seq, dtype=np.float32)
        dt = 1.0 / float(fps)
        for t in range(T):
            out[t] = self.step(R_seq[t], t * dt)
        return out


class CritDampedVecFilter:
    """Strictly causal 2nd-order critically damped vector filter (for 3D root translation)."""

    def __init__(
        self,
        min_cutoff: float = 2.4,
        beta_v: float = 0.8,
        beta_a: float = 0.04,
        zeta: float = 1.0,
        lead_tau: float = 0.014,
        delta_noise: float = 0.08,
        adrc_boost: float = 0.25,
        brake_gain: float = 3.0,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta_v = float(beta_v)
        self.beta_a = float(beta_a)
        self.zeta = float(zeta)
        self.lead_tau = float(lead_tau)
        self.delta_noise = float(delta_noise)
        self.adrc_boost = float(adrc_boost)
        self.brake_gain = float(brake_gain)
        self.reset()

    def reset(self):
        self._x_hat: np.ndarray | None = None
        self._vel: np.ndarray | None = None
        self._v_prev: np.ndarray | None = None
        self._a_ema: np.ndarray | None = None
        self._last_ts: float | None = None

    def step(self, x_raw: np.ndarray, timestamp_s: float) -> np.ndarray:
        x_in = np.asarray(x_raw, dtype=np.float64)
        ts = float(timestamp_s)
        if self._x_hat is None or self._last_ts is None:
            self._x_hat = x_in.copy()
            self._vel = np.zeros_like(x_in)
            self._v_prev = np.zeros_like(x_in)
            self._a_ema = np.zeros_like(x_in)
            self._last_ts = ts
            return self._x_hat.astype(np.float32)

        te = float(np.clip(ts - self._last_ts, 1.0 / 240.0, 0.25))
        self._last_ts = ts
        a_d = float(_alpha_from_cutoff(2.0, te))

        e_raw = x_in - self._x_hat
        e_norm = float(np.linalg.norm(e_raw))
        v_norm = float(np.linalg.norm(self._vel))
        v_meas = e_raw / te
        self._a_ema = a_d * ((v_meas - self._v_prev) / te) + (1.0 - a_d) * self._a_ema
        accel = float(np.linalg.norm(self._a_ema))

        fc = self.min_cutoff + self.beta_v * v_norm + self.beta_a * accel
        r = e_norm / max(self.delta_noise, 1e-6)
        fc_eff = fc * (1.0 + self.adrc_boost * 2.5 * (r * r) / (1.0 + r * r))
        h = min(2.0 * np.pi * fc_eff * te, 2.2)

        cos_align = float(np.dot(self._vel, e_raw)) / (v_norm * e_norm + 1e-4)
        align_gate = 0.5 * (1.0 + np.tanh(self.brake_gain * cos_align))
        v_eff = self._vel * (0.25 + 0.75 * align_gate)
        e_lead = e_raw + (self.lead_tau * align_gate) * v_eff
        step = (h * h * e_lead + te * v_eff) / (1.0 + 2.0 * self.zeta * h + h * h)
        s_norm = float(np.linalg.norm(step))
        max_s = (1.0 + 0.08 * align_gate) * e_norm + 1e-6
        if s_norm > max_s:
            step = step * (max_s / (s_norm + 1e-9))

        x_new = self._x_hat + step
        self._vel = step / te
        self._v_prev = v_meas
        self._x_hat = x_new
        return x_new.astype(np.float32)

    def filter_sequence(self, x_seq: np.ndarray, fps: float = 30.0) -> np.ndarray:
        self.reset()
        T = len(x_seq)
        out = np.empty_like(x_seq, dtype=np.float32)
        dt = 1.0 / float(fps)
        for t in range(T):
            out[t] = self.step(x_seq[t], t * dt)
        return out


class OneEuroFilter:
    """Standard causal One-Euro filter (Casiez et al., CHI 2012) for baseline comparison."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

    def filter_sequence(self, x_seq: np.ndarray, fps: float = 30.0) -> np.ndarray:
        arr = np.asarray(x_seq, dtype=np.float64)
        T = arr.shape[0]
        if T <= 1:
            return arr.astype(np.float32)
        te = 1.0 / float(fps)
        a_d = float(_alpha_from_cutoff(self.d_cutoff, te))
        out = np.empty_like(arr)
        out[0] = arr[0]
        x_prev = arr[0].copy()
        dx_hat = np.zeros_like(x_prev)
        for t in range(1, T):
            dx = (arr[t] - x_prev) / te
            dx_hat = a_d * dx + (1.0 - a_d) * dx_hat
            cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
            a = _alpha_from_cutoff(cutoff, te)
            x_prev = a * arr[t] + (1.0 - a) * x_prev
            out[t] = x_prev
        return out.astype(np.float32)


def filter_smpl_sequence(
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray | None = None,
    fps: float = 30.0,
    rot_kwargs: dict | None = None,
    transl_kwargs: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Plug-and-play helper: filter SMPL / SMPL-X axis-angle pose + optional 3D root transl.

    Args:
        global_orient: (T, 3) axis-angle radians.
        body_pose: (T, 69) for SMPL or (T, 63) for SMPL-X axis-angle radians.
        transl: optional (T, 3) root translation in metres.
        fps: sequence frame rate.
    Returns:
        (global_orient_f, body_pose_f, transl_f)
    """
    T = len(global_orient)
    J_body = body_pose.shape[1] // 3
    aa = np.concatenate([global_orient[:, None, :], body_pose.reshape(T, J_body, 3)], axis=1)
    R = so3_exp(aa)
    R_f = MiniLagV3SO3(**(rot_kwargs or {})).filter_sequence(R, fps=fps)
    aa_f = so3_log(R_f).astype(np.float32)
    tr_f = CritDampedVecFilter(**(transl_kwargs or {})).filter_sequence(transl, fps=fps) if transl is not None else None
    return aa_f[:, 0], aa_f[:, 1:].reshape(T, J_body * 3), tr_f
