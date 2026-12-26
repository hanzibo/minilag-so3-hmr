"""Evaluation metrics for causal HMR temporal filtering:
  - Classic accuracy & smoothness: MPJPE, PA-MPJPE, PVE, Accel Error, Jitter, Root Accel
  - 3 Dynamic distortion metrics:
      1. Fast-End Local Shift-Lag (tau_end, ms) & Lag-Error Attribution (dE_lag, mm)
      2. True Directional Abrupt-Stop Overshoot (DSO, mm / P95 / rate)
      3. Prominence-Normalized Peak Excursion Attenuation (PEA_cmp, % / mm)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, peak_prominences


def _procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-frame similarity Procrustes alignment: pred, gt (T, J, 3) -> aligned pred."""
    T = pred.shape[0]
    out = np.empty_like(pred, dtype=np.float64)
    for t in range(T):
        X = pred[t].astype(np.float64)
        Y = gt[t].astype(np.float64)
        muX = X.mean(axis=0, keepdims=True)
        muY = Y.mean(axis=0, keepdims=True)
        X0 = X - muX
        Y0 = Y - muY
        varX = float(np.sum(X0 * X0))
        if varX < 1e-12:
            out[t] = X - muX + muY
            continue
        U, S, Vt = np.linalg.svd(X0.T @ Y0)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            S[-1] *= -1
            R = Vt.T @ U.T
        scale = float(np.sum(S)) / varX
        out[t] = scale * (X0 @ R.T) + muY
    return out


def compute_classic_metrics(
    pred_j14: np.ndarray,
    gt_j14: np.ndarray,
    pve_per_frame_mm: np.ndarray | None = None,
    pred_root_cam: np.ndarray | None = None,
    gt_root_cam: np.ndarray | None = None,
    fps: float = 30.0,
) -> dict[str, float]:
    """Compute MPJPE (mm), PA-MPJPE (mm), PVE (mm), Accel Err (m/s^2), Jitter (100 m/s^3)."""
    p = np.asarray(pred_j14, dtype=np.float64)
    g = np.asarray(gt_j14, dtype=np.float64)
    mpjpe = float(np.linalg.norm(p - g, axis=-1).mean() * 1000.0)
    pa_pred = _procrustes_align(p, g)
    pa_mpjpe = float(np.linalg.norm(pa_pred - g, axis=-1).mean() * 1000.0)
    pve = float(np.mean(pve_per_frame_mm)) if pve_per_frame_mm is not None else float('nan')

    acc_p = (p[2:] - 2.0 * p[1:-1] + p[:-2]) * (fps ** 2)
    acc_g = (g[2:] - 2.0 * g[1:-1] + g[:-2]) * (fps ** 2)
    accel_err = float(np.linalg.norm(acc_p - acc_g, axis=-1).mean())

    jerk_p = (p[3:] - 3.0 * p[2:-1] + 3.0 * p[1:-2] - p[:-3]) * (fps ** 3)
    jitter = float(np.linalg.norm(jerk_p, axis=-1).mean() / 100.0)

    out = {
        'mpjpe_mm': mpjpe,
        'pa_mpjpe_mm': pa_mpjpe,
        'pve_mm': pve,
        'accel_err_ms2': accel_err,
        'jitter_100': jitter,
    }
    if pred_root_cam is not None and gt_root_cam is not None:
        pr = np.asarray(pred_root_cam, dtype=np.float64)
        gr = np.asarray(gt_root_cam, dtype=np.float64)
        r_acc_p = (pr[2:] - 2.0 * pr[1:-1] + pr[:-2]) * (fps ** 2)
        r_acc_g = (gr[2:] - 2.0 * gr[1:-1] + gr[:-2]) * (fps ** 2)
        out['root_accel_err_ms2'] = float(np.linalg.norm(r_acc_p - r_acc_g, axis=-1).mean())
    return out


def _interp_shift(arr: np.ndarray, shift_frames: float) -> np.ndarray:
    T = arr.shape[0]
    idx = np.clip(np.arange(T, dtype=np.float64) + shift_frames, 0.0, T - 1.0)
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (idx - i0)[:, None, None]
    return (1.0 - w) * arr[i0] + w * arr[i1]


def detect_abrupt_stop_events(ref: np.ndarray, fps: float = 30.0) -> list[dict]:
    """Reference-only abrupt deceleration / stop event detector."""
    T, J, _ = ref.shape
    vel = np.zeros((T, J), dtype=np.float64)
    vel[1:] = np.linalg.norm(ref[1:] - ref[:-1], axis=-1) * fps
    events = []
    w_pre, w_post = 6, 6
    for j in range(J):
        last_t = -100
        for t0 in range(w_pre, T - w_post):
            if t0 - last_t < 8:
                continue
            v_peak = float(vel[t0 - w_pre:t0, j].max())
            if v_peak >= 1.2 and float(vel[t0, j]) <= 0.45 * v_peak:
                dvec = ref[t0, j] - ref[t0 - 3, j]
                norm = float(np.linalg.norm(dvec))
                if norm < 0.06:
                    continue
                u_hat = dvec / norm
                x_max = float((ref[t0 - 1:t0 + w_post + 1, j] @ u_hat).max())
                events.append({'joint': j, 't0': t0, 'u_hat': u_hat, 'x_max': x_max})
                last_t = t0
    return events


def detect_prominent_excursion_peaks(ref: np.ndarray, limb_idx: list[int]) -> list[dict]:
    """Reference-only detector for prominent peak-to-trough limb excursions along XYZ."""
    peaks = []
    T = ref.shape[0]
    for j in limb_idx:
        for ax in range(3):
            sig = ref[:, j, ax]
            for sign in (1.0, -1.0):
                s = sign * sig
                p_idx, _ = find_peaks(s, prominence=0.18, distance=8)
                if len(p_idx) == 0:
                    continue
                proms, left_bases, right_bases = peak_prominences(s, p_idx)
                for pk, prom, lb, rb in zip(p_idx, proms, left_bases, right_bases):
                    if 3 <= pk < T - 3 and prom >= 0.18:
                        base_val = float(max(s[lb], s[rb]))
                        peaks.append({
                            'joint': j, 'axis': ax, 'sign': sign, 't': int(pk),
                            'lb': int(lb), 'rb': int(rb), 'ref_prom': float(s[pk] - base_val),
                        })
    return peaks


def compute_dynamic_distortion_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    end_idx: list[int],
    limb_idx: list[int],
    stops: list[dict] | None = None,
    peaks: list[dict] | None = None,
    fps: float = 30.0,
) -> dict[str, float]:
    """Compute the 3 dynamic distortion metrics relative to reference (Raw or GT)."""
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    T = len(r)
    dt_ms = 1000.0 / float(fps)

    # 1. Fast-End Local Shift-Lag (sub-ms parabolic refinement)
    vel_r = np.zeros((T, r.shape[1]), dtype=np.float64)
    vel_r[1:-1] = np.linalg.norm(r[2:] - r[:-2], axis=-1) * (0.5 * fps)
    frame_speed = vel_r.mean(axis=1)
    thr_fast = float(np.percentile(frame_speed, 75))
    mask_fast = frame_speed >= thr_fast
    mask_fast[:6] = False
    mask_fast[max(6, T - 6):] = False
    if not mask_fast.any():
        mask_fast[6:max(7, T - 6)] = True

    shifts = np.linspace(-5.0, 5.0, 101)  # 0.1-frame grid + parabolic refinement
    errs = np.array([
        float(np.linalg.norm(_interp_shift(p, float(sh))[mask_fast][:, end_idx] - r[mask_fast][:, end_idx], axis=-1).mean() * 1000.0)
        for sh in shifts
    ])
    err0 = float(errs[len(shifts) // 2])
    bi = int(np.argmin(errs))
    best_sh = float(shifts[bi])
    best_err = float(errs[bi])
    if 0 < bi < len(shifts) - 1:
        y0, y1, y2 = errs[bi - 1], errs[bi], errs[bi + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 1.0:
                best_sh = float(shifts[bi] + delta * (shifts[1] - shifts[0]))
                best_err = min(best_err, float(np.linalg.norm(_interp_shift(p, best_sh)[mask_fast][:, end_idx] - r[mask_fast][:, end_idx], axis=-1).mean() * 1000.0))

    # 2. True Directional Abrupt-Stop Overshoot (DSO)
    if stops is None:
        stops = detect_abrupt_stop_events(r, fps=fps)
    if stops:
        os_vals = [
            float(max(0.0, ((p[ev['t0']:ev['t0'] + 7, ev['joint']] @ ev['u_hat']).max() - ev['x_max']) * 1000.0))
            for ev in stops
        ]
        dso_mean = float(np.mean(os_vals))
        dso_p95 = float(np.percentile(os_vals, 95))
    else:
        dso_mean, dso_p95 = 0.0, 0.0

    # 3. Prominence-Normalized Peak Excursion Attenuation (PEA)
    if peaks is None:
        peaks = detect_prominent_excursion_peaks(r, limb_idx)
    if peaks:
        comp_pct, sgn_pct = [], []
        tol = 3
        for pk in peaks:
            s_p = pk['sign'] * p[:, pk['joint'], pk['axis']]
            p_pk = float(s_p[max(0, pk['t'] - tol):min(T, pk['t'] + tol + 1)].max())
            p_lb = float(s_p[max(0, pk['lb'] - tol):min(T, pk['lb'] + tol + 1)].min())
            p_rb = float(s_p[max(0, pk['rb'] - tol):min(T, pk['rb'] + tol + 1)].min())
            pct = 100.0 * (pk['ref_prom'] - (p_pk - max(p_lb, p_rb))) / max(pk['ref_prom'], 1e-6)
            sgn_pct.append(pct)
            comp_pct.append(max(0.0, pct))
        pea_cmp = float(np.mean(comp_pct))
        pea_sgn = float(np.mean(sgn_pct))
    else:
        pea_cmp, pea_sgn = 0.0, 0.0

    return {
        'tau_end_ms': best_sh * dt_ms,
        'dE_lag_mm': max(0.0, err0 - best_err),
        'dso_mean_mm': dso_mean,
        'dso_p95_mm': dso_p95,
        'pea_compress_pct': pea_cmp,
        'pea_signed_pct': pea_sgn,
    }
