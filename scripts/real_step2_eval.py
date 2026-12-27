#!/usr/bin/env python3
"""Step 2 & 3: Run 4 temporal filters (One-Euro, MiniLag-v3-SO3, Butterworth 5Hz, SmoothNet W=32)
on all 10 real-world Gemini 336L FAB-H sequences, evaluate both GT-marker-referenced metrics
and unlabeled full-body smoothness metrics, and generate diagnostic plots.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path('/home/hzb/Work/minilag-so3-hmr')
STUDIO_ROOT = Path('/home/hzb/Work/sam3d-body-deploy')
SMOOTHNET_ROOT = Path('/run/media/hzb/Data/research/vision_imu_hmr/baselines/SmoothNet')
for p in (str(REPO_ROOT), str(STUDIO_ROOT), str(STUDIO_ROOT / 'scripts/hmr_tsb'), str(STUDIO_ROOT / 'third_party/FAB'), str(SMOOTHNET_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation
import torch

from bench.body_models import SMPL
from hmr_tsb_protocol import C
from temporal_v2_common import rot6d_to_rotmat_torch, rotmat_to_6d_np

from minilag_so3 import CritDampedVecFilter, MiniLagV3SO3, OneEuroFilter
from scripts.eval_aistpp_test import load_smoothnet, run_smoothnet_p6

CACHE_DIR = Path('/tmp/gemini_real_eval/fab_cache')
OUT_DIR = Path('/tmp/gemini_real_eval')
FILTER_CACHE = OUT_DIR / 'filtered_cache'
FILTER_CACHE.mkdir(parents=True, exist_ok=True)


def _r6_to_R(p6: np.ndarray) -> np.ndarray:
    return rot6d_to_rotmat_torch(torch.from_numpy(p6.astype(np.float32))).numpy().astype(np.float32)


def _bw_zero_phase(x: np.ndarray, fps: float, fc: float = 5.0, order: int = 2) -> np.ndarray:
    b, a = butter(order, fc / (0.5 * fps), btype='low')
    return filtfilt(b, a, np.asarray(x, dtype=np.float64), axis=0).astype(np.float32)


def _parabolic_peak(y: np.ndarray, idx: int) -> float:
    if 0 < idx < len(y) - 1:
        y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 1.0:
                return float(idx) + delta
    return float(idx)


def xcorr_velocity_lag_ms(w: np.ndarray, g: np.ndarray, fps: float, max_lag: int = 10) -> float:
    """Sub-frame cross-correlation lag (ms) of velocity w_dot relative to reference g_dot.
    Positive means w lags behind g."""
    vw = np.gradient(w.astype(np.float64), 1.0 / fps, axis=0)
    vg = np.gradient(g.astype(np.float64), 1.0 / fps, axis=0)
    # Trim edges by 2 frames
    vw, vg = vw[2:-2], vg[2:-2]
    lags = np.arange(-max_lag, max_lag + 1)
    scores = np.zeros(len(lags), dtype=np.float64)
    for i, d in enumerate(lags):
        if d >= 0:
            a, b = vw[d:], vg[:len(vg) - d]
        else:
            a, b = vw[:len(vw) + d], vg[-d:]
        num = np.sum(a * b)
        den = np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12
        scores[i] = num / den
    best_i = int(np.argmax(scores))
    sub_i = _parabolic_peak(scores, best_i)
    lag_frames = float(lags[0]) + sub_i
    return lag_frames * (1000.0 / fps)


def project_2d(pts3d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """pts3d: (..., 3), K: (3, 3) -> (..., 2)."""
    z = np.maximum(pts3d[..., 2:3], 1e-4)
    uvw = pts3d @ K.T
    return uvw[..., :2] / z


@torch.inference_mode()
def decode_j24_cam(smpl_model, R_24: np.ndarray, betas: np.ndarray, transl: np.ndarray, j24_reg_t: torch.Tensor, device: torch.device) -> np.ndarray:
    T = len(R_24)
    aa = Rotation.from_matrix(R_24.reshape(-1, 3, 3)).as_rotvec().reshape(T, 24, 3).astype(np.float32)
    j_list = []
    for s in range(0, T, 128):
        e = min(T, s + 128)
        out = smpl_model(
            global_orient=torch.from_numpy(aa[s:e, 0]).to(device),
            body_pose=torch.from_numpy(aa[s:e, 1:].reshape(e - s, 69)).to(device),
            betas=torch.from_numpy(betas[s:e]).to(device),
            transl=torch.from_numpy(transl[s:e].astype(np.float32)).to(device),
        )
        v = out[0] if isinstance(out, (tuple, list)) else out.vertices
        j24 = torch.einsum('jv,bvc->bjc', j24_reg_t, v)
        j_list.append(j24.cpu().numpy().astype(np.float32))
    return np.concatenate(j_list, axis=0)


def analyze_abrupt_stop(w: np.ndarray, g_clean: np.ndarray, fps: float):
    """Detect the physical abrupt-stop instant from GT marker g_clean and measure
    directional stop overshoot (mm) and settling behavior."""
    vg = np.gradient(g_clean, 1.0 / fps, axis=0)
    spd_g = np.linalg.norm(vg, axis=-1)
    # Peak raise speed
    t_peak_v = int(np.argmax(spd_g[5:-15])) + 5
    peak_spd = float(spd_g[t_peak_v])
    # First frame after peak_v where speed drops below 12% of peak (or 0.12 m/s)
    thr = max(0.12, 0.12 * peak_spd)
    t_stop = t_peak_v + 1
    while t_stop < len(spd_g) - 10 and spd_g[t_stop] > thr:
        t_stop += 1
    # Approach direction (from t_peak_v to t_stop)
    disp = g_clean[t_stop] - g_clean[t_peak_v]
    u = disp / (np.linalg.norm(disp) + 1e-8)
    # Settled hold plateau: [t_stop + 10, min(N, t_stop + 32)]
    s0 = min(len(w) - 5, t_stop + 10)
    s1 = min(len(w), t_stop + 32)
    w_settled = np.median(w[s0:s1], axis=0)
    # Overshoot window: [max(0, t_stop - 2), min(N, t_stop + 14)]
    o0 = max(0, t_stop - 2)
    o1 = min(len(w), t_stop + 14)
    proj = (w[o0:o1] - w_settled[None, :]) @ u
    dso_mm = float(max(0.0, np.max(proj)) * 1000.0)
    # Also compute signed peak-to-settled excursion along u for diagnostics
    return {
        't_peak_v': t_peak_v,
        't_stop': t_stop,
        'dso_mm': dso_mm,
        'u': u,
        'w_settled': w_settled,
    }


def analyze_abrupt_return(w: np.ndarray, w_raw: np.ndarray, g_clean: np.ndarray, fps: float):
    """Detect the physical peak excursion of the raise-and-return motion from GT marker
    and measure peak excursion attenuation (PEA %) and peak turnaround timing lag (ms)."""
    g0 = np.median(g_clean[:12], axis=0)
    dg = np.linalg.norm(g_clean - g0[None, :], axis=-1)
    t_peak_gt_i = int(np.argmax(dg[10:-10])) + 10
    t_peak_gt = _parabolic_peak(dg, t_peak_gt_i)
    # Raise unit direction from rest to peak
    u = g_clean[t_peak_gt_i] - g0
    u = u / (np.linalg.norm(u) + 1e-8)

    w0 = np.median(w[:12], axis=0)
    wr0 = np.median(w_raw[:12], axis=0)
    dw = (w - w0[None, :]) @ u
    dwr = (w_raw - wr0[None, :]) @ u

    lo = max(1, t_peak_gt_i - 8)
    hi = min(len(w) - 1, t_peak_gt_i + 9)
    sub_w = dw[lo:hi]
    sub_wr = dwr[lo:hi]
    pk_i = int(np.argmax(sub_w)) + lo
    t_peak_w = _parabolic_peak(dw, pk_i)

    peak_w = float(np.max(sub_w))
    peak_raw = float(np.max(sub_wr))
    peak_gt = float((g_clean[t_peak_gt_i] - g0) @ u)

    pea_vs_raw_pct = float((peak_raw - peak_w) / max(peak_raw, 1e-6) * 100.0)
    pea_vs_gt_pct = float((peak_gt - peak_w) / max(peak_gt, 1e-6) * 100.0)
    tau_peak_gt_ms = float((t_peak_w - t_peak_gt) * (1000.0 / fps))
    return {
        't_peak_gt': t_peak_gt,
        't_peak_gt_i': t_peak_gt_i,
        't_peak_w': t_peak_w,
        'peak_w_mm': peak_w * 1000.0,
        'peak_raw_mm': peak_raw * 1000.0,
        'peak_gt_mm': peak_gt * 1000.0,
        'pea_vs_raw_pct': pea_vs_raw_pct,
        'pea_vs_gt_pct': pea_vs_gt_pct,
        'tau_peak_gt_ms': tau_peak_gt_ms,
    }


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    smpl_neutral = SMPL(C.SMPL_DIR / 'SMPL_NEUTRAL.pkl').to(device).eval()
    j24_reg_t = smpl_neutral.J_regressor.to(device).float()
    sn32 = load_smoothnet(32, device)

    npz_files = sorted(CACHE_DIR.glob('20261227_*.npz'))
    print(f'[Step 2/3] Evaluating {len(npz_files)} real sequences...', flush=True)

    METHODS = [
        'Raw (FAB-H)',
        'One-Euro (2.0, 5.0)',
        'One-Euro (1.0, 0.05)',
        'MiniLag-v3-SO3',
        'Butterworth 5Hz',
        'SmoothNet W=32',
    ]

    per_seq_results = []
    agg = {m: [] for m in METHODS}

    for npz_p in npz_files:
        d = np.load(npz_p, allow_pickle=True)
        seq_name = str(d['seq_name'])
        action_type = str(d['action_type'])
        K_A = np.asarray(d['K_A'], dtype=np.float32)
        time_s = np.asarray(d['time_s'], dtype=np.float64)
        ball_xyz = np.asarray(d['ball_xyz'], dtype=np.float64)
        ball_valid = np.asarray(d['ball_valid'], dtype=bool)
        go = np.asarray(d['pred_smpl_global_orient_cam'], dtype=np.float32)
        bp = np.asarray(d['pred_smpl_body_pose_cam'], dtype=np.float32)
        bt = np.asarray(d['pred_smpl_betas_cam'], dtype=np.float32)
        tr = np.asarray(d['pred_smpl_transl_cam_m'], dtype=np.float32)
        T = len(go)
        fps = float((T - 1) / max(time_s[-1] - time_s[0], 1e-6))

        # Valid prefix (0..148)
        N = int(np.where(ball_valid)[0][-1]) + 1
        # Interpolate any isolated invalid frame inside 0..N-1 if any
        g_raw = ball_xyz[:N].copy()
        for c in range(3):
            bad = ~ball_valid[:N]
            if np.any(bad):
                ok = ~bad
                g_raw[bad, c] = np.interp(np.where(bad)[0], np.where(ok)[0], g_raw[ok, c])
        # Zero-phase 10 Hz clean GT for velocity/accel differentiation (zero phase shift!)
        g_clean = _bw_zero_phase(g_raw, fps=fps, fc=10.0, order=2).astype(np.float64)
        g_vel = np.gradient(g_clean, 1.0 / fps, axis=0)
        g_acc = np.gradient(g_vel, 1.0 / fps, axis=0)
        g_spd = np.linalg.norm(g_vel, axis=-1)

        # Stationary mask from GT marker (speed < 0.05 m/s, eroded by 4 frames so no transition edges)
        stat_raw = g_spd < 0.05
        stat_mask = stat_raw.copy()
        for k in range(1, 5):
            stat_mask[k:] &= stat_raw[:-k]
            stat_mask[:-k] &= stat_raw[k:]
        # Trim 2 border frames for finite differences
        stat_mask[:2] = False
        stat_mask[-2:] = False

        # Prepare raw rotation matrices & 6D
        aa = np.concatenate([go[:, None, :], bp.reshape(T, 23, 3)], axis=1)
        R_raw = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(T, 24, 3, 3).astype(np.float32)
        p6_raw = rotmat_to_6d_np(R_raw)

        # Run all filters
        filtered_R_tr = {}
        filtered_R_tr['Raw (FAB-H)'] = (R_raw, tr)

        # One-Euro (2.0, 5.0) - best swept representative
        oe_best = OneEuroFilter(min_cutoff=2.0, beta=5.0, d_cutoff=1.0)
        filtered_R_tr['One-Euro (2.0, 5.0)'] = (
            _r6_to_R(oe_best.filter_sequence(p6_raw, fps=fps)),
            oe_best.filter_sequence(tr, fps=fps),
        )

        # One-Euro (1.0, 0.05) - classic default
        oe_cls = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
        filtered_R_tr['One-Euro (1.0, 0.05)'] = (
            _r6_to_R(oe_cls.filter_sequence(p6_raw, fps=fps)),
            oe_cls.filter_sequence(tr, fps=fps),
        )

        # MiniLag-v3-SO3 (Opt default)
        ml_rot = MiniLagV3SO3()
        ml_tr = CritDampedVecFilter()
        filtered_R_tr['MiniLag-v3-SO3'] = (
            ml_rot.filter_sequence(R_raw, fps=fps),
            ml_tr.filter_sequence(tr, fps=fps),
        )

        # Butterworth 5Hz (Non-Causal)
        filtered_R_tr['Butterworth 5Hz'] = (
            _r6_to_R(_bw_zero_phase(p6_raw, fps=fps, fc=5.0)),
            _bw_zero_phase(tr, fps=fps, fc=5.0),
        )

        # SmoothNet W=32 (Non-Causal; pose only, raw transl as in official SmoothNet)
        filtered_R_tr['SmoothNet W=32'] = (
            _r6_to_R(run_smoothnet_p6(sn32, 32, p6_raw, device)),
            tr.copy(),
        )

        # Decode 24 SMPL joints in Camera-A frame for all methods
        j24_map = {}
        for m in METHODS:
            R_m, tr_m = filtered_R_tr[m]
            j24_map[m] = decode_j24_cam(smpl_neutral, R_m, bt, tr_m, j24_reg_t, device)

        # Save filtered results for video rendering
        save_dict = {'time_s': time_s, 'ball_xyz': ball_xyz, 'ball_valid': ball_valid, 'K_A': K_A, 'betas': bt}
        for idx_m, m in enumerate(METHODS):
            R_m, tr_m = filtered_R_tr[m]
            save_dict[f'R_{idx_m}'] = R_m
            save_dict[f'tr_{idx_m}'] = tr_m
            save_dict[f'j24_{idx_m}'] = j24_map[m]
        np.savez_compressed(FILTER_CACHE / f'{seq_name}.npz', **save_dict)

        # Reference raw right wrist (joint 21) & 2D projections
        j24_raw = j24_map['Raw (FAB-H)'][:N].astype(np.float64)
        w_raw = j24_raw[:, 21, :]
        w_raw_mean = w_raw.mean(axis=0)
        g_mean = g_raw.mean(axis=0)
        p2d_raw = project_2d(j24_raw, K_A.astype(np.float64))

        # Raw GT lag (for computing pure added filter lag)
        tau_gt_raw = xcorr_velocity_lag_ms(w_raw, g_clean, fps=fps)

        seq_rec = {'seq_name': seq_name, 'action_type': action_type, 'fps': fps, 'N': N, 'n_stat': int(stat_mask.sum()), 'methods': {}}
        for m in METHODS:
            j24 = j24_map[m][:N].astype(np.float64)
            w = j24[:, 21, :]

            # 1. Marker-aligned dynamic wrist RMSE (mm) using Raw's mean offset so DC bias is not hidden
            w_centered = w - w_raw_mean[None, :]
            g_centered = g_raw - g_mean[None, :]
            wrist_rmse_mm = float(np.sqrt(np.mean(np.sum((w_centered - g_centered) ** 2, axis=-1))) * 1000.0)

            # 2. Wrist acceleration error vs GT marker (m/s^2)
            w_vel = np.gradient(w, 1.0 / fps, axis=0)
            w_acc = np.gradient(w_vel, 1.0 / fps, axis=0)
            wrist_accel_err = float(np.mean(np.linalg.norm(w_acc[3:-3] - g_acc[3:-3], axis=-1)))

            # 3. True physical phase lag vs GT marker (ms) + pure added lag vs Raw (ms)
            tau_gt_ms = xcorr_velocity_lag_ms(w, g_clean, fps=fps)
            dtau_vs_raw_ms = tau_gt_ms - tau_gt_raw
            tau_vs_raw_ms = xcorr_velocity_lag_ms(w, w_raw, fps=fps)

            # 4. Unlabeled full-body smoothness & static-hold jitter
            # 3rd finite difference jerk (m/s^3) across all 24 joints
            jerk_24 = np.diff(j24, n=3, axis=0) * (fps ** 3)  # (N-3, 24, 3)
            jerk_mag_24 = np.linalg.norm(jerk_24, axis=-1)  # (N-3, 24)
            full_jitter = float(np.mean(jerk_mag_24))

            # Static-hold jitter (pure noise suppression on GT-verified stationary frames)
            sm_j = stat_mask[1:-2]
            if np.any(sm_j):
                static_full_jitter = float(np.mean(jerk_mag_24[sm_j]))
                static_wrist_jitter = float(np.mean(jerk_mag_24[sm_j, 21]))
                # High-pass position noise on static frames: frame-to-frame step std (mm)
                static_step = np.linalg.norm(np.diff(j24, axis=0), axis=-1)
                static_pos_noise_mm = float(np.mean(static_step[stat_mask[:-1]]) * 1000.0)
            else:
                static_full_jitter = float('nan')
                static_wrist_jitter = float('nan')
                static_pos_noise_mm = float('nan')

            # Root (pelvis, joint 0) acceleration (m/s^2)
            root_acc_vec = np.diff(j24[:, 0, :], n=2, axis=0) * (fps ** 2)
            root_accel = float(np.mean(np.linalg.norm(root_acc_vec, axis=-1)))

            # 2D reprojection drift vs Raw (px) using calibrated K_A
            p2d = project_2d(j24, K_A.astype(np.float64))
            reproj_drift_px = float(np.mean(np.linalg.norm(p2d - p2d_raw, axis=-1)))

            rec = {
                'wrist_rmse_mm': wrist_rmse_mm,
                'wrist_accel_err': wrist_accel_err,
                'tau_gt_ms': tau_gt_ms,
                'dtau_vs_raw_ms': dtau_vs_raw_ms,
                'tau_vs_raw_ms': tau_vs_raw_ms,
                'full_jitter': full_jitter,
                'static_full_jitter': static_full_jitter,
                'static_wrist_jitter': static_wrist_jitter,
                'static_pos_noise_mm': static_pos_noise_mm,
                'root_accel': root_accel,
                'reproj_drift_px': reproj_drift_px,
            }

            # Action-specific dynamic distortion metrics
            if action_type == 'abrupt_stop':
                st = analyze_abrupt_stop(w, g_clean, fps=fps)
                rec['dso_mm'] = st['dso_mm']
                rec['t_stop'] = st['t_stop']
            else:
                rt = analyze_abrupt_return(w, w_raw, g_clean, fps=fps)
                rec['pea_vs_raw_pct'] = rt['pea_vs_raw_pct']
                rec['pea_vs_gt_pct'] = rt['pea_vs_gt_pct']
                rec['tau_peak_gt_ms'] = rt['tau_peak_gt_ms']
                rec['t_peak_gt_i'] = rt['t_peak_gt_i']

            seq_rec['methods'][m] = rec
            agg[m].append(rec)

        per_seq_results.append(seq_rec)

    # Aggregate summary
    summary = {}
    for m in METHODS:
        recs = agg[m]
        stops = [r for r in recs if 'dso_mm' in r]
        rets = [r for r in recs if 'pea_vs_raw_pct' in r]
        summary[m] = {
            'wrist_rmse_mm': float(np.mean([r['wrist_rmse_mm'] for r in recs])),
            'wrist_accel_err': float(np.mean([r['wrist_accel_err'] for r in recs])),
            'tau_gt_ms': float(np.mean([r['tau_gt_ms'] for r in recs])),
            'dtau_vs_raw_ms': float(np.mean([r['dtau_vs_raw_ms'] for r in recs])),
            'tau_vs_raw_ms': float(np.mean([r['tau_vs_raw_ms'] for r in recs])),
            'dso_stop_mm': float(np.mean([r['dso_mm'] for r in stops])),
            'dso_stop_max_mm': float(np.max([r['dso_mm'] for r in stops])),
            'pea_return_vs_raw_pct': float(np.mean([r['pea_vs_raw_pct'] for r in rets])),
            'tau_peak_return_ms': float(np.mean([r['tau_peak_gt_ms'] for r in rets])),
            'full_jitter': float(np.mean([r['full_jitter'] for r in recs])),
            'static_full_jitter': float(np.mean([r['static_full_jitter'] for r in recs])),
            'static_pos_noise_mm': float(np.mean([r['static_pos_noise_mm'] for r in recs])),
            'root_accel': float(np.mean([r['root_accel'] for r in recs])),
            'reproj_drift_px': float(np.mean([r['reproj_drift_px'] for r in recs])),
        }

    # Print formatted table
    print('\n' + '=' * 138)
    print(f"{'Method':<22} | {'W-RMSE':>6} | {'W-AccE':>6} | {'τ_GT':>6} | {'Δτ_fl':>6} | {'DSO(停)':>7} | {'PEA(回)':>7} | {'τ_pk(回)':>8} | {'StatJit':>7} | {'FullJit':>7} | {'RootAcc':>7} | {'2DDrft':>6}")
    print(f"{'':<22} | {'(mm)':>6} | {'(m/s²)':>6} | {'(ms)':>6} | {'(ms)':>6} | {'(mm)':>7} | {'(%)':>7} | {'(ms)':>8} | {'(m/s³)':>7} | {'(m/s³)':>7} | {'(m/s²)':>7} | {'(px)':>6}")
    print('-' * 138)
    for m in METHODS:
        s = summary[m]
        print(
            f"{m:<22} | {s['wrist_rmse_mm']:6.2f} | {s['wrist_accel_err']:6.2f} | {s['tau_gt_ms']:+6.1f} | "
            f"{s['dtau_vs_raw_ms']:+6.1f} | {s['dso_stop_mm']:7.2f} | {s['pea_return_vs_raw_pct']:+6.2f}% | "
            f"{s['tau_peak_return_ms']:+8.1f} | {s['static_full_jitter']:7.2f} | {s['full_jitter']:7.2f} | "
            f"{s['root_accel']:7.2f} | {s['reproj_drift_px']:6.2f}"
        )
    print('=' * 138)

    out_json = OUT_DIR / 'real_eval_results.json'
    out_json.write_text(json.dumps({'methods': METHODS, 'summary': summary, 'per_seq': per_seq_results}, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Step 2/3] Saved metrics -> {out_json} ({time.time()-t0:.1f}s)', flush=True)

    # Generate diagnostic trajectory & summary plots
    plot_diagnostics(npz_files, METHODS, summary)


def plot_diagnostics(npz_files: list[Path], METHODS: list[str], summary: dict):
    # Pick 1 representative abrupt_stop (seq 0) and 1 representative abrupt_return (seq 5)
    stop_p = npz_files[0]
    ret_p = npz_files[5]

    colors = {
        'GT Marker (3D Optical)': '#111111',
        'Raw (FAB-H)': '#9ca3af',
        'One-Euro (2.0, 5.0)': '#f59e0b',
        'MiniLag-v3-SO3': '#10b981',
        'Butterworth 5Hz': '#3b82f6',
        'SmoothNet W=32': '#ef4444',
    }
    plot_methods = ['Raw (FAB-H)', 'One-Euro (2.0, 5.0)', 'MiniLag-v3-SO3', 'Butterworth 5Hz', 'SmoothNet W=32']

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=150)
    for row, (npz_p, title_prefix) in enumerate([(stop_p, 'Abrupt Stop (#1)'), (ret_p, 'Abrupt Return (#1)')]):
        seq_name = npz_p.stem
        fc = np.load(FILTER_CACHE / f'{seq_name}.npz')
        time_s = fc['time_s']
        ball_xyz = fc['ball_xyz']
        ball_valid = fc['ball_valid']
        N = int(np.where(ball_valid)[0][-1]) + 1
        t = time_s[:N]
        g = ball_xyz[:N]
        # Vertical axis (-y in OpenCV camera frame = UP in world!)
        g_up = -(g[:, 1] - np.median(g[:12, 1])) * 1000.0  # mm upward

        ax_full = axes[row, 0]
        ax_zoom = axes[row, 1]
        ax_full.plot(t, g_up, color=colors['GT Marker (3D Optical)'], lw=2.4, ls='--', label='GT Optical Marker (3D)', zorder=10)
        ax_zoom.plot(t, g_up, color=colors['GT Marker (3D Optical)'], lw=2.4, ls='--', label='GT Optical Marker (3D)', zorder=10)

        for m in plot_methods:
            idx_m = METHODS.index(m)
            w = fc[f'j24_{idx_m}'][:N, 21, :]
            w_up = -(w[:, 1] - np.median(w[:12, 1])) * 1000.0
            lw = 2.4 if m == 'MiniLag-v3-SO3' else (1.3 if m == 'Raw (FAB-H)' else 1.8)
            alpha = 0.65 if m == 'Raw (FAB-H)' else 0.92
            z = 8 if m == 'MiniLag-v3-SO3' else 5
            ax_full.plot(t, w_up, color=colors[m], lw=lw, alpha=alpha, label=m, zorder=z)
            ax_zoom.plot(t, w_up, color=colors[m], lw=lw, alpha=alpha, label=m, zorder=z)

        # Find peak/stop time for zoom window
        pk_i = int(np.argmax(g_up))
        t_center = t[pk_i]
        ax_full.set_title(f'{title_prefix} — Full Trajectory (Vertical Lift, mm)', fontsize=11, fontweight='bold')
        ax_full.set_xlabel('Time (s)')
        ax_full.set_ylabel('Right Wrist Vertical Displacement (mm)')
        ax_full.grid(True, alpha=0.25)
        if row == 0:
            ax_full.legend(loc='lower right', fontsize=8.5, framealpha=0.92)

        ax_zoom.set_xlim(max(t[0], t_center - 0.65), min(t[-1], t_center + 0.85))
        ax_zoom.set_ylim(max(g_up) - 220, max(g_up) + 80)
        ax_zoom.set_title(f'{title_prefix} — Zoom on Stop / Turnaround', fontsize=11, fontweight='bold')
        ax_zoom.set_xlabel('Time (s)')
        ax_zoom.set_ylabel('Vertical Displacement (mm)')
        ax_zoom.grid(True, alpha=0.25)

    plt.tight_layout()
    p1 = OUT_DIR / 'real_wrist_trajectories.png'
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    print(f'[Plot] Saved {p1}', flush=True)

    # Bar chart summary across all 10 sequences
    fig2, axs = plt.subplots(1, 4, figsize=(16, 4.2), dpi=150)
    short_names = ['Raw', 'One-Euro\n(2.0,5.0)', 'MiniLag\nv3-SO3', 'Butter\n5Hz (NC)', 'SmoothNet\nW32 (NC)']
    bar_colors = [colors[m] for m in plot_methods]
    specs = [
        ('static_full_jitter', 'Static-Hold Jitter ↓\n(m/s³, Anti-Jitter)', False),
        ('dtau_vs_raw_ms', 'Added Phase Lag Δτ ↓\n(ms vs GT Marker)', False),
        ('dso_stop_mm', 'Abrupt-Stop Overshoot ↓\n(DSO mm, 5x Stop)', False),
        ('pea_return_vs_raw_pct', 'Peak Clipping PEA ↓\n(% vs Raw, 5x Return)', False),
    ]
    for ax, (key, title, _) in zip(axs, specs):
        vals = [summary[m][key] for m in plot_methods]
        bars = ax.bar(short_names, vals, color=bar_colors, edgecolor='#1f2937', linewidth=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(abs(max(vals)), 1.0) * 0.03,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
        ax.set_title(title, fontsize=10.5, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.25)
        ax.tick_params(axis='x', labelsize=8.5)
    plt.tight_layout()
    p2 = OUT_DIR / 'real_metrics_summary.png'
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)
    print(f'[Plot] Saved {p2}', flush=True)


if __name__ == '__main__':
    main()
