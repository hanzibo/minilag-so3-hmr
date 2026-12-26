#!/usr/bin/env python3
"""Full AIST++ pose_test (137 sequences, 42,090 frames) benchmark & Pareto sweep:
  - Raw (FAB-L frontend)
  - One-Euro sweep (9 configs, causal)
  - MiniLag Original (tuned, causal)
  - MiniLag-v3-SO3 sweep (12 configs, causal)
  - Butterworth (order=2, fc=5Hz & 7Hz, non-causal)
  - SmoothNet (W=32 official checkpoint, non-causal)

Saves:
  - assets/results_aistpp_test.json
  - assets/pareto_aistpp_test.png
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_ROOT = Path('/home/hzb/Work/sam3d-body-deploy')
SMOOTHNET_ROOT = Path('/run/media/hzb/Data/research/vision_imu_hmr/baselines/SmoothNet')
for p in (str(REPO_ROOT), str(STUDIO_ROOT), str(STUDIO_ROOT / 'scripts/hmr_tsb'), str(STUDIO_ROOT / 'third_party/FAB'), str(SMOOTHNET_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import studio_paths  # noqa: E402
if 'FAB_HOME' not in os.environ:
    os.environ.update(studio_paths.environment('fab'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
import torch  # noqa: E402

from bench.body_models import SMPL  # noqa: E402
from hmr_tsb_protocol import C, J14_NAMES  # noqa: E402
from minilag_v2_common import MAIN_CONFIGS as ML_ORIG_CONFIGS, filter_compressed_valid as ml_orig_filter  # noqa: E402
from temporal_v2_common import rot6d_to_rotmat_torch, rotmat_to_6d_np  # noqa: E402

from minilag_so3 import (  # noqa: E402
    CritDampedVecFilter,
    MiniLagV3SO3,
    OneEuroFilter,
    compute_classic_metrics,
    compute_dynamic_distortion_metrics,
    detect_abrupt_stop_events,
    detect_prominent_excursion_peaks,
)

CACHE_ROOT = Path('/home/hzb/experiments/aistpp_pose_test_cache')
FRONTEND = 'fab_l'
FPS = 30000.0 / 1001.0
ASSETS_DIR = REPO_ROOT / 'assets'
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _r6_to_R(p6: np.ndarray) -> np.ndarray:
    return rot6d_to_rotmat_torch(torch.from_numpy(p6.astype(np.float32))).numpy().astype(np.float32)


def _bw(x: np.ndarray, order: int = 2, fc: float = 5.0) -> np.ndarray:
    b, a = butter(order, fc / (0.5 * FPS), btype='low')
    return filtfilt(b, a, np.asarray(x, dtype=np.float64), axis=0).astype(np.float32)


def load_smoothnet(window_size: int, device: torch.device):
    from lib.core.evaluate_config import get_cfg_defaults
    from lib.models.smoothnet import SmoothNet

    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(SMOOTHNET_ROOT / 'configs/pw3d_spin_3D.yaml'))
    model = SmoothNet(
        window_size=window_size, output_size=window_size,
        hidden_size=cfg.MODEL.HIDDEN_SIZE,
        res_hidden_size=cfg.MODEL.RES_HIDDEN_SIZE,
        num_blocks=cfg.MODEL.NUM_BLOCK,
        dropout=cfg.MODEL.DROPOUT,
    ).to(device).eval()
    ckpt_p = SMOOTHNET_ROOT / f'data/checkpoints/pw3d_spin_3D/checkpoint_{window_size}.pth.tar'
    ckpt = torch.load(str(ckpt_p), map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['state_dict'], strict=False)
    return model


@torch.inference_mode()
def run_smoothnet_p6(model, W: int, pose6d: np.ndarray, device: torch.device) -> np.ndarray:
    T, Cdim = pose6d.shape
    if T < W:
        return pose6d.copy()
    x = torch.from_numpy(pose6d.astype(np.float32)).to(device)  # (T, C)
    # Sliding windows of length W -> (N, C, W)
    wins = x.unfold(0, W, 1)  # (T-W+1, C, W)
    N = wins.shape[0]
    acc = torch.zeros((T, Cdim), device=device, dtype=torch.float32)
    cnt = torch.zeros((T, 1), device=device, dtype=torch.float32)
    for s in range(0, N, 256):
        e = min(N, s + 256)
        out = model(wins[s:e])  # (B, C, W)
        out = out.transpose(1, 2)  # (B, W, C)
        for i in range(e - s):
            acc[s + i:s + i + W] += out[i]
            cnt[s + i:s + i + W] += 1.0
    return (acc / cnt.clamp_min(1.0)).cpu().numpy().astype(np.float32)


@torch.inference_mode()
def decode_smpl_batch(smpl_model, R_24: np.ndarray, betas_t: torch.Tensor, transl: np.ndarray, j14_reg_t: torch.Tensor, device: torch.device):
    T = len(R_24)
    aa = Rotation.from_matrix(R_24.reshape(-1, 3, 3)).as_rotvec().reshape(T, 24, 3).astype(np.float32)
    v_l = []
    for s in range(0, T, 256):
        e = min(T, s + 256)
        out = smpl_model(
            global_orient=torch.from_numpy(aa[s:e, 0]).to(device),
            body_pose=torch.from_numpy(aa[s:e, 1:].reshape(e - s, 69)).to(device),
            betas=betas_t[s:e],
            transl=torch.from_numpy(transl[s:e].astype(np.float32)).to(device),
        )
        v_l.append(out[0] if isinstance(out, (tuple, list)) else out.vertices)
    v = torch.cat(v_l, dim=0)
    j14 = torch.einsum('jv,bvc->bjc', j14_reg_t, v)
    hip = 0.5 * (j14[:, 2:3, :] + j14[:, 3:4, :])
    j14_c = (j14 - hip).cpu().numpy().astype(np.float32)
    v_hip = (v - hip).cpu().numpy().astype(np.float32)
    hip_cam = hip[:, 0, :].cpu().numpy().astype(np.float32)
    return j14_c, v_hip, hip_cam


def preload_all_137(smpl_model, j14_reg_np, j14_reg_t, device):
    idx = json.loads((CACHE_ROOT / 'gt/INDEX.json').read_text(encoding='utf-8'))
    seqs = idx['sequences']
    end_idx = [i for i, n in enumerate(J14_NAMES) if any(k in n.lower() for k in ('wrist', 'ankle'))]
    limb_idx = [i for i, n in enumerate(J14_NAMES) if any(k in n.lower() for k in ('wrist', 'ankle', 'elbow', 'knee'))]

    bundle = []
    t0 = time.perf_counter()
    for i, seq in enumerate(seqs):
        p = np.load(CACHE_ROOT / f'preds/{FRONTEND}/{seq}.npz')
        go = np.asarray(p['pred_smpl_global_orient_cam'], dtype=np.float32)
        bp = np.asarray(p['pred_smpl_body_pose_cam'], dtype=np.float32)
        bt = np.asarray(p['pred_smpl_betas_cam'], dtype=np.float32)
        tr = np.asarray(p['pred_smpl_transl_cam_m'], dtype=np.float32)
        valid = np.asarray(p['valid_mask'], dtype=bool)
        T = len(go)
        aa = np.concatenate([go[:, None, :], bp.reshape(T, 23, 3)], axis=1)
        R_raw = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(T, 24, 3, 3).astype(np.float32)
        p6_raw = rotmat_to_6d_np(R_raw)

        g = np.load(CACHE_ROOT / f'gt/sequences/{seq}.npz')
        gt_j14_c = np.asarray(g['gt_j14_cam_hip_aligned_m'], dtype=np.float32)
        gt_hip_cam = np.asarray(g['gt_root_cam_m'], dtype=np.float32)
        gt_go_w = np.asarray(g['gt_smpl_global_orient_world'], dtype=np.float32)
        gt_bp_w = np.asarray(g['gt_smpl_body_pose_world'], dtype=np.float32)
        gt_bt = np.broadcast_to(np.asarray(g['gt_smpl_betas'], dtype=np.float32)[None, :], (T, 10)).copy()
        gt_tr_w = np.asarray(g['gt_smpl_transl_world_m'], dtype=np.float32)
        cam_w2c = np.asarray(g['cam_poses_w2c'], dtype=np.float32)
        g.close()

        # Reconstruct hip-centered GT camera vertices
        with torch.inference_mode():
            vw_l = []
            for s in range(0, T, 256):
                e = min(T, s + 256)
                out = smpl_model(
                    global_orient=torch.from_numpy(gt_go_w[s:e]).to(device),
                    body_pose=torch.from_numpy(gt_bp_w[s:e]).to(device),
                    betas=torch.from_numpy(gt_bt[s:e]).to(device),
                    transl=torch.from_numpy(gt_tr_w[s:e]).to(device),
                )
                vw_l.append(out[0] if isinstance(out, (tuple, list)) else out.vertices)
            vw = torch.cat(vw_l, dim=0).cpu().numpy()
        vc = np.einsum('tij,tvj->tvi', cam_w2c[:, :3, :3], vw) + cam_w2c[:, None, :3, 3]
        jv = np.einsum('jv,tvc->tjc', j14_reg_np.astype(np.float32), vc)
        gt_v_hip = (vc - 0.5 * (jv[:, 2:3, :] + jv[:, 3:4, :])).astype(np.float32)

        bt_t = torch.from_numpy(bt).to(device)
        raw_j14_c, _, _ = decode_smpl_batch(smpl_model, R_raw, bt_t, tr, j14_reg_t, device)
        stops_raw = detect_abrupt_stop_events(raw_j14_c.astype(np.float64), fps=FPS)
        peaks_raw = detect_prominent_excursion_peaks(raw_j14_c.astype(np.float64), limb_idx)

        bundle.append({
            'seq': seq, 'T': T, 'vf': np.nonzero(valid)[0].astype(np.int64),
            'R_raw': R_raw, 'p6_raw': p6_raw, 'tr_raw': tr, 'bt_t': bt_t,
            'raw_j14_c': raw_j14_c.astype(np.float64),
            'gt_j14_c': gt_j14_c, 'gt_v_hip': gt_v_hip, 'gt_hip_cam': gt_hip_cam,
            'stops_raw': stops_raw, 'peaks_raw': peaks_raw,
            'end_idx': end_idx, 'limb_idx': limb_idx,
        })
        if (i + 1) % 35 == 0 or i == len(seqs) - 1:
            print(f'  [Preload] {i + 1}/{len(seqs)} sequences ({time.perf_counter() - t0:.1f}s)', flush=True)
    return bundle


def eval_method_full(bundle, smpl_model, j14_reg_t, device, fn_rot_tr) -> dict[str, float]:
    keys = ['mpjpe_mm', 'pa_mpjpe_mm', 'pve_mm', 'accel_err_ms2', 'jitter_100', 'root_accel_err_ms2',
            'tau_end_ms', 'dE_lag_mm', 'dso_mean_mm', 'dso_p95_mm', 'pea_compress_pct', 'pea_signed_pct']
    sums = {k: 0.0 for k in keys}
    w_tot = 0.0
    for b in bundle:
        R_f, tr_f = fn_rot_tr(b)
        j14_c, v_hip, hip_cam = decode_smpl_batch(smpl_model, R_f, b['bt_t'], tr_f, j14_reg_t, device)
        pve_pf = np.linalg.norm(v_hip - b['gt_v_hip'], axis=-1).mean(axis=-1) * 1000.0
        cm = compute_classic_metrics(j14_c, b['gt_j14_c'], pve_pf, hip_cam, b['gt_hip_cam'], fps=FPS)
        dm = compute_dynamic_distortion_metrics(
            j14_c, b['raw_j14_c'], b['end_idx'], b['limb_idx'], b['stops_raw'], b['peaks_raw'], fps=FPS
        )
        w = float(b['T'])
        w_tot += w
        for k in keys:
            val = cm[k] if k in cm else dm[k]
            sums[k] += w * float(val)
    return {k: round(sums[k] / w_tot, 3) for k in keys}


def plot_pareto(results: dict, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=150)
    fig.patch.set_facecolor('#0f172a')
    for ax in axes:
        ax.set_facecolor('#1e293b')
        ax.tick_params(colors='#e2e8f0', labelsize=9)
        for sp in ax.spines.values():
            sp.set_color('#475569')

    oe_pts = [r['metrics'] for r in results['oneeuro_sweep']]
    ml_pts = [r['metrics'] for r in results['minilag_v3_sweep']]
    oe_pts.sort(key=lambda m: m['tau_end_ms'])
    ml_pts.sort(key=lambda m: m['tau_end_ms'])

    bw5 = results['butterworth_5hz']
    bw7 = results['butterworth_7hz']
    sn = results['smoothnet_w32']
    ml_orig = results['minilag_orig']
    ml_best = results['minilag_v3_opt']['metrics']
    oe_rep = results['oneeuro_rep']['metrics']

    # Left: Lag (tau_end) vs Accel Error
    ax = axes[0]
    ax.plot([m['tau_end_ms'] for m in oe_pts], [m['accel_err_ms2'] for m in oe_pts], '-o', color='#34d399', alpha=0.8, lw=2, ms=6, label='One-Euro Sweep (Causal)')
    ax.plot([m['tau_end_ms'] for m in ml_pts], [m['accel_err_ms2'] for m in ml_pts], '-o', color='#38bdf8', alpha=0.9, lw=2.2, ms=6, label='MiniLag-v3-SO3 Sweep (Causal)')
    ax.scatter([ml_orig['tau_end_ms']], [ml_orig['accel_err_ms2']], c='#f97316', s=130, marker='^', edgecolor='white', zorder=6, label='MiniLag Orig (high DSO)')
    ax.scatter([ml_best['tau_end_ms']], [ml_best['accel_err_ms2']], c='#facc15', s=210, marker='*', edgecolor='white', zorder=8, label='MiniLag-v3-SO3 (Opt)')
    ax.scatter([bw5['tau_end_ms']], [bw5['accel_err_ms2']], c='#a78bfa', s=130, marker='D', edgecolor='white', zorder=7, label='Butterworth 5Hz (Non-Causal)')
    ax.scatter([sn['tau_end_ms']], [sn['accel_err_ms2']], c='#f43f5e', s=130, marker='P', edgecolor='white', zorder=7, label='SmoothNet W=32 (Non-Causal)')
    ax.set_xlabel('Fast End-Effector Lag tau_end (ms, vs Raw)  [Lower Better]', color='#cbd5e1')
    ax.set_ylabel('Accel Error (m/s², vs GT)  [Lower Better]', color='#cbd5e1')
    ax.set_title('Pareto Frontier: Lag vs Smoothness (AIST++ 137 Seqs)', color='#f8fafc', fontweight='bold')
    ax.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=8, loc='lower right')

    # Right: PA-MPJPE vs Jitter
    ax = axes[1]
    oe_s = sorted(oe_pts, key=lambda m: m['pa_mpjpe_mm'])
    ml_s = sorted(ml_pts, key=lambda m: m['pa_mpjpe_mm'])
    ax.plot([m['pa_mpjpe_mm'] for m in oe_s], [m['jitter_100'] for m in oe_s], '-o', color='#34d399', alpha=0.8, lw=2, ms=6, label='One-Euro Sweep (Causal)')
    ax.plot([m['pa_mpjpe_mm'] for m in ml_s], [m['jitter_100'] for m in ml_s], '-o', color='#38bdf8', alpha=0.9, lw=2.2, ms=6, label='MiniLag-v3-SO3 Sweep (Causal)')
    ax.scatter([ml_orig['pa_mpjpe_mm']], [ml_orig['jitter_100']], c='#f97316', s=130, marker='^', edgecolor='white', zorder=6, label='MiniLag Orig')
    ax.scatter([ml_best['pa_mpjpe_mm']], [ml_best['jitter_100']], c='#facc15', s=210, marker='*', edgecolor='white', zorder=8, label='MiniLag-v3-SO3 (Opt)')
    ax.scatter([bw5['pa_mpjpe_mm']], [bw5['jitter_100']], c='#a78bfa', s=130, marker='D', edgecolor='white', zorder=7, label='Butterworth 5Hz (Non-Causal)')
    ax.scatter([sn['pa_mpjpe_mm']], [sn['jitter_100']], c='#f43f5e', s=130, marker='P', edgecolor='white', zorder=7, label='SmoothNet W=32 (Non-Causal)')
    ax.set_xlabel('PA-MPJPE (mm, vs GT)  [Lower Better]', color='#cbd5e1')
    ax.set_ylabel('Jitter (100 m/s³)  [Lower Better]', color='#cbd5e1')
    ax.set_title('Pareto Frontier: Accuracy vs Jitter (AIST++ 137 Seqs)', color='#f8fafc', fontweight='bold')
    ax.legend(facecolor='#0f172a', edgecolor='#475569', labelcolor='#e2e8f0', fontsize=8, loc='upper right')

    fig.suptitle('Full AIST++ pose_test (137 Sequences, 42,090 Frames, FAB-L Frontend)', color='#f8fafc', fontsize=12.5, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    device = torch.device('cuda')
    smpl_neutral = SMPL(C.SMPL_DIR / 'SMPL_NEUTRAL.pkl').to(device).eval()
    j14_reg_np = np.load(C.SMPL_DIR / 'J_regressor_h36m.npy')[C.H36M_TO_J14].astype(np.float64)
    j14_reg_t = torch.from_numpy(j14_reg_np.astype(np.float32)).to(device)

    bundle = preload_all_137(smpl_neutral, j14_reg_np, j14_reg_t, device)
    total_frames = sum(b['T'] for b in bundle)
    print(f'[Eval] Loaded {len(bundle)} sequences ({total_frames} frames). Starting full evaluation...', flush=True)

    # 1. Raw
    res_raw = eval_method_full(bundle, smpl_neutral, j14_reg_t, device, lambda b: (b['R_raw'], b['tr_raw']))
    print('  [raw            ]', res_raw, flush=True)

    # 2. Original MiniLag (tuned)
    ml_orig_cfg = dict(ML_ORIG_CONFIGS['minilag_tuned']); ml_orig_cfg['fps'] = FPS
    res_ml_orig = eval_method_full(
        bundle, smpl_neutral, j14_reg_t, device,
        lambda b: (_r6_to_R(ml_orig_filter(b['p6_raw'], b['vf'], ml_orig_cfg)), ml_orig_filter(b['tr_raw'], b['vf'], ml_orig_cfg)),
    )
    print('  [minilag_orig   ]', res_ml_orig, flush=True)

    # 3. Butterworth (non-causal) 5Hz & 7Hz
    res_bw5 = eval_method_full(bundle, smpl_neutral, j14_reg_t, device, lambda b: (_r6_to_R(_bw(b['p6_raw'], 2, 5.0)), _bw(b['tr_raw'], 2, 5.0)))
    res_bw7 = eval_method_full(bundle, smpl_neutral, j14_reg_t, device, lambda b: (_r6_to_R(_bw(b['p6_raw'], 2, 7.0)), _bw(b['tr_raw'], 2, 7.0)))
    print('  [butterworth_5Hz]', res_bw5, flush=True)
    print('  [butterworth_7Hz]', res_bw7, flush=True)

    # 4. SmoothNet W=32 (official non-causal)
    sn_model = load_smoothnet(32, device)
    res_sn = eval_method_full(bundle, smpl_neutral, j14_reg_t, device, lambda b: (_r6_to_R(run_smoothnet_p6(sn_model, 32, b['p6_raw'], device)), b['tr_raw']))
    print('  [smoothnet_w32  ]', res_sn, flush=True)

    # 5. One-Euro sweep (9 configs)
    oe_sweep = []
    for mc in (0.5, 1.0, 2.0):
        for beta in (0.05, 1.0, 5.0):
            cfg = {'min_cutoff': mc, 'beta': beta, 'd_cutoff': 1.0}
            m = eval_method_full(
                bundle, smpl_neutral, j14_reg_t, device,
                lambda b, c=cfg: (_r6_to_R(OneEuroFilter(**c).filter_sequence(b['p6_raw'], FPS)), OneEuroFilter(**c).filter_sequence(b['tr_raw'], FPS)),
            )
            oe_sweep.append({'tag': f'oe_mc{mc}_b{beta}', 'cfg': cfg, 'metrics': m})
            print(f'  [oe_mc{mc}_b{beta:4g}] PA={m["pa_mpjpe_mm"]:5.2f} Acc={m["accel_err_ms2"]:5.2f} Jit={m["jitter_100"]:5.2f} tau={m["tau_end_ms"]:+5.2f}ms DSO={m["dso_mean_mm"]:4.2f} PEA={m["pea_compress_pct"]:4.2f}%', flush=True)

    # 6. MiniLag-v3-SO3 sweep (10 Pareto-spanning configs)
    ml_v3_configs = [
        ('v3_ultra_fast', dict(min_cutoff=1.5, beta_v=2.2, beta_a=0.18, pred_rho=0.65, adrc_boost=0.65)),
        ('v3_fast',       dict(min_cutoff=1.2, beta_v=1.8, beta_a=0.14, pred_rho=0.55, adrc_boost=0.55)),
        ('v3_opt_bal',    dict(min_cutoff=1.2, beta_v=1.2, beta_a=0.10, pred_rho=0.45, adrc_boost=0.40)),
        ('v3_bal_2',      dict(min_cutoff=1.0, beta_v=1.0, beta_a=0.08, pred_rho=0.45, adrc_boost=0.35)),
        ('v3_mid_smooth', dict(min_cutoff=0.9, beta_v=0.8, beta_a=0.06, pred_rho=0.40, adrc_boost=0.30)),
        ('v3_smooth_1',   dict(min_cutoff=0.7, beta_v=0.6, beta_a=0.05, pred_rho=0.35, adrc_boost=0.25)),
        ('v3_smooth_2',   dict(min_cutoff=0.6, beta_v=0.4, beta_a=0.04, pred_rho=0.30, adrc_boost=0.20)),
        ('v3_calm',       dict(min_cutoff=0.5, beta_v=0.25, beta_a=0.03, pred_rho=0.25, adrc_boost=0.15)),
    ]
    ml_v3_sweep = []
    for tag, cfg in ml_v3_configs:
        m = eval_method_full(
            bundle, smpl_neutral, j14_reg_t, device,
            lambda b, c=cfg: (MiniLagV3SO3(**c).filter_sequence(b['R_raw'], FPS), CritDampedVecFilter().filter_sequence(b['tr_raw'], FPS)),
        )
        ml_v3_sweep.append({'tag': tag, 'cfg': cfg, 'metrics': m})
        print(f'  [{tag:14s}] PA={m["pa_mpjpe_mm"]:5.2f} Acc={m["accel_err_ms2"]:5.2f} Jit={m["jitter_100"]:5.2f} tau={m["tau_end_ms"]:+5.2f}ms DSO={m["dso_mean_mm"]:4.2f} PEA={m["pea_compress_pct"]:4.2f}%', flush=True)

    oe_rep = [r for r in oe_sweep if r['tag'] == 'oe_mc1.0_b5.0'][0]
    ml_opt = [r for r in ml_v3_sweep if r['tag'] == 'v3_opt_bal'][0]

    out = {
        'dataset': 'AIST++ pose_test (full 137 sequences)',
        'total_frames': total_frames,
        'frontend': FRONTEND,
        'fps': round(FPS, 4),
        'raw': res_raw,
        'oneeuro_rep': oe_rep,
        'oneeuro_sweep': oe_sweep,
        'minilag_orig': res_ml_orig,
        'minilag_v3_opt': ml_opt,
        'minilag_v3_sweep': ml_v3_sweep,
        'butterworth_5hz': res_bw5,
        'butterworth_7hz': res_bw7,
        'smoothnet_w32': res_sn,
    }
    out_json = ASSETS_DIR / 'results_aistpp_test.json'
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    plot_pareto(out, ASSETS_DIR / 'pareto_aistpp_test.png')
    print(f'\n[Eval] ALL DONE in {time.perf_counter() - t0:.1f}s -> {out_json} & pareto_aistpp_test.png', flush=True)


if __name__ == '__main__':
    main()
