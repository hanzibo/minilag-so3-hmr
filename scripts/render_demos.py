#!/usr/bin/env python3
"""Render 5 high-dynamic AIST++ dance demo videos (2x3 comparison grid) using FAB-H:
  Row 1: Original Video          | FAB-H Raw                  | One-Euro (Causal)
  Row 2: MiniLag-v3-SO3 (Causal) | Butterworth 5Hz (Non-Causal)| SmoothNet W=32 (Non-Causal)

Outputs compact H.264 MP4s to assets/videos/ (GitHub-friendly size).
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_ROOT = Path('/home/hzb/Work/sam3d-body-deploy')
SMOOTHNET_ROOT = Path('/run/media/hzb/Data/research/vision_imu_hmr/baselines/SmoothNet')
for p in (str(REPO_ROOT), str(STUDIO_ROOT), str(STUDIO_ROOT / 'scripts/hmr_tsb'), str(STUDIO_ROOT / 'third_party/FAB'), str(SMOOTHNET_ROOT), '/tmp/fab_aist_filter_study'):
    if p not in sys.path:
        sys.path.insert(0, p)

import studio_paths  # noqa: E402
if 'FAB_HOME' not in os.environ:
    os.environ.update(studio_paths.environment('fab'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
import torch  # noqa: E402

from bench.body_models import SMPL  # noqa: E402
from fab import paths as fab_paths  # noqa: E402
from fab.predictor import FABPredictor, SIMPLE_PROFILE  # noqa: E402
from hmr_tsb_protocol import C  # noqa: E402
from temporal_v2_common import rot6d_to_rotmat_torch, rotmat_to_6d_np  # noqa: E402

from minilag_so3 import CritDampedVecFilter, MiniLagV3SO3, OneEuroFilter, compute_classic_metrics  # noqa: E402
from scripts.eval_aistpp_test import load_smoothnet, run_smoothnet_p6  # noqa: E402
from step2_filter_eval_render import OverlayRenderer, put_label  # noqa: E402

CACHE_ROOT = Path('/home/hzb/experiments/aistpp_pose_test_cache')
FAB_CACHE_DIR = Path('/tmp/fab_aist_filter_study')
VID_OUT = REPO_ROOT / 'assets/videos'
VID_OUT.mkdir(parents=True, exist_ok=True)
FPS = 30000.0 / 1001.0

DEMO_5 = [
    ('gJB_sBM_cAll_d09_mJB5_ch07', 'Jazz Ballet',    FAB_CACHE_DIR / 'fab_h_raw_smpl.npz'),
    ('gMH_sBM_cAll_d24_mMH5_ch01', 'Middle Hip-hop', FAB_CACHE_DIR / 'multi_seq/gMH_sBM_cAll_d24_mMH5_ch01/fab_h_raw_smpl.npz'),
    ('gBR_sBM_cAll_d06_mBR5_ch01', 'Breakdance',     FAB_CACHE_DIR / 'multi_seq/gBR_sBM_cAll_d06_mBR5_ch01/fab_h_raw_smpl.npz'),
    ('gHO_sBM_cAll_d21_mHO5_ch08', 'House',          FAB_CACHE_DIR / 'multi_seq/gHO_sBM_cAll_d21_mHO5_ch08/fab_h_raw_smpl.npz'),
    ('gKR_sBM_cAll_d30_mKR2_ch07', 'Krump',          FAB_CACHE_DIR / 'multi_seq/gKR_sBM_cAll_d30_mKR2_ch07/fab_h_raw_smpl.npz'),
]


def _r6_to_R(p6: np.ndarray) -> np.ndarray:
    return rot6d_to_rotmat_torch(torch.from_numpy(p6.astype(np.float32))).numpy().astype(np.float32)


def _bw5(x: np.ndarray) -> np.ndarray:
    b, a = butter(2, 5.0 / (0.5 * FPS), btype='low')
    return filtfilt(b, a, np.asarray(x, dtype=np.float64), axis=0).astype(np.float32)


def ensure_fab_h_cache(seq: str, cache_path: Path, device: torch.device):
    if cache_path.is_file():
        return
    print(f'[FAB-H] Running missing demo sequence {seq}...', flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    gt_idx = json.loads((CACHE_ROOT / 'gt/INDEX.json').read_text(encoding='utf-8'))
    rec = gt_idx['records'][seq]
    video_path = rec['video_path']
    T = int(rec['T'])
    gt = np.load(CACHE_ROOT / f'gt/sequences/{seq}.npz')
    K = np.asarray(gt['K'], dtype=np.float32)
    bboxes = np.asarray(gt['bboxes_xyxy'], dtype=np.float32)
    valid = np.asarray(gt['valid_mask'], dtype=bool)
    gt.close()

    orig_load = torch.load
    def load_mmap(f, *a, **kw):
        if 'mmap' not in kw and str(f).endswith('weights/fab-h/model.pt'):
            kw['mmap'] = True
        return orig_load(f, *a, **kw)
    torch.load = load_mmap
    try:
        kw = dict(smpl_fitter='deployed', detector='', bm_dir=str(C.SMPL_DIR.parent),
                  teacher_dir=os.environ.get('FAB_SAM3D', str(fab_paths.sam3d_dir())),
                  parts=False, mask=False, profile='points', dense_outputs=False, body_engine='auto', fast=True)
        kw.update(SIMPLE_PROFILE); kw['profile'] = 'points'; kw['dense_outputs'] = False; kw['body_engine'] = 'auto'; kw['fast'] = True
        fab = FABPredictor('fab-h', **kw)
    finally:
        torch.load = orig_load

    smpl_neutral = SMPL(C.SMPL_DIR / 'SMPL_NEUTRAL.pkl').to(device).eval()
    j14_reg_np = np.load(C.SMPL_DIR / 'J_regressor_h36m.npy')[C.H36M_TO_J14].astype(np.float64)
    j14_reg_t = torch.from_numpy(j14_reg_np.astype(np.float32)).to(device)

    cap = cv2.VideoCapture(video_path)
    go, bp, bt, pred_root = np.empty((T, 3), np.float32), np.empty((T, 69), np.float32), np.empty((T, 10), np.float32), np.empty((T, 3), np.float32)
    for t in range(T):
        ok, bgr = cap.read(); assert ok
        pp = fab.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K=K, boxes=bboxes[t][None])[0]
        j14 = j14_reg_np @ np.asarray(pp['mesh_smpl_fit'], dtype=np.float64)
        pred_root[t] = (0.5 * (j14[2] + j14[3])).astype(np.float32)
        pose72 = np.asarray(pp['smpl_pose'], dtype=np.float32).reshape(72)
        go[t], bp[t], bt[t] = pose72[:3], pose72[3:72], np.asarray(pp['smpl_betas'], dtype=np.float32).reshape(10)
        if t + 1 < T:
            cap.grab()
    cap.release()

    transl = np.empty((T, 3), np.float32)
    with torch.inference_mode():
        for s in range(0, T, 128):
            e = min(T, s + 128)
            out0 = smpl_neutral(global_orient=torch.from_numpy(go[s:e]).to(device), body_pose=torch.from_numpy(bp[s:e]).to(device),
                                betas=torch.from_numpy(bt[s:e]).to(device), transl=torch.zeros((e - s, 3), device=device))
            v0 = out0[0] if isinstance(out0, (tuple, list)) else out0.vertices
            j0 = torch.einsum('jv,bvc->bjc', j14_reg_t, v0)
            transl[s:e] = pred_root[s:e] - (0.5 * (j0[:, 2, :] + j0[:, 3, :])).cpu().numpy().astype(np.float32)

    np.savez_compressed(cache_path, seq_name=np.array(seq), video_path=np.array(video_path), K=K, valid_mask=valid,
                        pred_smpl_global_orient_cam=go, pred_smpl_body_pose_cam=bp, pred_smpl_betas_cam=bt, pred_smpl_transl_cam_m=transl)
    del fab, smpl_neutral
    gc.collect(); torch.cuda.empty_cache()


@torch.inference_mode()
def decode_verts_j14(smpl_model, R_24: np.ndarray, betas: np.ndarray, transl: np.ndarray, j14_reg_t: torch.Tensor, device: torch.device):
    T = len(R_24)
    aa = Rotation.from_matrix(R_24.reshape(-1, 3, 3)).as_rotvec().reshape(T, 24, 3).astype(np.float32)
    v_l = []
    for s in range(0, T, 128):
        e = min(T, s + 128)
        out = smpl_model(global_orient=torch.from_numpy(aa[s:e, 0]).to(device),
                         body_pose=torch.from_numpy(aa[s:e, 1:].reshape(e - s, 69)).to(device),
                         betas=torch.from_numpy(betas[s:e]).to(device),
                         transl=torch.from_numpy(transl[s:e].astype(np.float32)).to(device))
        v_l.append(out[0] if isinstance(out, (tuple, list)) else out.vertices)
    v = torch.cat(v_l, dim=0)
    j14 = torch.einsum('jv,bvc->bjc', j14_reg_t, v)
    hip = 0.5 * (j14[:, 2:3, :] + j14[:, 3:4, :])
    return v.cpu().numpy().astype(np.float32), (j14 - hip).cpu().numpy().astype(np.float32)


def transcode_h264(src: Path, dst: Path):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        src.replace(dst)
        return
    cmd = [ffmpeg, '-y', '-loglevel', 'error', '-i', str(src), '-c:v', 'libx264', '-crf', '26', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dst)]
    subprocess.run(cmd, check=True)
    src.unlink(missing_ok=True)


def main():
    device = torch.device('cuda')
    for seq, _, cp in DEMO_5:
        ensure_fab_h_cache(seq, cp, device)

    smpl_neutral = SMPL(C.SMPL_DIR / 'SMPL_NEUTRAL.pkl').to(device).eval()
    faces = smpl_neutral.faces.detach().cpu().numpy().astype(np.int32) if torch.is_tensor(smpl_neutral.faces) else np.asarray(smpl_neutral.faces, dtype=np.int32)
    j14_reg_np = np.load(C.SMPL_DIR / 'J_regressor_h36m.npy')[C.H36M_TO_J14].astype(np.float64)
    j14_reg_t = torch.from_numpy(j14_reg_np.astype(np.float32)).to(device)
    sn_model = load_smoothnet(32, device)

    for idx, (seq, genre, cp) in enumerate(DEMO_5, 1):
        t0 = time.perf_counter()
        raw = np.load(cp, allow_pickle=False)
        video_path = str(raw['video_path'])
        K_full = np.asarray(raw['K'], dtype=np.float32)
        go = np.asarray(raw['pred_smpl_global_orient_cam'], dtype=np.float32)
        bp = np.asarray(raw['pred_smpl_body_pose_cam'], dtype=np.float32)
        bt = np.asarray(raw['pred_smpl_betas_cam'], dtype=np.float32)
        tr = np.asarray(raw['pred_smpl_transl_cam_m'], dtype=np.float32)
        T = len(go)

        gt = np.load(CACHE_ROOT / f'gt/sequences/{seq}.npz')
        gt_j14_c = np.asarray(gt['gt_j14_cam_hip_aligned_m'], dtype=np.float32)
        gt.close()

        aa = np.concatenate([go[:, None, :], bp.reshape(T, 23, 3)], axis=1)
        R_raw = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(T, 24, 3, 3).astype(np.float32)
        p6_raw = rotmat_to_6d_np(R_raw)

        R_oe = _r6_to_R(OneEuroFilter(1.0, 5.0, 1.0).filter_sequence(p6_raw, FPS))
        tr_oe = OneEuroFilter(1.0, 5.0, 1.0).filter_sequence(tr, FPS)

        R_ml = MiniLagV3SO3().filter_sequence(R_raw, FPS)
        tr_ml = CritDampedVecFilter().filter_sequence(tr, FPS)

        R_bw = _r6_to_R(_bw5(p6_raw))
        tr_bw = _bw5(tr)

        R_sn = _r6_to_R(run_smoothnet_p6(sn_model, 32, p6_raw, device))
        tr_sn = tr

        specs = [
            ('raw',        'FAB-H Raw',                    R_raw, tr,    (0.45, 0.76, 0.98), (250, 194, 115)),
            ('oneeuro',    'One-Euro (Causal)',            R_oe,  tr_oe, (0.30, 0.85, 0.56), (143, 217, 76)),
            ('minilag_v3', 'MiniLag-v3-SO3 (Causal)',      R_ml,  tr_ml, (0.16, 0.86, 0.92), (235, 219, 41)),
            ('bw5',        'Butterworth 5Hz (Non-Causal)', R_bw,  tr_bw, (0.72, 0.52, 0.98), (250, 133, 184)),
            ('smoothnet',  'SmoothNet W=32 (Non-Causal)',  R_sn,  tr_sn, (0.98, 0.42, 0.48), (122, 107, 250)),
        ]

        verts_map, met_map = {}, {}
        for k, _, Rm, trm, _, _ in specs:
            vc, j14c = decode_verts_j14(smpl_neutral, Rm, bt, trm, j14_reg_t, device)
            verts_map[k] = vc
            met_map[k] = compute_classic_metrics(j14c, gt_j14_c, fps=FPS)

        cap = cv2.VideoCapture(video_path)
        frames_rgb = []
        for t in range(T):
            ok, bgr = cap.read(); assert ok
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if t + 1 < T:
                cap.grab()
        cap.release()

        H0, W0 = frames_rgb[0].shape[:2]
        W, H = int(W0 * 0.4), int(H0 * 0.4)
        K_s = K_full.copy(); K_s[0, :] *= 0.4; K_s[1, :] *= 0.4
        renderer = OverlayRenderer(W, H, faces)

        gw, gh = 480, 270
        tmp_mp4 = VID_OUT / f'demo{idx}_{seq}.tmp.mp4'
        out_mp4 = VID_OUT / f'demo{idx}_{seq}.mp4'
        writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (gw * 3, gh * 2))

        for t in range(T):
            rgb_s = cv2.resize(frames_rgb[t], (W, H), interpolation=cv2.INTER_AREA)
            orig_bgr = put_label(cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR), f'Original | {genre} f={t:03d}/{T}', seq, (148, 163, 184))
            tiles = [cv2.resize(orig_bgr, (gw, gh))]
            for k, title, _, _, col_rgb, acc_bgr in specs:
                ov_rgb = renderer.render_overlay(rgb_s, verts_map[k][t], K_s, col_rgb, alpha=0.74)
                ov_bgr = cv2.cvtColor(ov_rgb, cv2.COLOR_RGB2BGR)
                mm = met_map[k]
                sub = f'PA={mm["pa_mpjpe_mm"]:.1f} MP={mm["mpjpe_mm"]:.1f} Acc={mm["accel_err_ms2"]:.1f} Jit={mm["jitter_100"]:.2f}'
                tiles.append(cv2.resize(put_label(ov_bgr, title, sub, acc_bgr), (gw, gh)))
            grid = np.concatenate([np.concatenate(tiles[0:3], axis=1), np.concatenate(tiles[3:6], axis=1)], axis=0)
            writer.write(grid)

        writer.release()
        renderer.close()
        transcode_h264(tmp_mp4, out_mp4)
        sz_mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f'[{idx}/5] Rendered {out_mp4.name} ({sz_mb:.2f} MB) in {time.perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
