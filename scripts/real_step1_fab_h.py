#!/usr/bin/env python3
"""Step 1: Run FAB-H with calibrated Camera-A intrinsics on all 10 Gemini 336L sequences
(5x right-arm abrupt stop + 5x right-arm abrupt return) and cache raw SMPL predictions
alongside the trusted 3D optical marker trajectory (ball_trajectory_3d.csv).
"""
from __future__ import annotations

import csv
import gc
import json
import os
from pathlib import Path
import sys
import time

STUDIO_ROOT = Path('/home/hzb/Work/sam3d-body-deploy')
for p in (str(STUDIO_ROOT), str(STUDIO_ROOT / 'scripts/hmr_tsb'), str(STUDIO_ROOT / 'third_party/FAB')):
    if p not in sys.path:
        sys.path.insert(0, p)

import studio_paths  # noqa: E402
if 'FAB_HOME' not in os.environ:
    os.environ.update(studio_paths.environment('fab'))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from bench.body_models import SMPL  # noqa: E402
from fab import paths as fab_paths  # noqa: E402
from fab.predictor import FABPredictor, SIMPLE_PROFILE  # noqa: E402
from hmr_tsb_protocol import C  # noqa: E402

DATA_ROOT = Path('/home/hzb/Gemini双机录制数据/机位1')
OUT_DIR = Path('/tmp/gemini_real_eval/fab_cache')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_mjpeg_frames(cam_dir: Path) -> list[np.ndarray]:
    rows = list(csv.DictReader(open(cam_dir / 'frames.csv', encoding='utf-8')))
    frames = []
    with open(cam_dir / 'color.mjpeg', 'rb') as f:
        for r in rows:
            f.seek(int(r['byte_offset']))
            buf = np.frombuffer(f.read(int(r['byte_length'])), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f'Failed to decode frame {r["saved_index"]} in {cam_dir}')
            frames.append(img)
    return frames


def load_ball_csv(csv_path: Path, T: int):
    rows = list(csv.DictReader(open(csv_path, encoding='utf-8')))
    ball_xyz = np.full((T, 3), np.nan, dtype=np.float32)
    ball_valid = np.zeros(T, dtype=bool)
    time_s = np.zeros(T, dtype=np.float64)
    reproj_err = np.full(T, np.nan, dtype=np.float32)
    for r in rows:
        idx = int(r['color_frame_index_a']) if r['color_frame_index_a'] != '' else int(r['ir_frame_index'])
        if 0 <= idx < T:
            time_s[idx] = float(r['time_s'])
            v = int(r['valid']) == 1
            ball_valid[idx] = v
            if v:
                ball_xyz[idx] = [float(r['x_m']), float(r['y_m']), float(r['z_m'])]
                reproj_err[idx] = float(r['reproj_err_px'])
    # Fill any missing timestamp linearly
    if T > 1 and time_s[-1] == 0.0:
        dt = np.median(np.diff(time_s[:-1]))
        time_s[-1] = time_s[-2] + dt
    return ball_xyz, ball_valid, time_s, reproj_err


def pick_primary_person(preds: list[dict], prev_center: np.ndarray | None):
    if not preds:
        return None
    if len(preds) == 1:
        return preds[0]
    best, best_score = None, -1e9
    for p in preds:
        box = np.asarray(p.get('bbox', p.get('box', [0, 0, 1, 1])), dtype=np.float64).reshape(-1)
        if len(box) >= 4:
            area = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            score = area
            if prev_center is not None:
                dist = np.hypot(cx - prev_center[0], cy - prev_center[1])
                score = area - 500.0 * dist
        else:
            score = 0.0
        if score > best_score:
            best_score = score
            best = p
    return best


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seq_dirs = sorted(DATA_ROOT.glob('20261227_*'))
    print(f'[Step 1] Found {len(seq_dirs)} sequences on {device}', flush=True)

    # Load FAB-H once with built-in detector
    orig_load = torch.load
    def load_mmap(f, *a, **kw):
        if 'mmap' not in kw and str(f).endswith('weights/fab-h/model.pt'):
            kw['mmap'] = True
        return orig_load(f, *a, **kw)
    torch.load = load_mmap
    try:
        kw = dict(
            smpl_fitter='deployed',
            bm_dir=str(C.SMPL_DIR.parent),
            teacher_dir=os.environ.get('FAB_SAM3D', str(fab_paths.sam3d_dir())),
            parts=False,
            mask=False,
            profile='points',
            dense_outputs=False,
            body_engine='auto',
            fast=True,
        )
        kw.update(SIMPLE_PROFILE)
        kw['profile'] = 'points'
        kw['dense_outputs'] = False
        kw['body_engine'] = 'auto'
        kw['fast'] = True
        fab = FABPredictor('fab-h', **kw)
    finally:
        torch.load = orig_load

    smpl_neutral = SMPL(C.SMPL_DIR / 'SMPL_NEUTRAL.pkl').to(device).eval()
    j14_reg_np = np.load(C.SMPL_DIR / 'J_regressor_h36m.npy')[C.H36M_TO_J14].astype(np.float64)
    j14_reg_t = torch.from_numpy(j14_reg_np.astype(np.float32)).to(device)
    j24_reg_t = smpl_neutral.J_regressor.to(device).float()  # (24, 6890)

    for si, seq_dir in enumerate(seq_dirs):
        seq_name = seq_dir.name
        out_path = OUT_DIR / f'{seq_name}.npz'
        if out_path.is_file():
            print(f'[{si+1}/{len(seq_dirs)}] Skip cached {seq_name}', flush=True)
            continue

        ts_seq = time.time()
        cal = json.loads((seq_dir / 'calibration.json').read_text(encoding='utf-8'))
        camA = cal['cameras']['A']
        K_A = np.asarray(camA['color_K'], dtype=np.float32)
        dA = camA['color_distortion']
        dist_A = np.array([dA['k1'], dA['k2'], dA['p1'], dA['p2'], dA['k3'], dA['k4'], dA['k5'], dA['k6']], dtype=np.float64)

        frames_bgr = load_mjpeg_frames(seq_dir / camA['serial'])
        T = len(frames_bgr)
        ball_xyz, ball_valid, time_s, reproj_err = load_ball_csv(seq_dir / 'ball_trajectory_3d.csv', T)

        # Precompute undistort maps for speed
        H, W = frames_bgr[0].shape[:2]
        map1, map2 = cv2.initUndistortRectifyMap(K_A.astype(np.float64), dist_A, None, K_A.astype(np.float64), (W, H), cv2.CV_16SC2)

        go = np.empty((T, 3), np.float32)
        bp = np.empty((T, 69), np.float32)
        bt = np.empty((T, 10), np.float32)
        pred_root = np.empty((T, 3), np.float32)
        bboxes = np.zeros((T, 4), np.float32)
        detected = np.ones(T, dtype=bool)
        prev_center = None
        last_valid_t = -1

        for t in range(T):
            undist_bgr = cv2.remap(frames_bgr[t], map1, map2, cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(undist_bgr, cv2.COLOR_BGR2RGB)
            preds = fab.predict(rgb, K=K_A)
            pp = pick_primary_person(preds, prev_center)
            if pp is None:
                detected[t] = False
                if last_valid_t >= 0:
                    go[t], bp[t], bt[t], pred_root[t], bboxes[t] = go[last_valid_t], bp[last_valid_t], bt[last_valid_t], pred_root[last_valid_t], bboxes[last_valid_t]
                else:
                    go[t], bp[t], bt[t], pred_root[t] = 0.0, 0.0, 0.0, np.array([0, 0, 2.0], np.float32)
                continue

            j14 = j14_reg_np @ np.asarray(pp['mesh_smpl_fit'], dtype=np.float64)
            pred_root[t] = (0.5 * (j14[2] + j14[3])).astype(np.float32)
            pose72 = np.asarray(pp['smpl_pose'], dtype=np.float32).reshape(72)
            go[t], bp[t], bt[t] = pose72[:3], pose72[3:72], np.asarray(pp['smpl_betas'], dtype=np.float32).reshape(10)
            box = np.asarray(pp.get('bbox', pp.get('box', [0, 0, W, H])), dtype=np.float32).reshape(-1)[:4]
            bboxes[t] = box
            prev_center = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])], dtype=np.float64)
            last_valid_t = t

        # Recover SMPL transl in Camera-A coordinate frame so SMPL hip == pred_root
        transl = np.empty((T, 3), np.float32)
        joints24_raw = np.empty((T, 24, 3), np.float32)
        with torch.inference_mode():
            for s in range(0, T, 128):
                e = min(T, s + 128)
                out0 = smpl_neutral(
                    global_orient=torch.from_numpy(go[s:e]).to(device),
                    body_pose=torch.from_numpy(bp[s:e]).to(device),
                    betas=torch.from_numpy(bt[s:e]).to(device),
                    transl=torch.zeros((e - s, 3), device=device),
                )
                v0 = out0[0] if isinstance(out0, (tuple, list)) else out0.vertices
                j0 = torch.einsum('jv,bvc->bjc', j14_reg_t, v0)
                tr = pred_root[s:e] - (0.5 * (j0[:, 2, :] + j0[:, 3, :])).cpu().numpy().astype(np.float32)
                transl[s:e] = tr
                j24 = torch.einsum('jv,bvc->bjc', j24_reg_t, v0).cpu().numpy().astype(np.float32) + tr[:, None, :]
                joints24_raw[s:e] = j24

        # Quick alignment sanity check: right wrist (joint 21) vs ball_xyz
        valid_both = ball_valid & detected
        rw = joints24_raw[valid_both, 21, :]
        bg = ball_xyz[valid_both]
        offset = np.mean(bg - rw, axis=0) * 1000.0
        dyn_rmse = float(np.sqrt(np.mean(np.sum(((rw - rw.mean(0)) - (bg - bg.mean(0))) ** 2, axis=-1))) * 1000.0)
        corr_y = float(np.corrcoef(rw[:, 1], bg[:, 1])[0, 1])

        np.savez_compressed(
            out_path,
            seq_name=np.array(seq_name),
            seq_dir=np.array(str(seq_dir)),
            action_type=np.array('abrupt_stop' if '急停' in seq_name else 'abrupt_return'),
            K_A=K_A,
            dist_A=dist_A,
            time_s=time_s,
            ball_xyz=ball_xyz,
            ball_valid=ball_valid,
            ball_reproj_err=reproj_err,
            detected=detected,
            bboxes=bboxes,
            pred_smpl_global_orient_cam=go,
            pred_smpl_body_pose_cam=bp,
            pred_smpl_betas_cam=bt,
            pred_smpl_transl_cam_m=transl,
            raw_joints24_cam=joints24_raw,
        )
        print(
            f'[{si+1}/{len(seq_dirs)}] {seq_name}: T={T}, det={detected.sum()}/{T}, '
            f'offset_mm=({offset[0]:+.0f},{offset[1]:+.0f},{offset[2]:+.0f}), '
            f'dyn_rmse={dyn_rmse:.1f}mm, corr_y={corr_y:.4f} ({time.time()-ts_seq:.1f}s)',
            flush=True,
        )

    del fab, smpl_neutral
    gc.collect()
    torch.cuda.empty_cache()
    print(f'[Step 1] Done in {time.time()-t0:.1f}s -> {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
