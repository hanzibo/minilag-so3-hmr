#!/usr/bin/env python3
"""Step 4: Render 2x3 comparison overlay videos for 1 abrupt-stop sequence and 1 abrupt-return sequence
on the real Gemini 336L recordings, overlaying:
  - Semi-transparent SMPL mesh (projected with calibrated K_A onto undistorted Camera-A video)
  - Green circle = 3D Optical Marker GT projected via K_A
  - Magenta dot  = Filtered SMPL Right Wrist projected via K_A
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

STUDIO_ROOT = Path('/home/hzb/Work/sam3d-body-deploy')
for p in (str(STUDIO_ROOT), str(STUDIO_ROOT / 'scripts/hmr_tsb'), str(STUDIO_ROOT / 'third_party/FAB')):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyrender  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402

from bench.body_models import SMPL  # noqa: E402
from hmr_tsb_protocol import C  # noqa: E402

OUT_DIR = Path('/tmp/gemini_real_eval')
FAB_CACHE = OUT_DIR / 'fab_cache'
FILTER_CACHE = OUT_DIR / 'filtered_cache'
VID_DIR = OUT_DIR / 'videos'
VID_DIR.mkdir(parents=True, exist_ok=True)


class OverlayRenderer:
    def __init__(self, faces: np.ndarray, width: int, height: int):
        self.faces = np.asarray(faces, dtype=np.int32)
        self.W = int(width)
        self.H = int(height)
        self.renderer = pyrender.OffscreenRenderer(self.W, self.H)
        self.mat = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.05,
            roughnessFactor=0.65,
            alphaMode='OPAQUE',
            baseColorFactor=(0.38, 0.72, 0.96, 1.0),
        )
        self.light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.8)
        self.rot_cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])

    def render_overlay(self, bgr: np.ndarray, verts: np.ndarray, K: np.ndarray, color_rgb=(0.38, 0.72, 0.96), alpha: float = 0.72) -> np.ndarray:
        scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=[0.35, 0.35, 0.35])
        mat = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.05, roughnessFactor=0.65, alphaMode='OPAQUE',
            baseColorFactor=(color_rgb[0], color_rgb[1], color_rgb[2], 1.0),
        )
        mesh = trimesh.Trimesh(vertices=verts.astype(np.float32), faces=self.faces, process=False)
        scene.add(pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=True))
        cam = pyrender.IntrinsicsCamera(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]), znear=0.05, zfar=50.0)
        scene.add(cam, pose=self.rot_cv_to_gl)
        scene.add(self.light, pose=self.rot_cv_to_gl)
        rgb_rend, depth = self.renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        mask = (depth > 0)[..., None].astype(np.float32) * alpha
        rend_bgr = cv2.cvtColor(rgb_rend[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
        out = bgr.astype(np.float32) * (1.0 - mask) + rend_bgr * mask
        return np.clip(out, 0, 255).astype(np.uint8)

    def close(self):
        self.renderer.delete()


def load_undistorted_frames(seq_dir: Path, cam_serial: str, K_A: np.ndarray, dist_A: np.ndarray) -> list[np.ndarray]:
    cam_dir = seq_dir / cam_serial
    rows = list(csv.DictReader(open(cam_dir / 'frames.csv', encoding='utf-8')))
    frames = []
    map1 = map2 = None
    with open(cam_dir / 'color.mjpeg', 'rb') as f:
        for r in rows:
            f.seek(int(r['byte_offset']))
            buf = np.frombuffer(f.read(int(r['byte_length'])), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if map1 is None:
                H, W = img.shape[:2]
                map1, map2 = cv2.initUndistortRectifyMap(K_A.astype(np.float64), dist_A.astype(np.float64), None, K_A.astype(np.float64), (W, H), cv2.CV_16SC2)
            frames.append(cv2.remap(img, map1, map2, cv2.INTER_LINEAR))
    return frames


def proj_pt(pt3d: np.ndarray, K: np.ndarray) -> tuple[int, int] | None:
    if not np.all(np.isfinite(pt3d)) or pt3d[2] <= 0.1:
        return None
    u = int(round(K[0, 0] * pt3d[0] / pt3d[2] + K[0, 2]))
    v = int(round(K[1, 1] * pt3d[1] / pt3d[2] + K[1, 2]))
    return (u, v)


def put_banner(img: np.ndarray, text: str, bg_bgr=(25, 25, 25)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), bg_bgr, -1)
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return out


@torch.inference_mode()
def decode_verts(smpl_model, R_24: np.ndarray, betas: np.ndarray, transl: np.ndarray, device: torch.device) -> np.ndarray:
    T = len(R_24)
    aa = Rotation.from_matrix(R_24.reshape(-1, 3, 3)).as_rotvec().reshape(T, 24, 3).astype(np.float32)
    vs = []
    for s in range(0, T, 128):
        e = min(T, s + 128)
        out = smpl_model(
            global_orient=torch.from_numpy(aa[s:e, 0]).to(device),
            body_pose=torch.from_numpy(aa[s:e, 1:].reshape(e - s, 69)).to(device),
            betas=torch.from_numpy(betas[s:e]).to(device),
            transl=torch.from_numpy(transl[s:e].astype(np.float32)).to(device),
        )
        vs.append((out[0] if isinstance(out, (tuple, list)) else out.vertices).cpu().numpy().astype(np.float32))
    return np.concatenate(vs, axis=0)


def transcode_h264(src: Path, dst: Path):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        src.replace(dst)
        return
    subprocess.run([
        ffmpeg, '-y', '-loglevel', 'error', '-i', str(src),
        '-c:v', 'libx264', '-crf', '24', '-preset', 'medium',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(dst),
    ], check=True)
    src.unlink(missing_ok=True)


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    smpl_neutral = SMPL(C.SMPL_DIR / 'SMPL_NEUTRAL.pkl').to(device).eval()
    faces = smpl_neutral.faces.cpu().numpy() if torch.is_tensor(smpl_neutral.faces) else np.asarray(smpl_neutral.faces)

    # Indices in step2 METHODS:
    # 0: Raw (FAB-H), 1: One-Euro (2.0, 5.0), 3: MiniLag-v3-SO3, 4: Butterworth 5Hz, 5: SmoothNet W=32
    panels = [
        (None, 'Original + GT Optical Marker (Green)', None, (40, 40, 40)),
        (0, 'FAB-H Raw (Unfiltered)', (0.68, 0.72, 0.78), (60, 60, 60)),
        (1, 'One-Euro (mc=2.0, b=5.0) [Causal]', (0.96, 0.68, 0.18), (20, 90, 140)),
        (3, 'MiniLag-v3-SO3 (Ours) [Causal]', (0.18, 0.84, 0.56), (50, 120, 40)),
        (4, 'Butterworth 5Hz [Non-Causal]', (0.30, 0.62, 0.98), (130, 75, 25)),
        (5, 'SmoothNet W=32 [Non-Causal]', (0.94, 0.36, 0.36), (40, 40, 140)),
    ]

    npz_files = sorted(FAB_CACHE.glob('20261227_*.npz'))
    targets = [
        (npz_files[0], VID_DIR / 'real_demo_abrupt_stop_round1.mp4'),
        (npz_files[5], VID_DIR / 'real_demo_abrupt_return_round1.mp4'),
    ]

    renderer = None
    tw, th = 480, 270  # 16:9 tile -> 1440 x 540 grid
    for npz_p, out_mp4 in targets:
        seq_name = npz_p.stem
        raw_d = np.load(npz_p, allow_pickle=True)
        fc = np.load(FILTER_CACHE / f'{seq_name}.npz')
        seq_dir = Path(str(raw_d['seq_dir']))
        K_A = np.asarray(raw_d['K_A'], dtype=np.float32)
        dist_A = np.asarray(raw_d['dist_A'], dtype=np.float64)
        ball_xyz = np.asarray(fc['ball_xyz'], dtype=np.float64)
        ball_valid = np.asarray(fc['ball_valid'], dtype=bool)
        betas = np.asarray(fc['betas'], dtype=np.float32)
        frames = load_undistorted_frames(seq_dir, 'CPC8763000AM', K_A, dist_A)
        T = len(frames)
        H, W = frames[0].shape[:2]
        if renderer is None:
            renderer = OverlayRenderer(faces, W, H)

        verts_map = {}
        j24_map = {}
        for midx, _, _, _ in panels:
            if midx is not None:
                verts_map[midx] = decode_verts(smpl_neutral, fc[f'R_{midx}'], betas, fc[f'tr_{midx}'], device)
                j24_map[midx] = fc[f'j24_{midx}']

        raw_tmp = out_mp4.with_suffix('.raw.mp4')
        vw = cv2.VideoWriter(str(raw_tmp), cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (tw * 3, th * 2))
        for t in range(T):
            bgr = frames[t]
            b_pt = proj_pt(ball_xyz[t], K_A) if ball_valid[t] else None
            tiles = []
            for midx, title, col_rgb, banner_bgr in panels:
                if midx is None:
                    canvas = bgr.copy()
                else:
                    canvas = renderer.render_overlay(bgr, verts_map[midx][t], K_A, color_rgb=col_rgb, alpha=0.70)
                    w_pt = proj_pt(j24_map[midx][t, 21], K_A)
                    if w_pt is not None:
                        cv2.circle(canvas, w_pt, 6, (255, 0, 255), -1, cv2.LINE_AA)
                if b_pt is not None:
                    cv2.circle(canvas, b_pt, 9, (0, 255, 0), 2, cv2.LINE_AA)
                tile = cv2.resize(canvas, (tw, th), interpolation=cv2.INTER_AREA)
                tile = put_banner(tile, f'{title}  [f={t:03d}]', bg_bgr=banner_bgr)
                tiles.append(tile)
            grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
            vw.write(grid)
        vw.release()
        transcode_h264(raw_tmp, out_mp4)
        print(f'[Render] Saved {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)', flush=True)

    if renderer is not None:
        renderer.close()
    print(f'[Step 4] Done in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
