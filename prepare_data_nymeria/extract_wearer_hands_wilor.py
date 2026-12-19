'''
# --------------------------------------------
# data preprocessing for Nymeria dataset, step 4: vision-based hand tracking
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
# Jiaxi Jiang (https://jiaxi-jiang.com/)
# Sensing, Interaction & Perception Lab,
# Department of Computer Science, ETH Zurich
'''

"""
Runs WiLoR (https://github.com/rolpotamias/WiLoR) on every frame of the wearer's head RGB camera (1408^2 fisheye,
15 or 30 fps depending on the recording) within the span of timestamps.csv:
  1. WiLoR's YOLO hand detector on the upright fisheye image at full resolution (the wearer's own hands sit on
     the lower rim of the fisheye and are missed at the default 640 input).
  2. Per box, a virtual pinhole camera aimed at the hand; the 256^2 WiLoR patch is sampled straight from the
     fisheye image, so the regressed global hand orientation stays valid far off the optical axis.
  3. WiLoR regression under both chiralities (the detector's left/right label is unreliable on the wearer's own
     hands) -> wrist position / orientation in the virtual camera, with depth from its focal length -> head
     camera -> world with the MPS closed-loop pose of the glasses at the capture time.
Writes every box to <out_root>/<split>/<seq>/wearer_hands_wilor_raw.npz. Step 5 (associate_wearer_hands.py) picks
the wearer's own hands among them and writes the per-frame wearer_hands_wilor.npz used by the dataloader.

Requires a WiLoR clone with its weights (pretrained_models/{wilor_final.ckpt,detector.pt,model_config.yaml},
mano_data/MANO_RIGHT.pkl), projectaria_tools and ultralytics, and a GPU.
Opening a VRS file scans all of its records, which is very slow on network file systems: use --stage_dir to copy
each recording to a local disk first (the next one is prefetched while the current one is processed).

Usage (from the repository root):
    python prepare_data_nymeria/extract_wearer_hands_wilor.py --nymeria_root /path/to/nymeria --wilor_root /path/to/WiLoR \\
        --split all --fp16 [--stage_dir /local/scratch] [--shard 0/4]
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import ctypes

# Opt out of transparent huge pages before anything allocates: numpy madvises large arrays (decoded 1408^2 frames,
# ultralytics batches) for THP, and on a fragmented host every such page fault runs synchronous compaction
# (kernel time was 10x user time). PR_SET_THP_DISABLE is inherited by the decoder processes.
try:
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)          # PR_SET_THP_DISABLE
except Exception:                                    # noqa: BLE001 - non-Linux
    pass

import numpy as np
import torch
import torch.nn.functional as F

# set from the command line in main()
NYMERIA_RAW = Path('nymeria')
EXTRACTED = Path('dataset/nymeria_extracted')

PATCH = 256                 # WiLoR input size
SUPERSAMPLE = 2             # sample the patch at 2x and area-average (anti-aliasing)
RESCALE = 2.0               # WiLoR demo bbox padding
BBOX_SHAPE = (192, 256)     # WiLoR cfg.MODEL.BBOX_SHAPE (w, h)
DET_CONF = 0.1             # stored raw; the wearer's own hands (mocap straps + wristband) often score low
BATCH = 32                  # images per detector / regressor batch
MAX_DETS = 6                # boxes per image passed to WiLoR
WILOR_CHUNK = 128           # patches per WiLoR forward
DET_SIZE = 1408             # detector input: full resolution. At 640 the wearer's own hands (lower fisheye rim)
                            # get too small: own-hand recall 0.33 -> 0.73 on a GT-labelled test segment


# ----------------------------------------------------------------------------- camera model
def fisheye624_project(P: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """Aria FisheyeRadTanThinPrism (Fisheye624, single focal) projection. P (...,3) -> (...,2) pixels."""
    f, cx, cy = params[0], params[1], params[2]
    k, p, s = params[3:9], params[9:11], params[11:15]
    z = P[..., 2].clamp(min=1e-6)
    a, b = P[..., 0] / z, P[..., 1] / z
    r = torch.sqrt(a * a + b * b)
    th = torch.atan(r)
    th2 = th * th
    poly = 1 + th2 * (k[0] + th2 * (k[1] + th2 * (k[2] + th2 * (k[3] + th2 * (k[4] + th2 * k[5])))))
    scale = torch.where(r > 1e-9, th * poly / r.clamp(min=1e-9), torch.ones_like(r))
    x, y = a * scale, b * scale
    r2 = x * x + y * y
    t = 2 * (x * p[0] + y * p[1])
    xd = x * (1 + t) + r2 * p[0] + s[0] * r2 + s[1] * r2 * r2
    yd = y * (1 + t) + r2 * p[1] + s[2] * r2 + s[3] * r2 * r2
    return torch.stack([f * xd + cx, f * yd + cy], dim=-1)


def check_projection(calib, params: torch.Tensor) -> float:
    rng = np.random.default_rng(0)
    d = rng.normal(size=(2000, 3)); d[:, 2] = np.abs(d[:, 2]) + 0.3
    ref, pts = [], []
    for q in d:
        uv = calib.project_no_checks(q)
        if uv is not None and np.all(np.isfinite(uv)):
            ref.append(uv); pts.append(q)
    ours = fisheye624_project(torch.tensor(np.array(pts)), params.double().cpu()).numpy()
    return float(np.abs(ours - np.array(ref)).max())


def look_at(z: np.ndarray, down_ref: np.ndarray) -> np.ndarray:
    """Rotation (virtual cam -> head cam) with optical axis z and image-down axis closest to down_ref."""
    z = z / np.linalg.norm(z)
    y = down_ref - (down_ref @ z) * z
    y = y / np.linalg.norm(y)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def expand_to_aspect_ratio(wh: np.ndarray, target=BBOX_SHAPE) -> np.ndarray:
    w, h = wh
    w_t, h_t = target
    if h / w < h_t / w_t:
        return np.array([w, max(w * h_t / w_t, h)])
    return np.array([max(h * w_t / h_t, w), h])


# ----------------------------------------------------------------------------- per-seq pipeline
def upright_to_sensor(uv_up: np.ndarray, H: int) -> np.ndarray:
    """upright = np.rot90(sensor, k=-1): upright (u', v') <- sensor (v', H-1-u')."""
    return np.stack([uv_up[..., 1], H - 1 - uv_up[..., 0]], axis=-1)


def box_border(box: np.ndarray, n: int = 8) -> np.ndarray:
    x1, y1, x2, y2 = box
    t = np.linspace(0, 1, n)
    xs, ys = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
    return np.concatenate([np.stack([xs, np.full(n, y1)], 1), np.stack([xs, np.full(n, y2)], 1),
                           np.stack([np.full(n, x1), ys], 1), np.stack([np.full(n, x2), ys], 1)])


def virtual_camera(calib, box_up: np.ndarray, H: int):
    """Aim a virtual pinhole at a detected box. Returns R_v (virtual -> head cam) and focal f_v for a PATCH^2 image
    that covers the same padded square WiLoR's ViTDetDataset would crop."""
    rays = []
    for uv in upright_to_sensor(box_border(box_up), H):
        r = calib.unproject_no_checks(uv.astype(np.float64))
        if r is not None and np.all(np.isfinite(r)):
            rays.append(r / np.linalg.norm(r))
    rays = np.array(rays)
    down = np.array([1.0, 0.0, 0.0])              # sensor +x == image-down of the upright image
    R_v = look_at(rays.mean(0), down)
    for _ in range(2):                            # re-center on the box extent seen by the virtual camera
        q = rays @ R_v
        xy = q[:, :2] / q[:, 2:3]
        c = (xy.min(0) + xy.max(0)) / 2
        R_v = look_at(R_v @ np.array([c[0], c[1], 1.0]), down)
    q = rays @ R_v
    xy = q[:, :2] / q[:, 2:3]
    wh = expand_to_aspect_ratio(RESCALE * (xy.max(0) - xy.min(0)))
    f_v = PATCH / wh.max()
    return R_v, f_v


def sample_patches(img: torch.Tensor, R_v: torch.Tensor, f_v: torch.Tensor, params: torch.Tensor,
                   flip: torch.Tensor) -> torch.Tensor:
    """img (N,3,H,W) float, R_v (N,3,3), f_v (N,) -> (N,3,PATCH,PATCH) in [0,255]."""
    N, _, H, W = img.shape
    S = PATCH * SUPERSAMPLE
    g = (torch.arange(S, device=img.device, dtype=torch.float32) + 0.5) / SUPERSAMPLE - PATCH / 2
    gy, gx = torch.meshgrid(g, g, indexing='ij')
    x = gx[None] / f_v[:, None, None]
    y = gy[None] / f_v[:, None, None]
    x = torch.where(flip[:, None, None], -x, x)   # WiLoR sees left hands mirrored
    rays = torch.stack([x, y, torch.ones_like(x)], -1) @ R_v.transpose(1, 2)[:, None]   # (N,S,S,3) head cam
    uv = fisheye624_project(rays, params)
    grid = torch.stack([(2 * uv[..., 0] + 1) / W - 1, (2 * uv[..., 1] + 1) / H - 1], -1)
    out = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return F.avg_pool2d(out, SUPERSAMPLE)


def load_closed_loop(mps_csv: Path):
    from projectaria_tools.core import mps
    traj = mps.read_closed_loop_trajectory(str(mps_csv))
    t_us = np.array([p.tracking_timestamp.total_seconds() * 1e6 for p in traj]).round().astype(np.int64)
    return traj, t_us


def pose_at(traj, t_us: np.ndarray, t_ns: int):
    j = int(np.clip(np.searchsorted(t_us, t_ns // 1000), 1, len(t_us) - 1))
    j = j - 1 if abs(t_us[j - 1] * 1000 - t_ns) < abs(t_us[j] * 1000 - t_ns) else j
    return traj[j].transform_world_device.to_matrix(), abs(int(t_us[j]) * 1000 - t_ns)


_W = {}


def _decoder_init(vrs_path: str):
    from projectaria_tools.core import data_provider
    _W['vdp'] = data_provider.create_vrs_data_provider(vrs_path)
    _W['sid'] = _W['vdp'].get_stream_id_from_label('camera-rgb')


def _decode(idx: int):
    """Runs in a decoder process: projectaria holds the GIL while decoding, so threads would serialize."""
    try:
        img, rec = _W['vdp'].get_image_data_by_index(_W['sid'], int(idx))
        return int(idx), rec.capture_timestamp_ns, img.to_numpy_array()
    except Exception as e:                # noqa: BLE001 - a corrupt record must not kill the sequence
        return int(idx), None, repr(e)


@torch.no_grad()
def run_seq(seq: str, split: str, det, model, cfg, device, max_images: int | None = None, n_readers: int = 4,
            src: Path | None = None):
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions

    out_dir = EXTRACTED / split / seq
    grid_tc = np.loadtxt(out_dir / 'timestamps.csv', delimiter=',', skiprows=1)[:, 1].astype(np.int64)
    src = src or NYMERIA_RAW / seq
    vrs_path = str(src / 'recording_head/data/data.vrs')
    vdp = data_provider.create_vrs_data_provider(vrs_path)
    t_load = time.time()
    traj, traj_t_us = load_closed_loop(src / 'recording_head/mps/slam/closed_loop_trajectory.csv')

    print(f'  {seq}: trajectory loaded in {time.time() - t_load:.0f}s', flush=True)
    calib = vdp.get_device_calibration().get_camera_calib('camera-rgb')
    H, W = [int(v) for v in calib.get_image_size()][::-1]
    T_dc = calib.get_transform_device_camera().to_matrix()
    params_np = np.asarray(calib.projection_params(), dtype=np.float64)
    assert calib.model_name().name == 'FISHEYE624' and len(params_np) == 15, (calib.model_name(), len(params_np))
    params = torch.tensor(params_np, dtype=torch.float32, device=device)
    err = check_projection(calib, torch.tensor(params_np))
    assert err < 1e-2, f'fisheye projection mismatch {err:.4f}px'

    sid = vdp.get_stream_id_from_label('camera-rgb')
    d0 = vdp.convert_from_timecode_to_device_time_ns(int(grid_tc[0])) - 100_000_000
    d1 = vdp.convert_from_timecode_to_device_time_ns(int(grid_tc[-1])) + 100_000_000
    i0 = vdp.get_index_by_time_ns(sid, d0, TimeDomain.DEVICE_TIME, TimeQueryOptions.AFTER)
    i1 = vdp.get_index_by_time_ns(sid, d1, TimeDomain.DEVICE_TIME, TimeQueryOptions.BEFORE)
    indices = np.arange(i0, i1 + 1)
    if max_images:
        indices = indices[:max_images]

    pool = get_context('spawn').Pool(n_readers, initializer=_decoder_init,
                                     initargs=(vrs_path,))
    it = pool.imap(_decode, indices.tolist(), chunksize=4)

    mean = torch.tensor(255. * np.array(cfg.MODEL.IMAGE_MEAN), device=device).view(1, 3, 1, 1).float()
    std = torch.tensor(255. * np.array(cfg.MODEL.IMAGE_STD), device=device).view(1, 3, 1, 1).float()
    M = torch.diag(torch.tensor([-1., 1., 1.], device=device))

    img_t_dev = []
    # per detection; hypothesis axis h: 0 = regressed as a left hand, 1 = as a right hand
    D = {k: [] for k in ('img_idx', 't_dev', 'is_right', 'conf', 'box_up', 'f_v', 'wrist_cam', 'wrist_w', 'R_w',
                         'kp_w', 'betas', 'cam_s', 'head_pos_w', 'head_R_w', 'pose_dt_ns')}
    host_buf = torch.empty((BATCH, H, W, 3), dtype=torch.uint8).pin_memory()
    det_buf = torch.empty((BATCH, DET_SIZE, DET_SIZE, 3), dtype=torch.uint8).pin_memory()
    t_start = time.time()
    tm = dict(read=0., det=0., copy=0., yolo=0., h2d=0., wilor=0., post=0.)
    n_done = 0
    while True:
        t0 = time.time()
        batch = list(islice(it, BATCH))
        tm['read'] += time.time() - t0
        if not batch:
            break
        good = [b for b in batch if b[1] is not None]
        img_t_dev += [b[1] for b in good]
        n_done += len(batch)
        if not good:
            continue
        t0 = time.time()
        # Large fresh allocations are very slow on this box (page faults + direct reclaim), so everything goes
        # through buffers allocated once: pinned host batch -> GPU; rotate / BGR / resize to the detector size on
        # the GPU; only the small detector images come back to the host (standard ultralytics numpy path).
        nb = len(good)
        for k, b in enumerate(good):
            host_buf[k].copy_(torch.from_numpy(b[2]))
        imgs = host_buf[:nb].to(device, non_blocking=True).permute(0, 3, 1, 2)             # uint8 RGB, sensor
        tm['h2d'] += time.time() - t0; t1 = time.time()
        up = torch.rot90(imgs, k=-1, dims=(2, 3)).flip(1)                                    # == np.rot90(k=-1), BGR
        if DET_SIZE != W:
            up = F.interpolate(up.float(), size=(DET_SIZE, DET_SIZE), mode='bilinear', align_corners=False)
            up = up.round().clamp(0, 255).to(torch.uint8)
        det_buf[:nb].copy_(up.permute(0, 2, 3, 1))
        tm['copy'] += time.time() - t1; t1 = time.time()
        results = det.predict([det_buf[k].numpy() for k in range(nb)], conf=DET_CONF, verbose=False,
                              device=device.index, imgsz=DET_SIZE, half=True)
        tm['yolo'] += time.time() - t1
        tm['det'] += time.time() - t0

        jobs = []                                      # (k in good, is_right, conf, box_up)
        for k, res in enumerate(results):
            bx = res.boxes.xyxy.cpu().numpy() * (W / DET_SIZE); cl = res.boxes.cls.cpu().numpy().astype(int)
            cf = res.boxes.conf.cpu().numpy()
            # keep every box (other people's hands are common and often more confident); the wearer's own
            # hand per side is chosen after lifting to 3D, by distance to the head
            for j in np.argsort(-cf)[:MAX_DETS]:
                jobs.append((k, int(cl[j]), float(cf[j]), bx[j]))
        if not jobs:
            continue

        t0 = time.time()
        R_vs, f_vs = zip(*[virtual_camera(calib, j[3], H) for j in jobs])
        N = len(jobs)
        R_v = torch.tensor(np.array(R_vs), dtype=torch.float32, device=device).repeat(2, 1, 1)
        f_v = torch.tensor(np.array(f_vs), dtype=torch.float32, device=device).repeat(2)
        # The detector's left/right label is unreliable on the wearer's own (strapped, rim-distorted) hands, so
        # every box is regressed under both chiralities: rows [:N] as a left hand (mirrored), [N:] as a right hand.
        left = torch.arange(2 * N, device=device) < N
        img_sel = imgs[[j[0] for j in jobs]]
        patch = torch.cat([sample_patches(img_sel.float(), R_v[:N], f_v[:N], params, left[:N]),
                           sample_patches(img_sel.float(), R_v[N:], f_v[N:], params, left[N:])])
        x = ((patch - mean) / std).to(next(model.parameters()).dtype)
        outs = [model({'img': x[i:i + WILOR_CHUNK]}) for i in range(0, 2 * N, WILOR_CHUNK)]
        R = torch.cat([o['pred_mano_params']['global_orient'][:, 0] for o in outs]).float()   # (2N,3,3) virtual cam
        kp = torch.cat([o['pred_keypoints_3d'] for o in outs]).float()                          # (2N,21,3)
        cam = torch.cat([o['pred_cam'] for o in outs]).float()
        betas = torch.cat([o['pred_mano_params']['betas'] for o in outs]).float()
        kp[left, :, 0] *= -1
        R[left] = M @ R[left] @ M
        cam_t = torch.stack([torch.where(left, -cam[:, 1], cam[:, 1]), cam[:, 2],
                             2 * f_v / (PATCH * cam[:, 0] + 1e-9)], -1)
        kp_c = (kp + cam_t[:, None]) @ R_v.transpose(1, 2)                            # head camera frame
        R_c = R_v @ R
        kp_c = kp_c.view(2, N, 21, 3).transpose(0, 1).cpu().numpy().astype(np.float64)    # (N, 2, 21, 3)
        R_c = R_c.view(2, N, 3, 3).transpose(0, 1).cpu().numpy().astype(np.float64)
        betas = betas.view(2, N, -1).transpose(0, 1).cpu().numpy()
        cam_s = cam[:, 0].view(2, N).T.cpu().numpy()
        tm['wilor'] += time.time() - t0
        t0 = time.time()

        for n, (k, side, cf, box) in enumerate(jobs):
            t_dev = good[k][1]
            T_wd, dt = pose_at(traj, traj_t_us, t_dev)
            T_wc = T_wd @ T_dc
            D['img_idx'].append(good[k][0]); D['t_dev'].append(t_dev); D['is_right'].append(side == 1)
            D['conf'].append(cf); D['box_up'].append(box); D['f_v'].append(f_vs[n])
            D['wrist_cam'].append(kp_c[n, :, 0])
            D['kp_w'].append(kp_c[n] @ T_wc[:3, :3].T + T_wc[:3, 3])
            D['wrist_w'].append(D['kp_w'][-1][:, 0])
            D['R_w'].append(T_wc[:3, :3] @ R_c[n])
            D['betas'].append(betas[n]); D['cam_s'].append(cam_s[n])
            D['head_pos_w'].append(T_wd[:3, 3]); D['head_R_w'].append(T_wd[:3, :3])
            D['pose_dt_ns'].append(dt)
        tm['post'] += time.time() - t0
        if n_done % (BATCH * 20) < BATCH:
            el = time.time() - t_start
            print(f'  {seq}: {n_done}/{len(indices)} imgs  {n_done / el:.1f} img/s  dets {len(D["t_dev"])}  '
                  + ' '.join(f'{k} {v:.0f}s' for k, v in tm.items()), flush=True)

    pool.close(); pool.join()
    print(f'  {seq}: {n_done} imgs in {time.time() - t_start:.0f}s  ' + ' '.join(f'{k} {v:.0f}s' for k, v in tm.items()),
          flush=True)
    img_t_dev = np.array(sorted(img_t_dev), dtype=np.int64)
    raw = {k: np.array(v) for k, v in D.items()}
    raw['t_tc'] = np.array([vdp.convert_from_device_time_to_timecode_ns(int(t)) for t in raw['t_dev']], np.int64)
    raw['img_t_tc'] = np.array([vdp.convert_from_device_time_to_timecode_ns(int(t)) for t in img_t_dev], np.int64)
    raw['T_device_camera'] = T_dc
    raw['projection_params'] = params_np
    return grid_tc, raw


# ----------------------------------------------------------------------------- io
STAGE_FILES = ('recording_head/data/data.vrs', 'recording_head/mps/slam/closed_loop_trajectory.csv')


def stage(seq: str, stage_root: Path) -> Path:
    """Copy the files we read to local disk. Opening a VRS file scans its records; over NFS that scan is
    thousands of small random reads (~3 MB/s), while a sequential copy runs at 150+ MB/s."""
    dst = stage_root / seq
    for rel in STAGE_FILES:
        out = dst / rel
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + '.part')
            shutil.copyfile(NYMERIA_RAW / seq / rel, tmp)
            os.replace(tmp, out)
    return dst


def atomic_savez(path: Path, **arrays):
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def main():
    global NYMERIA_RAW, EXTRACTED
    parser = argparse.ArgumentParser()
    parser.add_argument('--nymeria_root', required=True, help='raw Nymeria dataset (<seq>/recording_head/...)')
    parser.add_argument('--wilor_root', required=True, help='WiLoR clone with its pretrained models')
    parser.add_argument('--out_root', default='dataset/nymeria_extracted')
    parser.add_argument('--split_file', default='data_split/nymeria/egoexo_nymeria_split.json')
    parser.add_argument('--split', default='all', choices=['train', 'val', 'test', 'all'])
    parser.add_argument('--seqs', default='', help='comma separated subset of the split')
    parser.add_argument('--shard', default='0/1', help='i/n: process every n-th sequence starting at i')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--readers', type=int, default=4, help='VRS decoding processes')
    parser.add_argument('--fp16', action='store_true', help='WiLoR in half precision (differences < 1 cm for the hands in reach)')
    parser.add_argument('--stage_dir', default='', help='copy each recording to this local directory first')
    parser.add_argument('--max_images', type=int, default=0, help='debug: only the first N images, written as *_preview.npz')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    NYMERIA_RAW, EXTRACTED = Path(args.nymeria_root).resolve(), Path(args.out_root).resolve()
    split_of = json.load(open(args.split_file))
    wilor_root = Path(args.wilor_root).resolve()
    stage_root = Path(args.stage_dir).resolve() if args.stage_dir else None     # before changing into wilor_root

    import cv2
    cv2.setNumThreads(2)                  # the default (all cores) thrashes when several extractors share a machine
    torch.set_num_threads(4)
    sys.path.insert(0, str(wilor_root))
    os.chdir(wilor_root)
    from ultralytics import YOLO
    from wilor.models import load_wilor

    # validation sequences are stored with the training ones
    splits = ['test', 'train', 'val'] if args.split == 'all' else [args.split]
    jobs = [('test' if sp == 'test' else 'train', s) for sp in splits
            for s in (args.seqs.split(',') if args.seqs else split_of[sp])]
    si, sn = map(int, args.shard.split('/'))
    jobs = [j for j in jobs[si::sn] if (EXTRACTED / j[0] / j[1] / 'timestamps.csv').exists()]
    device = torch.device(f'cuda:{args.gpu}')
    model, cfg = load_wilor(checkpoint_path='./pretrained_models/wilor_final.ckpt',
                            cfg_path='./pretrained_models/model_config.yaml')
    model = model.to(device).eval()
    if args.fp16:
        model = model.half()
    det = YOLO('./pretrained_models/detector.pt')

    todo = []
    for split, s in jobs:
        out = EXTRACTED / split / s / 'wearer_hands_wilor_raw.npz'
        if out.exists() and not args.force and not args.max_images:
            print(f'{s}: exists, skip', flush=True)
        else:
            todo.append((split, s))
    prefetch = ThreadPoolExecutor(1)
    staged = {todo[0][1]: prefetch.submit(stage, todo[0][1], stage_root)} if stage_root and todo else {}
    for n, (split, s) in enumerate(todo):
        out = EXTRACTED / split / s / 'wearer_hands_wilor_raw.npz'
        t0 = time.time()
        try:
            src = staged.pop(s).result() if stage_root else None
            if stage_root and n + 1 < len(todo):
                nxt = todo[n + 1][1]
                staged[nxt] = prefetch.submit(stage, nxt, stage_root)
            if src is not None:
                print(f'  {s}: staged ({time.time() - t0:.0f}s wait)', flush=True)
            grid_tc, raw = run_seq(s, split, det, model, cfg, device, args.max_images or None, args.readers, src)
            suffix = '_preview' if args.max_images else ''
            # raw only: the per-frame wearer_hands_wilor.npz is written by the association step
            atomic_savez(out.with_name(f'wearer_hands_wilor_raw{suffix}.npz'), **raw)
            print(f'{s}: done in {time.time() - t0:.0f}s, {len(raw["t_tc"])} detections', flush=True)
        except Exception:
            print(f'{s}: FAILED\n{traceback.format_exc()}', flush=True)
        finally:
            if stage_root:
                shutil.rmtree(stage_root / s, ignore_errors=True)


if __name__ == '__main__':
    main()
