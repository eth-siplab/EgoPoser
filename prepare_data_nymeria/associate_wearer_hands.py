'''
# --------------------------------------------
# data preprocessing for Nymeria dataset, step 5: the wearer's own hands
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
# Jiaxi Jiang (https://jiaxi-jiang.com/)
# Sensing, Interaction & Perception Lab,
# Department of Computer Science, ETH Zurich
'''

"""
Picks the wearer's own left / right hand among the WiLoR boxes of step 4 and resamples them to the 30 fps grid.

The head camera sees many hands that are not the wearer's (other people, hand-like clutter lifted to a plausible
depth), and the detector often gets the chirality of the wearer's own hands (mocap straps, wristbands, lower
fisheye rim) wrong. A gradient-boosted classifier scores every box as {other, own left, own right} from GT-free
features: box geometry, detector score and label, the 3D lift of the box under both chiralities in a
gravity-aligned head frame, and its temporal support in neighbouring images. The ground truth (SMPL-H wrists
projected into the head camera) only labels the training split. Per image and side the most likely box above a
threshold is kept, outliers relative to the median of +-0.5 s are dropped, a per-side range scale (fitted on the
training split) corrects WiLoR's depth, and the wrists are interpolated between consecutive images.

Writes <out_root>/<split>/<seq>/wearer_hands_wilor.npz: {l,r}wrist_pos (T,3), {l,r}wrist_R (T,3,3), {l,r}wrist_valid (T,)

Usage (from the repository root):
    python prepare_data_nymeria/associate_wearer_hands.py fit   --model prepare_data_nymeria/wilor_association.pkl
    python prepare_data_nymeria/associate_wearer_hands.py eval  --model prepare_data_nymeria/wilor_association.pkl --split val --thr 0.3,0.5,0.7
    python prepare_data_nymeria/associate_wearer_hands.py apply --model prepare_data_nymeria/wilor_association.pkl --split all
"""

import argparse
import ctypes
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '8')        # sklearn's OpenMP spins on every core of a loaded shared box
try:
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)          # PR_SET_THP_DISABLE, see extract_wearer_hands_wilor.py
except Exception:                                    # noqa: BLE001
    pass

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# set from the command line in main()
EXTRACTED = Path('dataset/nymeria_extracted')
SPLIT_JSON = Path('data_split/nymeria/egoexo_nymeria_split.json')
J_LWRIST, J_RWRIST = 20, 21
BOX_GROW = 0.625          # own-hand label: the GT wrist projects inside the box grown to 1.25x ...
LABEL_MAX_ERR = 0.25      # ... and the lift under that hand's chirality lands within 25 cm of it (so the classifier
                          # also learns to reject own-hand boxes whose lift failed, and huge clutter boxes)
OUTLIER_WIN_NS = 500_000_000   # temporal cleanup: drop picks > OUTLIER_DIST from the median pick within +-0.5 s
OUTLIER_DIST = 0.20
MAX_GAP_NS = 70_000_000   # interpolate between detections at most this far apart (one missing 30 fps image)
NEAREST_NS = 20_000_000


# ----------------------------------------------------------------------------- io / geometry
def seq_dir(split: str, seq: str) -> Path:
    return EXTRACTED / split / seq


def load_raw(split: str, seq: str) -> dict:
    return dict(np.load(seq_dir(split, seq) / 'wearer_hands_wilor_raw.npz'))


def grid_tc(split: str, seq: str) -> np.ndarray:
    return np.loadtxt(seq_dir(split, seq) / 'timestamps.csv', delimiter=',', skiprows=1)[:, 1].astype(np.int64)


def fisheye624(P: np.ndarray, prm: np.ndarray) -> np.ndarray:
    f, cx, cy = prm[:3]; k = prm[3:9]; p = prm[9:11]; s = prm[11:15]
    z = np.maximum(P[..., 2], 1e-6)
    a, b = P[..., 0] / z, P[..., 1] / z
    r = np.hypot(a, b); th = np.arctan(r); t2 = th * th
    poly = 1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * (k[3] + t2 * (k[4] + t2 * k[5])))))
    sc = np.where(r > 1e-9, th * poly / np.maximum(r, 1e-9), 1.0)
    x, y = a * sc, b * sc
    r2 = x * x + y * y; t = 2 * (x * p[0] + y * p[1])
    return np.stack([f * (x * (1 + t) + r2 * p[0] + s[0] * r2 + s[1] * r2 * r2) + cx,
                     f * (y * (1 + t) + r2 * p[1] + s[2] * r2 + s[3] * r2 * r2) + cy], -1)


def camera_poses(raw: dict):
    """World-from-camera rotation / centre per detection (head pose at the image time)."""
    Tdc = raw['T_device_camera']
    R_wc = raw['head_R_w'] @ Tdc[:3, :3]
    c_wc = raw['head_R_w'] @ Tdc[:3, 3] + raw['head_pos_w']
    return R_wc, c_wc


def gravity_head_frame(R_wc: np.ndarray) -> np.ndarray:
    """(N,3,3) columns = forward (camera axis flattened), left, up; world is z-up."""
    fwd = R_wc[:, :, 2].copy(); fwd[:, 2] = 0
    fwd /= np.linalg.norm(fwd, axis=-1, keepdims=True) + 1e-9
    up = np.broadcast_to(np.array([0., 0., 1.]), fwd.shape)
    return np.stack([fwd, np.cross(up, fwd), up], axis=-1)


# ----------------------------------------------------------------------------- features / labels
def features(raw: dict) -> np.ndarray:
    n = len(raw['conf'])
    if n == 0:
        return np.zeros((0, 0))
    R_wc, c_wc = camera_poses(raw)
    G = gravity_head_frame(R_wc)
    box = raw['box_up'] / 1408.
    wh = np.maximum(box[:, 2:] - box[:, :2], 1e-3)
    img = raw['img_idx']
    _, inv, cnt = np.unique(img, return_inverse=True, return_counts=True)
    rank = np.zeros(n)
    for i in np.unique(inv):                       # confidence rank within the image
        m = np.where(inv == i)[0]
        rank[m[np.argsort(-raw['conf'][m])]] = np.arange(len(m))
    cols = [raw['conf'], raw['is_right'].astype(float), (box[:, :2] + box[:, 2:]).T / 2, np.log(wh).T,
            np.log(raw['f_v']), cnt[inv], rank]
    # image order of each detection, to look at the neighbouring images
    uimg, img_rank = np.unique(img, return_inverse=True)
    for h in (0, 1):
        p = np.einsum('nji,nj->ni', G, raw['wrist_w'][:, h] - raw['head_pos_w'])        # head-gravity frame
        Rl = np.einsum('nji,njk->nik', G, raw['R_w'][:, h])
        cols += [p.T, np.linalg.norm(raw['wrist_cam'][:, h], axis=-1), raw['cam_s'][:, h],
                 Rl[:, :, 0].T, Rl[:, :, 1].T]
        cols += temporal_support(p, img_rank)
    return np.column_stack([np.atleast_2d(c).T if np.ndim(c) == 1 else np.asarray(c).T for c in cols])


def temporal_support(p: np.ndarray, img_rank: np.ndarray, reach: int = 5, radius: float = 0.10):
    """Distance (head-gravity frame, same chirality hypothesis) to the closest detection in the previous and next
    image, and the number of images within +-reach that have a detection within radius. The wearer's hands move
    with the body; clutter and other people do not."""
    n_img = img_rank.max() + 1
    slot = np.zeros(len(p), int)                     # position of each detection within its image
    order = np.argsort(img_rank, kind='stable')
    first = np.searchsorted(img_rank[order], np.arange(n_img))
    slot[order] = np.arange(len(p)) - first[img_rank[order]]
    padded = np.full((n_img + 2 * reach, slot.max() + 1, 3), np.nan)
    padded[img_rank + reach, slot] = p
    nearest, support = {}, np.zeros(len(p))
    for d in range(-reach, reach + 1):
        if d == 0:
            continue
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)       # all-nan rows = no detection in that image
            dist = np.nanmin(np.linalg.norm(padded[img_rank + reach + d] - p[:, None], axis=-1), axis=1)
        dist = np.nan_to_num(dist, nan=1.0)
        if d in (-1, 1):
            nearest[d] = np.minimum(dist, 1.0)
        support += dist < radius
    return [nearest[-1], nearest[1], support]


def gt_labels(raw: dict, split: str, seq: str):
    """0 = other, 1 = own left, 2 = own right; plus the GT wrist in the camera frame for each hand."""
    n = len(raw['conf'])
    J = np.load(seq_dir(split, seq) / 'wearer_smplh_fk_nymeriaplus.npz')['joints_pos']
    tc = grid_tc(split, seq)[:len(J)]
    g = np.clip(np.searchsorted(tc, raw['t_tc']), 1, len(tc) - 1)
    g = np.where(np.abs(tc[g - 1] - raw['t_tc']) < np.abs(tc[g] - raw['t_tc']), g - 1, g)
    R_wc, c_wc = camera_poses(raw)
    box = raw['box_up']; ctr = (box[:, :2] + box[:, 2:]) / 2; half = (box[:, 2:] - box[:, :2]) * BOX_GROW
    y = np.zeros(n, int); d_best = np.full(n, np.inf)
    gt_cam = np.zeros((n, 2, 3))
    for side, j in ((1, J_LWRIST), (2, J_RWRIST)):
        Pc = np.einsum('nji,nj->ni', R_wc, J[g, j] - c_wc)
        gt_cam[:, side - 1] = Pc
        uv = fisheye624(Pc, raw['projection_params'])
        up = np.stack([1407 - uv[:, 1], uv[:, 0]], -1)                                    # sensor -> upright
        inside = (Pc[:, 2] > 0.05) & np.all(np.abs(up - ctr) <= half, -1)
        lift_ok = np.linalg.norm(raw['wrist_cam'][:, side - 1] - Pc, axis=-1) < LABEL_MAX_ERR
        d = np.linalg.norm(up - ctr, axis=-1)
        take = inside & lift_ok & (d < d_best)
        y[take] = side; d_best[take] = d[take]
    return y, gt_cam


# ----------------------------------------------------------------------------- association
def pick(raw: dict, proba: np.ndarray, thr: float, scale: np.ndarray, clean: bool = True):
    """Per image and side the most likely own-hand box (a box serves one side only). Returns per side
    (t_tc, pos_w, R_w) with the range-corrected lift under that side's chirality."""
    out = {}
    R_wc, c_wc = camera_poses(raw)
    img = raw['img_idx']
    order = np.argsort(img, kind='stable')
    bounds = np.flatnonzero(np.diff(img[order])) + 1
    chosen = {0: [], 1: []}
    for grp in np.split(order, bounds):
        if len(grp) == 0:
            continue
        P = proba[grp][:, 1:]                                         # (m, 2) own-left / own-right
        used = set()
        for s in np.argsort(-P.max(0)):                               # most confident side picks first
            for i in np.argsort(-P[:, s]):
                if i in used or P[i, s] < thr:
                    continue
                chosen[s].append(grp[i]); used.add(i)
                break
    for s, name in ((0, 'lwrist'), (1, 'rwrist')):
        k = np.array(sorted(chosen[s], key=lambda i: raw['t_tc'][i]), int)
        pc = raw['wrist_cam'][k, s] * scale[s]
        pos = np.einsum('nij,nj->ni', R_wc[k], pc) + c_wc[k]
        t = raw['t_tc'][k]
        if clean and len(k):
            # position relative to the head, so walking does not count as an outlier
            rel = pos - raw['head_pos_w'][k]
            lo = np.searchsorted(t, t - OUTLIER_WIN_NS); hi = np.searchsorted(t, t + OUTLIER_WIN_NS, side='right')
            med = np.array([np.median(rel[a:b], axis=0) for a, b in zip(lo, hi)])
            keep = (np.linalg.norm(rel - med, axis=-1) <= OUTLIER_DIST) & (hi - lo >= 3)
            k, pos, t = k[keep], pos[keep], t[keep]
        out[name] = (t, pos, raw['R_w'][k, s], proba[k, 1 + s])
    return out


def resample(tc: np.ndarray, t: np.ndarray, P: np.ndarray, R: np.ndarray):
    """Interpolate between detections in consecutive images, else nearest within NEAREST_NS, else invalid."""
    T = len(tc)
    pos = np.zeros((T, 3), np.float32); rot = np.tile(np.eye(3, dtype=np.float32), (T, 1, 1))
    valid = np.zeros(T, bool)
    if len(t) == 0:
        return pos, rot, valid
    j = np.searchsorted(t, tc, side='right')
    a, b = j - 1, j
    ok_a, ok_b = a >= 0, b < len(t)
    ac, bc = np.clip(a, 0, len(t) - 1), np.clip(b, 0, len(t) - 1)
    interp = ok_a & ok_b & (t[bc] - t[ac] <= MAX_GAP_NS) & (t[bc] > t[ac])
    w = np.where(interp, (tc - t[ac]) / np.maximum(t[bc] - t[ac], 1), 0.)
    pos[interp] = ((1 - w[interp, None]) * P[ac[interp]] + w[interp, None] * P[bc[interp]])
    if interp.any():
        r0 = Rot.from_matrix(R[ac[interp]]); r1 = Rot.from_matrix(R[bc[interp]])
        rot[interp] = (r0 * Rot.from_rotvec((r0.inv() * r1).as_rotvec() * w[interp, None])).as_matrix()
    da = np.where(ok_a, np.abs(tc - t[ac]), np.iinfo(np.int64).max)
    db = np.where(ok_b, np.abs(t[bc] - tc), np.iinfo(np.int64).max)
    near = np.where(da <= db, ac, bc)
    near_ok = ~interp & (np.minimum(da, db) <= NEAREST_NS)
    pos[near_ok] = P[near[near_ok]]; rot[near_ok] = R[near[near_ok]]
    valid = interp | near_ok
    return pos, rot, valid


def hysteresis(pos, rot, valid, onset: int, hold: int):
    """Causal on/off hysteresis of a wrist track on the frame grid: a track turns on only after `onset` consecutive
    tracked frames (drops sporadic picks), and a lost track keeps its last pose for up to `hold` frames (bridges short
    dropouts). Both only look at past frames, so the input stays online."""
    pos, rot, out = pos.copy(), rot.copy(), np.zeros_like(valid)
    run = since = 0
    on = False
    for i in range(len(valid)):
        run = run + 1 if valid[i] else 0
        if valid[i] and (on or run >= onset):
            on, since, out[i] = True, 0, True
        elif on and since < hold:
            since += 1
            pos[i], rot[i], out[i] = pos[i - 1], rot[i - 1], True
        else:
            on = False
    return pos, rot, out


def to_grid(split: str, seq: str, raw: dict, model: dict) -> dict:
    tc = grid_tc(split, seq)
    if model.get('oracle'):                          # analysis only: GT labels as the association
        global LABEL_MAX_ERR
        keep, LABEL_MAX_ERR = LABEL_MAX_ERR, model['oracle']
        y, _ = gt_labels(raw, split, seq)
        LABEL_MAX_ERR = keep
        proba = np.eye(3)[y]
    else:
        X = features(raw)
        proba = model['clf'].predict_proba(X) if len(X) else np.zeros((0, 3))
    sel = pick(raw, proba, model['thr'], model['scale'], model.get('clean', True))
    out = {}
    for name in ('lwrist', 'rwrist'):
        t, P, R, _ = sel[name]
        pos, rot, valid = resample(tc, t, P, R)
        if model.get('onset', 0) > 1 or model.get('hold', 0) > 0:
            pos, rot, valid = hysteresis(pos, rot, valid, model.get('onset', 0), model.get('hold', 0))
        out[f'{name}_pos'], out[f'{name}_R'], out[f'{name}_valid'] = pos, rot, valid
    return out


# ----------------------------------------------------------------------------- commands
def split_seqs(name: str, need_gt: bool = True) -> list[tuple[str, str]]:
    d = json.load(open(SPLIT_JSON))
    names = ['test', 'train', 'val'] if name == 'all' else [name]
    need = ['wearer_hands_wilor_raw.npz'] + (['wearer_smplh_fk_nymeriaplus.npz', 'wearer_ego.npz'] if need_gt else [])
    # val sequences live in the extracted train directory; a few sequences have no NymeriaPlus GT
    return [('test' if n == 'test' else 'train', s) for n in names for s in d[n]
            if all((seq_dir('test' if n == 'test' else 'train', s) / f).exists() for f in need)]


def cmd_fit(args):
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xs, ys, ratio = [], [], {0: [], 1: []}
    for sp, s in split_seqs(args.fit_split):
        raw = load_raw(sp, s)
        if len(raw['conf']) == 0:
            continue
        y, gt_cam = gt_labels(raw, sp, s)
        Xs.append(features(raw)); ys.append(y)
        for side in (0, 1):
            m = y == side + 1
            ratio[side].append(np.linalg.norm(gt_cam[m, side], axis=-1) / np.linalg.norm(raw['wrist_cam'][m, side], axis=-1))
    X, y = np.concatenate(Xs), np.concatenate(ys)
    print(f'train detections {len(y)} | other {np.mean(y == 0):.2f} own-L {np.mean(y == 1):.2f} own-R {np.mean(y == 2):.2f}')
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                         l2_regularization=1.0, random_state=0).fit(X, y)
    scale = np.array([np.exp(np.median(np.log(np.concatenate(ratio[s])))) for s in (0, 1)])
    print(f'range scale (GT / WiLoR) left {scale[0]:.3f} right {scale[1]:.3f}')
    model = dict(clf=clf, scale=scale, thr=args.thr)
    # threshold on the subject-disjoint val split: best grid-level error x coverage trade-off is left to eval
    pickle.dump(model, open(args.model, 'wb'))
    print('saved', args.model)


def evaluate(pairs, model) -> dict:
    agg = {n: dict(valid=[], rec=[], fp=[], err=[]) for n in ('lwrist', 'rwrist')}
    for sp, s in pairs:
        raw = load_raw(sp, s)
        H = to_grid(sp, s, raw, model)
        J = np.load(seq_dir(sp, s) / 'wearer_smplh_fk_nymeriaplus.npz')['joints_pos']
        ego = np.load(seq_dir(sp, s) / 'wearer_ego.npz')
        T = min(len(J), len(H['lwrist_valid']))
        Tdc, prm = raw['T_device_camera'], raw['projection_params']
        R_wc = ego['wearer_head_R'][:T] @ Tdc[:3, :3]
        c_wc = np.einsum('tij,j->ti', ego['wearer_head_R'][:T], Tdc[:3, 3]) + ego['wearer_head_pos'][:T]
        span = np.zeros(T, bool)
        tc = grid_tc(sp, s)[:T]
        span[(tc >= raw['img_t_tc'].min()) & (tc <= raw['img_t_tc'].max())] = True
        for name, j in (('lwrist', J_LWRIST), ('rwrist', J_RWRIST)):
            Pc = np.einsum('tji,tj->ti', R_wc, J[:T, j] - c_wc)
            uv = fisheye624(Pc, prm)
            th = np.arctan2(np.hypot(Pc[:, 0], Pc[:, 1]), Pc[:, 2])
            fov = (Pc[:, 2] > 0.05) & (th < np.deg2rad(85)) & np.all((uv >= 0) & (uv < 1408), -1)
            v = H[f'{name}_valid'][:T]
            e = np.linalg.norm(H[f'{name}_pos'][:T] - J[:T, j], axis=-1)
            agg[name]['valid'].append(v[span]); agg[name]['rec'].append(v[span & fov]); agg[name]['fp'].append(v[span & ~fov])
            agg[name]['err'].append(e[span & v])
    res = {}
    for name, d in agg.items():
        e = np.concatenate(d['err'])
        res[name] = dict(valid=np.concatenate(d['valid']).mean(), recall=np.concatenate(d['rec']).mean(),
                         valid_out_of_fov=np.concatenate(d['fp']).mean(), err_med=np.median(e) if len(e) else np.nan,
                         err_p90=np.percentile(e, 90) if len(e) else np.nan, frac_gt15=np.mean(e > 0.15) if len(e) else np.nan)
    return res


def cmd_eval(args):
    model = pickle.load(open(args.model, 'rb'))
    model['oracle'] = args.oracle
    pairs = split_seqs(args.split)
    hyst = [tuple(int(v) for v in h.split(':')) for h in args.hysteresis.split(',')] if args.hysteresis else [(0, 0)]
    for thr, clean, (onset, hold) in [(t, c, h) for t in ([model['thr']] if args.thr is None else [float(x) for x in args.thr.split(',')])
                                      for c in ((True,) if args.hysteresis else (False, True)) for h in hyst]:
        model['thr'], model['clean'], model['onset'], model['hold'] = thr, clean, onset, hold
        res = evaluate(pairs, model)
        print(f'[{args.split} n={len(pairs)}] thr {thr:.2f} clean {int(clean)} onset {onset} hold {hold}: ' + ' | '.join(
            f"{n[0]}: valid {r['valid']:.2f} rec {r['recall']:.2f} oof {r['valid_out_of_fov']:.2f} "
            f"err {100 * r['err_med']:.1f}/{100 * r['err_p90']:.0f} cm >15cm {r['frac_gt15']:.2f}" for n, r in res.items()),
            flush=True)


def cmd_apply(args):
    model = pickle.load(open(args.model, 'rb'))
    if args.thr is not None:
        model['thr'] = float(args.thr)
    if args.hysteresis:
        model['onset'], model['hold'] = (int(v) for v in args.hysteresis.split(':'))
    for sp, s in split_seqs(args.split, need_gt=False):
        H = to_grid(sp, s, load_raw(sp, s), model)
        tmp = seq_dir(sp, s) / (args.out_name + '.tmp.npz')
        np.savez_compressed(tmp, **H)
        os.replace(tmp, seq_dir(sp, s) / (args.out_name + '.npz'))
        print(f'{sp}/{s}: L {H["lwrist_valid"].mean():.2f} R {H["rwrist_valid"].mean():.2f}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['fit', 'eval', 'apply'])
    ap.add_argument('--model', default='prepare_data_nymeria/wilor_association.pkl')
    ap.add_argument('--out_root', default='dataset/nymeria_extracted')
    ap.add_argument('--split_file', default='data_split/nymeria/egoexo_nymeria_split.json')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test', 'all'])
    ap.add_argument('--out_name', default='wearer_hands_wilor', help='apply: output file name (without .npz)')
    ap.add_argument('--hysteresis', default='', help='onset:hold in frames (eval: comma list to sweep); '
                                                    'causal on/off hysteresis of the wrist tracks, off by default')
    ap.add_argument('--fit_split', default='train')
    ap.add_argument('--oracle', type=float, default=0, help='eval with GT association; value = 3D label gate (m)')
    ap.add_argument('--thr', default=None, help="fit: default threshold; eval: comma list to sweep")
    args = ap.parse_args()
    global EXTRACTED, SPLIT_JSON
    EXTRACTED, SPLIT_JSON = Path(args.out_root), Path(args.split_file)
    if args.cmd == 'fit':
        args.thr = float(args.thr) if args.thr else 0.5
    {'fit': cmd_fit, 'eval': cmd_eval, 'apply': cmd_apply}[args.cmd](args)


if __name__ == '__main__':
    main()
