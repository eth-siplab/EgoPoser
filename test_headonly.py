'''
# --------------------------------------------
# evaluation of head-only pose estimation
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
'''
# Usage: python test_headonly.py -opt options/train_egoposer_headonly_offline.yaml --checkpoint model_zoo/egoposer_headonly_offline.pth [--full]
#
# By default, the test split is evaluated on the windows of 128 frames in data_split/headonly/test_windows.txt, with --full on the
# full sequences. The frames before --first_frame are not evaluated, because the online model needs 40 frames before its first prediction.

import argparse
import glob
import os
import pickle
import numpy as np
from tqdm import tqdm
from prepare_data_headonly import load_body_models, forward_kinematics
from utils.utils_headonly import load_model, predict, first_predicted_frame

FPS = 30
WINDOW = 129    # one previous frame for the velocities + 128 frames
LOWER = [0, 1, 2, 4, 5, 7, 8, 10, 11]                             # pelvis, hips, knees, ankles, feet
UPPER = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
FEET, FEET_HEIGHT = [7, 8, 10, 11], np.array([0.08, 0.08, 0.04, 0.04])    # ankles, toes [m]


def quaternion(rotvec):
    """rotation vectors (..., 3) -> quaternions (..., 4), w first"""
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    return np.concatenate([np.cos(angle/2), 0.5*np.sinc(angle/(2*np.pi))*rotvec], axis=-1)


def procrustes(x, y):
    """similarity alignment of x to y for each frame, (T, J, 3)"""
    mx, my = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
    x0, y0 = x-mx, y-my
    U, S, Vt = np.linalg.svd(np.einsum('tji,tjk->tik', y0, x0))
    sign = np.ones_like(S)
    sign[:, -1] = np.sign(np.linalg.det(U)*np.linalg.det(Vt))
    R = np.einsum('tij,tj,tjk->tik', U, sign, Vt)
    scale = (S*sign).sum(-1) / (x0**2).sum((1, 2))
    return scale[:, None, None]*np.einsum('tik,tjk->tji', R, x0) + my


def metrics(pred, gt, pred_quat, gt_quat):
    """positions (T, 22, 3) in meters, quaternions (T, 22, 4)"""
    error = np.linalg.norm(pred-gt, axis=-1) * 1000
    dot = np.abs((pred_quat*gt_quat).sum(-1)).clip(max=1)
    feet = pred[:, FEET]
    height = feet[1:, :, 2] - feet[..., 2].min()
    step = np.abs(np.diff(feet[..., :2], axis=0)).sum(-1)
    skate = np.where(height < FEET_HEIGHT, step*(2-2**(height/FEET_HEIGHT)), 0)
    return {'MPJPE [mm]': error.mean(),
            'PA-MPJPE [mm]': np.linalg.norm(procrustes(pred, gt)-gt, axis=-1).mean() * 1000,
            'Upper [mm]': error[:, UPPER].mean(),
            'Lower [mm]': error[:, LOWER].mean(),
            'MPJRE [deg]': np.rad2deg(2*np.arccos(dot)).mean(),
            'Jitter [m/s^3]': np.linalg.norm(np.diff(pred, n=3, axis=0), axis=-1).mean() * FPS**3,
            'Foot skating [m]': skate.sum()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', default='options/train_egoposer_headonly_offline.yaml')
    parser.add_argument('--checkpoint', default='model_zoo/egoposer_headonly_offline.pth')
    parser.add_argument('--data_root', default='dataset/amass_headonly/test')
    parser.add_argument('--full', action='store_true', help='evaluate on full sequences')
    parser.add_argument('--first_frame', type=int, default=40)
    args = parser.parse_args()

    model = load_model(args.opt, args.checkpoint)
    body = load_body_models(model.opt['body_model']['smpl_path'], genders=())
    first = first_predicted_frame(model)
    assert args.first_frame >= first

    if args.full:
        files = sorted(glob.glob(os.path.join(args.data_root, '**', '*.pkl'), recursive=True))
        clips = [(os.path.relpath(f, args.data_root), 0, None) for f in files]
    else:
        with open('data_split/headonly/test_windows.txt') as f:
            clips = [(name, int(start), int(start)+WINDOW) for name, start in (line.split() for line in f)]

    results = []
    for name, start, end in tqdm(clips):
        with open(os.path.join(args.data_root, name), 'rb') as f:
            data = pickle.load(f)
        poses, trans = data['poses'][start:end], data['trans'][start:end]
        if len(poses) < args.first_frame+4:
            continue
        joints = forward_kinematics(body, poses, trans, data['betas'])
        prediction = {k: v[args.first_frame-first:] for k, v in predict(model, joints[:, 15]).items()}
        results.append(metrics(prediction['joints'], joints[args.first_frame:, :, :3, 3].numpy(),
                               quaternion(prediction['poses'].reshape(-1, 22, 3)), quaternion(poses[args.first_frame:].reshape(-1, 22, 3))))

    print('{} {}'.format(len(results), 'sequences' if args.full else 'windows'))
    for key in results[0]:
        print('{}: {:.2f}'.format(key, np.mean([r[key] for r in results])))


if __name__ == '__main__':
    main()
