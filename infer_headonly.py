'''
# --------------------------------------------
# full-body poses from your own head trajectory
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
'''
# Usage: python infer_headonly.py --head_poses head.npy --output body.npz
#
# See the README for the coordinate system of the head poses.

import argparse
import numpy as np
from utils.utils_headonly import load_model, predict, first_predicted_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', default='options/train_egoposer_headonly_offline.yaml')
    parser.add_argument('--checkpoint', default='model_zoo/egoposer_headonly_offline.pth')
    parser.add_argument('--head_poses', required=True, help='npy file with the poses (T, 4, 4) of the SMPL head joint at 30 FPS')
    parser.add_argument('--output', required=True, help='npz file for the SMPL+H parameters and the joint positions')
    args = parser.parse_args()

    head = np.load(args.head_poses)
    assert head.ndim == 3 and head.shape[1:] == (4, 4), 'expected head poses of shape (T, 4, 4)'
    model = load_model(args.opt, args.checkpoint)
    body = predict(model, head)
    frames = np.arange(first_predicted_frame(model), len(head))
    np.savez(args.output, frames=frames, **body)
    print('{} frames saved to {}'.format(len(frames), args.output))


if __name__ == '__main__':
    main()
