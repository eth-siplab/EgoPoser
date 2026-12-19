'''
# --------------------------------------------
# data preprocessing for Nymeria dataset, step 3: head and wrist poses of the wearer's devices
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
# Jiaxi Jiang (https://jiaxi-jiang.com/)
# Sensing, Interaction & Perception Lab,
# Department of Computer Science, ETH Zurich
'''

"""
Samples the MPS closed-loop trajectories of the Aria glasses (recording_head) and the two wristbands
(recording_lwrist, recording_rwrist) on the 30 fps grid of <out_root>/<split>/<seq>/timestamps.csv (step 1)
and writes <out_root>/<split>/<seq>/wearer_ego.npz:
    wearer_head_pos (T,3), wearer_head_R (T,3,3), wearer_head_valid (T,)            T_world_device of the glasses
    wearer_lwrist_pos (T,3), wearer_lwrist_R (T,3,3), wearer_lwrist_valid (T,)      T_world_device of the left wristband
    wearer_rwrist_pos (T,3), wearer_rwrist_R (T,3,3), wearer_rwrist_valid (T,)      T_world_device of the right wristband
Each frame holds the closest MPS pose; frames without a pose within half a frame (tracking gaps) are marked
invalid, and untracked wrists are masked by the dataloader. All devices share the world frame of the SMPL-H ground truth.

The head pose is the input of EgoPoser.
Requires projectaria_tools and the Nymeria SDK (https://github.com/facebookresearch/nymeria_dataset).

Usage (from the repository root):
    python prepare_data_nymeria/extract_wearer_ego.py --nymeria_root /path/to/nymeria
"""

import argparse
import os
from pathlib import Path
import numpy as np
from projectaria_tools.core.sensor_data import TimeDomain
from nymeria.recording_data_provider import create_recording_data_provider

DEVICES = {'head': 'recording_head', 'lwrist': 'recording_lwrist', 'rwrist': 'recording_rwrist'}
MAX_TIME_DIFF_NS = 1e9 / 60     # half a frame at 30 fps


def sample_device_poses(recording, t_ns):
    num_frames = len(t_ns)
    position = np.zeros((num_frames, 3), dtype=np.float32)
    rotation = np.tile(np.eye(3, dtype=np.float32), (num_frames, 1, 1))
    valid = np.zeros(num_frames, dtype=bool)
    if recording is None or not recording.has_pose:
        return position, rotation, valid
    for i, t in enumerate(t_ns):
        try:
            pose, time_diff_ns = recording.get_pose(int(t), TimeDomain.TIME_CODE)
        except AttributeError:      # the SDK fails on an empty pose query
            continue
        transform_world_device = pose.transform_world_device.to_matrix()
        position[i] = transform_world_device[:3, 3]
        rotation[i] = transform_world_device[:3, :3]
        valid[i] = abs(time_diff_ns) <= MAX_TIME_DIFF_NS
    return position, rotation, valid


def extract_sequence(seq_name, nymeria_root, seq_dir, force=False):
    out_file = os.path.join(seq_dir, 'wearer_ego.npz')
    if os.path.exists(out_file) and not force:
        return 'exists'
    timestamps_file = os.path.join(seq_dir, 'timestamps.csv')
    if not os.path.exists(timestamps_file):
        return 'no timestamps.csv, run extract_smplh_30fps_from_nymeriaplus.py first'
    t_ns = np.loadtxt(timestamps_file, delimiter=',', skiprows=1, dtype=np.int64)[:, 1]

    data, status = {}, []
    for name, recording_dir in DEVICES.items():
        recording = create_recording_data_provider(Path(nymeria_root) / seq_name / recording_dir)
        position, rotation, valid = sample_device_poses(recording, t_ns)
        data['wearer_{}_pos'.format(name)] = position
        data['wearer_{}_R'.format(name)] = rotation
        data['wearer_{}_valid'.format(name)] = valid
        status.append('{} {:.1f}%'.format(name, 100 * valid.mean()))

    np.savez_compressed(out_file, **data)
    return 'ok, valid poses: ' + ', '.join(status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nymeria_root', type=str, required=True, help='raw Nymeria download, <nymeria_root>/<seq>/recording_{head,lwrist,rwrist}')
    parser.add_argument('--out_root', type=str, default='dataset/nymeria_extracted')
    parser.add_argument('--split', type=str, nargs='+', default=['train', 'test'])
    parser.add_argument('--seqs', type=str, nargs='+', default=None, help='only process these sequences')
    parser.add_argument('--force', action='store_true', help='overwrite existing outputs')
    args = parser.parse_args()

    for split in args.split:
        split_dir = os.path.join(args.out_root, split)
        seqs = [s for s in sorted(os.listdir(split_dir)) if args.seqs is None or s in args.seqs]
        for idx, seq_name in enumerate(seqs):
            status = extract_sequence(seq_name, args.nymeria_root, os.path.join(split_dir, seq_name), args.force)
            print('[{}/{}] {}/{}: {}'.format(idx + 1, len(seqs), split, seq_name, status), flush=True)


if __name__ == '__main__':
    main()
