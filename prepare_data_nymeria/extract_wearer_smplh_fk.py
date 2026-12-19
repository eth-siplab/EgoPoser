'''
# --------------------------------------------
# data preprocessing for Nymeria dataset, step 2: head and wrist poses by forward kinematics of the SMPL-H ground truth
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
# Jiaxi Jiang (https://jiaxi-jiang.com/)
# Sensing, Interaction & Perception Lab,
# Department of Computer Science, ETH Zurich
'''

"""
Reads <out_root>/<split>/<seq>/smplh_nymeriaplus.npz (step 1) and writes <out_root>/<split>/<seq>/wearer_smplh_fk_nymeriaplus.npz:
    wearer_head_pos (T,3), wearer_head_R (T,3,3)        SMPL-H joint 15, world frame
    wearer_lwrist_pos (T,3), wearer_lwrist_R (T,3,3)    SMPL-H joint 20
    wearer_rwrist_pos (T,3), wearer_rwrist_R (T,3,3)    SMPL-H joint 21
    joints_pos (T,22,3), joints_R (T,22,3,3)            all body joints (the feet are used for floor normalization)

They are used for the floor height and for the labels of the own-hand classifier (step 5). The field names are the same as in wearer_ego.npz (step 3).

Usage (from the repository root):
    python prepare_data_nymeria/extract_wearer_smplh_fk.py
"""

import argparse
import os
import numpy as np
import torch
from human_body_prior.body_model.body_model import BodyModel
from human_body_prior.tools.rotation_tools import aa2matrot, local2global_pose


def fk_sequence(seq_dir, body_model, device, batch_size):
    smplh = np.load(os.path.join(seq_dir, 'smplh_nymeriaplus.npz'))
    body_pose = torch.from_numpy(smplh['body_pose']).float().to(device)     # (T, 66)
    trans = torch.from_numpy(smplh['trans']).float().to(device)             # (T, 3)
    betas = torch.from_numpy(smplh['betas']).float().to(device)             # (10,)
    kintree = body_model.kintree_table[0].long()[:22]

    joints_pos, joints_R = [], []
    for start in range(0, body_pose.shape[0], batch_size):
        pose = body_pose[start:start + batch_size]
        num_frames = pose.shape[0]
        body = body_model(root_orient=pose[:, :3], pose_body=pose[:, 3:66], trans=trans[start:start + batch_size],
                          betas=betas.unsqueeze(0).expand(num_frames, -1))
        rotation_local_matrot = aa2matrot(pose.reshape(-1, 3)).reshape(num_frames, 22, 9)
        joints_pos.append(body.Jtr[:, :22].cpu())
        joints_R.append(local2global_pose(rotation_local_matrot, kintree).cpu())
    joints_pos = torch.cat(joints_pos).numpy().astype(np.float32)
    joints_R = torch.cat(joints_R).numpy().astype(np.float32)

    return {'wearer_head_pos': joints_pos[:, 15], 'wearer_head_R': joints_R[:, 15],
            'wearer_lwrist_pos': joints_pos[:, 20], 'wearer_lwrist_R': joints_R[:, 20],
            'wearer_rwrist_pos': joints_pos[:, 21], 'wearer_rwrist_R': joints_R[:, 21],
            'joints_pos': joints_pos, 'joints_R': joints_R}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_root', type=str, default='dataset/nymeria_extracted')
    parser.add_argument('--split', type=str, nargs='+', default=['train', 'test'])
    parser.add_argument('--seqs', type=str, nargs='+', default=None, help='only process these sequences')
    parser.add_argument('--body_model', type=str, default='support_data/body_models/smplh/neutral/model.npz')
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--force', action='store_true', help='overwrite existing outputs')
    args = parser.parse_args()

    body_model = BodyModel(bm_fname=args.body_model, num_betas=10).to(args.device)

    for split in args.split:
        split_dir = os.path.join(args.out_root, split)
        seqs = [s for s in sorted(os.listdir(split_dir)) if args.seqs is None or s in args.seqs]
        for idx, seq_name in enumerate(seqs):
            seq_dir = os.path.join(split_dir, seq_name)
            out_file = os.path.join(seq_dir, 'wearer_smplh_fk_nymeriaplus.npz')
            if not os.path.exists(os.path.join(seq_dir, 'smplh_nymeriaplus.npz')):
                status = 'no smplh_nymeriaplus.npz'
            elif os.path.exists(out_file) and not args.force:
                status = 'exists'
            else:
                with torch.no_grad():
                    np.savez_compressed(out_file, **fk_sequence(seq_dir, body_model, args.device, args.batch_size))
                status = 'ok'
            print('[{}/{}] {}/{}: {}'.format(idx + 1, len(seqs), split, seq_name, status), flush=True)


if __name__ == '__main__':
    main()
