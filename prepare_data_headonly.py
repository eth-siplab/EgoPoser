'''
# --------------------------------------------
# data preprocessing of AMASS for head-only pose estimation at 30 FPS
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
'''
# Usage: python prepare_data_headonly.py --amass_root /path/to/amass
#
# For each sequence: convert the body shape to the neutral SMPL+H model, keep the middle 80%, move the floor to z = 0,
# downsample to 30 FPS, and store the sequence and its mirrored copy. The floor detection follows HuMoR (ICCV 2021).

import argparse
import glob
import os
import pickle
from multiprocessing import Pool
import numpy as np
import torch
from sklearn.cluster import DBSCAN
from human_body_prior.body_model.lbs import batch_rodrigues, batch_rigid_transform
from utils import utils_transform
from utils.utils_headonly import head_only_input

SUBSETS = {'train': ['ACCAD', 'BMLhandball', 'BMLmovi', 'BioMotionLab_NTroje', 'CMU', 'DFaust_67', 'DanceDB', 'EKUT', 'Eyes_Japan_Dataset',
                     'HumanEva', 'KIT', 'MPI_HDM05', 'MPI_Limits', 'MPI_mosh', 'SFU', 'TCD_handMocap', 'TotalCapture'],
           'test': ['Transitions_mocap', 'SSM_synced']}
FPS = 30
MIRROR = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20]    # left <-> right joints


def load_body_models(smpl_path, genders=('male', 'female')):
    """rest joints of the neutral model, and the linear maps from the male and female to the neutral shape parameters"""
    load = lambda g: np.load(os.path.join(smpl_path, 'body_models/smplh', g, 'model.npz'), allow_pickle=True)
    neutral = load('neutral')
    template, shapedirs, regressor = neutral['v_template'], neutral['shapedirs'][..., :16], neutral['J_regressor'][:22]
    body = {'joints': regressor @ template,                                        # (22, 3)
            'joints_shapedirs': np.einsum('jv,vcb->jcb', regressor, shapedirs),    # (22, 3, 16)
            'parents': torch.tensor(neutral['kintree_table'][0, :22].astype(np.int64)),
            'to_neutral': {}}
    if genders:
        inverse = np.linalg.pinv(shapedirs.reshape(-1, 16))
        for g in genders:
            model = load(g)
            body['to_neutral'][g] = (inverse @ model['shapedirs'][..., :16].reshape(-1, 16), inverse @ (model['v_template']-template).reshape(-1))
    return body


def forward_kinematics(body, poses, trans, betas):
    """poses (T, 66), trans (T, 3), betas (16,) -> global joint transforms (T, 22, 4, 4)"""
    T = len(poses)
    rest = torch.tensor(body['joints'] + body['joints_shapedirs'] @ betas, dtype=torch.float32).expand(T, -1, -1)
    rotations = batch_rodrigues(torch.tensor(poses, dtype=torch.float32).reshape(-1, 3)).reshape(T, 22, 3, 3)
    positions, _ = batch_rigid_transform(rotations, rest, body['parents'])
    global_rotations = [rotations[:, 0]]
    for j in range(1, 22):
        global_rotations.append(global_rotations[body['parents'][j]] @ rotations[:, j])
    transforms = torch.eye(4).repeat(T, 22, 1, 1)
    transforms[..., :3, :3] = torch.stack(global_rotations, dim=1)
    transforms[..., :3, 3] = positions + torch.tensor(trans, dtype=torch.float32)[:, None]
    return transforms


def floor_height(joints):
    """lowest cluster of the heights of static toes, minus 1 cm because the toe joint is inside the foot"""
    heights = []
    for toe in [10, 11]:
        speed = np.linalg.norm(np.diff(joints[:, toe], axis=0), axis=1)
        heights.append(joints[np.append(speed, speed[-1]) < 0.005, toe, 2])
    heights = np.concatenate(heights)
    if len(heights) == 0:
        return 0.
    labels = DBSCAN(eps=0.005, min_samples=3).fit(heights.reshape(-1, 1)).labels_
    return min(np.median(heights[labels == label]) for label in np.unique(labels)) - 0.01


def mirror(body, poses, trans, betas):
    poses = poses.reshape(-1, 22, 3)[:, MIRROR] * np.array([1, -1, -1])
    pelvis = body['joints'][0] + body['joints_shapedirs'][0] @ betas
    return poses.reshape(-1, 66), (trans+pelvis)*np.array([-1, 1, 1]) - pelvis


def process(args):
    file, out = args
    data = np.load(file, allow_pickle=True)
    if 'mocap_framerate' not in data:
        return 0
    fps = float(data['mocap_framerate'])
    # wrong frame rates in AMASS
    if 'BMLhandball' in file:
        fps = 240.
    if '20160930_50032' in file or '20161014_50033' in file:
        fps = 59.
    gender = np.array(data['gender'], ndmin=1)[0]
    gender = gender.decode() if isinstance(gender, bytes) else str(gender)
    betas = data['betas'][:16]
    if gender != 'neutral':
        A, b = BODY['to_neutral'][gender]
        betas = A @ betas + b

    num_frames = len(data['trans'])
    middle = slice(int(0.1*num_frames), int(0.9*num_frames))
    poses, trans = data['poses'][middle, :66], data['trans'][middle]
    if len(poses) < fps:    # shorter than one second
        return 0

    for suffix in ['', '_mirrored']:
        if suffix:
            poses, trans = mirror(BODY, poses, trans, betas)
        joints = forward_kinematics(BODY, poses, trans, betas)[..., :3, 3].numpy()
        trans_floor = trans - np.array([0, 0, floor_height(joints)])
        num = len(poses)-2
        idx = 1 + np.linspace(0, num-1, num=int(FPS/fps*num), dtype=int)[1:]
        save(out+suffix+'.pkl', poses[idx], trans_floor[idx], betas)
    return 1


def save(out, poses, trans, betas):
    """same format as prepare_data.py"""
    head = forward_kinematics(BODY, poses, trans, betas)[:, 15].clone()
    rotations = utils_transform.aa2sixd(torch.tensor(poses, dtype=torch.float32).reshape(-1, 3)).reshape(len(poses), -1)
    data = {'poses': poses.astype(np.float32),
            'trans': trans.astype(np.float32),
            'betas': betas.astype(np.float32),
            'framerate': FPS,
            'gender': 'neutral',
            'rotation_local_full_gt_list': rotations[1:].clone(),
            'hmd_position_global_full_gt_list': head_only_input(head),
            'head_global_trans_list': head[1:].clone()}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'wb') as f:
        pickle.dump(data, f)


def init(smpl_path):
    global BODY
    torch.set_num_threads(1)
    BODY = load_body_models(smpl_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--amass_root', required=True)
    parser.add_argument('--smpl_path', default='support_data')
    parser.add_argument('--out_dir', default='dataset/amass_headonly')
    parser.add_argument('--num_workers', type=int, default=8)
    args = parser.parse_args()

    tasks = []
    for phase, subsets in SUBSETS.items():
        for subset in subsets:
            files = sorted(glob.glob(os.path.join(args.amass_root, subset, '**', '*_poses.npz'), recursive=True))
            if subset == 'BioMotionLab_NTroje':    # walking on a treadmill
                files = [f for f in files if 'treadmill' not in f and 'normal_' not in f]
            if subset == 'MPI_HDM05':
                files = [f for f in files if 'dg/HDM_dg_07-01' not in f]
            print('{} {}: {} sequences'.format(phase, subset, len(files)))
            tasks += [(f, os.path.join(args.out_dir, phase, os.path.relpath(f, args.amass_root)[:-4])) for f in files]

    with Pool(args.num_workers, initializer=init, initargs=(args.smpl_path,)) as pool:
        done = 0
        for i, n in enumerate(pool.imap_unordered(process, tasks, chunksize=4)):
            done += n
            if (i+1) % 500 == 0:
                print('[{}/{}]'.format(i+1, len(tasks)), flush=True)
    print('{} sequences and their mirrored copies saved, {} skipped'.format(done, len(tasks)-done))


if __name__ == '__main__':
    main()
