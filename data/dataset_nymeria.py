'''
# --------------------------------------------
# dataloader for Nymeria dataset
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV2024)
# https://github.com/eth-siplab/EgoPoser
# Jiaxi Jiang (https://jiaxi-jiang.com/)
# Sensing, Interaction & Perception Lab,
# Department of Computer Science, ETH Zurich
'''

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from utils import utils_transform


# per-sequence files written by prepare_data_nymeria/, all on the same 30 fps grid (timestamps.csv)
SMPLH_FILE = 'smplh_nymeriaplus.npz'            # GT body: body_pose (T,66), trans (T,3), betas (10,)
FK_FILE = 'wearer_smplh_fk_nymeriaplus.npz'     # head / wrist 6DoF and 22 joint positions from FK of the GT body
DEVICE_FILE = 'wearer_ego.npz'                  # head (Aria glasses) and wrist (wristbands) 6DoF from MPS

INPUT_SOURCES = ['fk', 'device', 'wilor']


def matrot2sixd(rotation):
    # (..., 3, 3) -> (..., 6), same convention as utils_transform.matrot2sixd
    return np.concatenate([rotation[..., :, 0], rotation[..., :, 1]], axis=-1)


def in_fov(points, fov_h, fov_v):
    # points (N, 3) in the head frame (x left, y up, z forward), same as AMASS_Dataset.in_fov
    with np.errstate(divide='ignore', invalid='ignore'):
        in_horizontal = np.arccos(points[:, 2]/np.sqrt(np.square(points[:, 0])+np.square(points[:, 2]))) <= np.deg2rad(fov_h/2)
        in_vertical = np.arccos(points[:, 2]/np.sqrt(np.square(points[:, 1])+np.square(points[:, 2]))) <= np.deg2rad(fov_v/2)
    return in_horizontal & in_vertical


def build_sparse_input(positions, rotations, valid):
    '''
    EgoPoser input for frames [1:T], with the same layout as prepare_data.py for AMASS
    positions (T,J,3), rotations (T,J,3,3), valid (T,J), with J = 3 (head, left hand, right hand) or J = 1 (head)
    returns (T-1, 18*J): [global rotation 6d | rotation velocity 6d | global position | position velocity]
    features of untracked joints are zero, and so are velocities whose previous frame is untracked
    '''
    num_frames = positions.shape[0] - 1
    frame_valid = valid[1:, :, None]
    velocity_valid = (valid[1:] & valid[:-1])[:, :, None]

    rotation_global_6d = np.where(frame_valid, matrot2sixd(rotations[1:]), 0)
    rotation_velocity_6d = np.where(velocity_valid, matrot2sixd(np.matmul(np.swapaxes(rotations[:-1], -1, -2), rotations[1:])), 0)
    position_global = np.where(frame_valid, positions[1:], 0)
    position_velocity = np.where(velocity_valid, positions[1:] - positions[:-1], 0)

    features = [rotation_global_6d, rotation_velocity_6d, position_global, position_velocity]
    return np.concatenate([x.reshape(num_frames, -1) for x in features], axis=-1).astype(np.float32)


class Nymeria_Dataset(Dataset):
    """Nymeria dataset, extracted at 30 fps by prepare_data_nymeria/"""

    def __init__(self, opt):
        self.opt = opt
        self.window_size = opt['window_size']
        self.num_input = opt['num_input']
        self.fov_h = opt['fov_h']
        self.fov_v = opt['fov_v']
        self.batch_size = opt['dataloader_batch_size']
        dataroot_list = opt['dataroot']
        self.offset = opt['offset']
        self.full_hand_visibility = opt['full_hand_visibility']
        self.input_source = opt['input_source']
        self.hand_tracking_file = opt.get('hand_tracking_file') or 'wearer_hands_wilor.npz'

        assert self.input_source in INPUT_SOURCES, 'input_source must be one of {}'.format(INPUT_SOURCES)
        assert self.num_input in [1, 3], 'num_input must be 1 (head) or 3 (head and hands)'
        assert (opt.get('sample_stride') or 1) == 1, 'Nymeria is already extracted at 30 fps, sample_stride must be 1'

        split = None
        if opt.get('split_file'):
            with open(opt['split_file'], 'r') as f:
                split = set(json.load(f)[opt['split']])

        required_files = [SMPLH_FILE, FK_FILE]
        if self.input_source != 'fk':
            required_files.append(DEVICE_FILE)
        if self.input_source == 'wilor' and self.num_input == 3:
            required_files.append(self.hand_tracking_file)

        self.data = []
        skipped = []
        for dataroot in dataroot_list:
            for seq_name in sorted(os.listdir(dataroot)):
                seq_dir = os.path.join(dataroot, seq_name)
                if not os.path.isdir(seq_dir) or (split is not None and seq_name not in split):
                    continue
                if not all(os.path.exists(os.path.join(seq_dir, f)) for f in required_files):
                    skipped.append(seq_name)
                    continue
                self.data.append(self.load_sequence(seq_dir))

        self.num_frames = np.array([seq['sparse'].shape[0] for seq in self.data])
        if self.opt['phase'] == 'train':
            # training windows are drawn from each sequence proportionally to its number of start frames
            num_windows = np.maximum(self.num_frames - self.window_size + 1, 0)
            self.sequence_weights = num_windows / num_windows.sum()

        print('-------------------------------number of {} sequences is {} ({} frames, input source: {})'.format(
            opt['phase'], len(self.data), self.num_frames.sum(), self.input_source))
        if skipped:
            print('skipped {} sequences with missing files: {}'.format(len(skipped), skipped))

    def __len__(self):
        if self.opt['phase'] == 'train':
            # one epoch covers every frame about once
            return max(int(self.num_frames.sum() // self.window_size), self.batch_size)
        return len(self.data)

    def load_sequence(self, seq_dir):

        smplh = np.load(os.path.join(seq_dir, SMPLH_FILE))
        fk = np.load(os.path.join(seq_dir, FK_FILE))
        num_frames = smplh['body_pose'].shape[0]

        # ground truth local joint rotations in 6d, and betas zero-padded to the 16 of the body model
        output_aa = torch.from_numpy(smplh['body_pose'].astype(np.float32)).reshape(-1, 3)
        rotation_local_full_gt_list = utils_transform.aa2sixd(output_aa).reshape(num_frames, -1).numpy()
        betas = np.zeros(16, dtype=np.float32)
        betas[:smplh['betas'].shape[0]] = smplh['betas']

        # tracked head and hands; untracked hand frames are flagged by an optional '<hand>_valid' field
        tracker = fk if self.input_source == 'fk' else np.load(os.path.join(seq_dir, DEVICE_FILE))
        positions = [tracker['wearer_head_pos']]
        rotations = [tracker['wearer_head_R']]
        valid = [np.ones(num_frames, dtype=bool)]      # the head is always tracked
        if self.num_input == 3:
            if self.input_source == 'wilor':
                hand_tracker, hand_names = np.load(os.path.join(seq_dir, self.hand_tracking_file)), ['lwrist', 'rwrist']
            else:
                hand_tracker, hand_names = tracker, ['wearer_lwrist', 'wearer_rwrist']
            for name in hand_names:
                positions.append(hand_tracker[name+'_pos'])
                rotations.append(hand_tracker[name+'_R'])
                valid.append(hand_tracker[name+'_valid'].astype(bool) if name+'_valid' in hand_tracker.files else np.ones(num_frames, dtype=bool))

        assert all(x.shape[0] == num_frames for x in positions + rotations + valid), '{}: inconsistent number of frames'.format(seq_dir)
        positions = np.stack(positions, axis=1).astype(np.float32)     # (T, J, 3)
        rotations = np.stack(rotations, axis=1).astype(np.float32)     # (T, J, 3, 3)
        valid = np.stack(valid, axis=1)                                 # (T, J)

        hmd_position_global_full_gt_list = build_sparse_input(positions, rotations, valid)

        # hand visibility for input masking: tracking availability, optionally limited to a simulated headset field of view
        if self.num_input == 3:
            fov_l, fov_r = valid[1:, 1], valid[1:, 2]
            if self.input_source != 'wilor' and not self.full_hand_visibility:
                # the field of view is simulated in the SMPL-H head frame (x left, y up, z forward) as for AMASS,
                # since the Aria device frame has different axes
                head_pos, head_rot = fk['wearer_head_pos'][1:], fk['wearer_head_R'][1:]
                position_lefthand_head = np.einsum('tji,tj->ti', head_rot, fk['wearer_lwrist_pos'][1:] - head_pos)
                position_righthand_head = np.einsum('tji,tj->ti', head_rot, fk['wearer_rwrist_pos'][1:] - head_pos)
                fov_l = fov_l & in_fov(position_lefthand_head, self.fov_h, self.fov_v)
                fov_r = fov_r & in_fov(position_righthand_head, self.fov_h, self.fov_v)
        else:
            fov_l = fov_r = np.ones(num_frames - 1, dtype=bool)

        # head pose of the input source, used to place the predicted body in the world
        head_global_trans_list = np.tile(np.eye(4, dtype=np.float32), (num_frames - 1, 1, 1))
        head_global_trans_list[:, :3, :3] = rotations[1:, 0]
        head_global_trans_list[:, :3, 3] = positions[1:, 0]

        # height of the lowest foot per frame, for floor normalization
        feet_height = fk['joints_pos'][1:, [10, 11], 2].min(axis=-1).astype(np.float32)

        return {'sparse': hmd_position_global_full_gt_list,
                'poses_gt': rotation_local_full_gt_list[1:],
                'fov_l': fov_l,
                'fov_r': fov_r,
                'valid': valid[1:],
                'head_trans4x4_global': head_global_trans_list,
                'root_trans': smplh['trans'][1:].astype(np.float32),
                'betas': betas,
                'feet_height': feet_height,
                'filename': os.path.join(seq_dir, SMPLH_FILE)
                }

    def normalize_floor(self, sparse, valid, floor_height):
        # heights of the tracked joints relative to the floor, i.e. the lowest foot within the window
        num_joints = valid.shape[1]
        height_idx = 12*num_joints + 3*np.arange(num_joints) + 2
        sparse = sparse.copy()
        sparse[:, height_idx] -= floor_height * valid
        return sparse

    def __getitem__(self, idx):

        if self.opt['phase'] == 'train':

            seq = self.data[np.random.choice(len(self.data), p=self.sequence_weights)]
            frame = np.random.randint(seq['sparse'].shape[0] - self.window_size + 1)
            window = slice(frame, frame + self.window_size)

            input_hmd = self.normalize_floor(seq['sparse'][window], seq['valid'][window], seq['feet_height'][window].min())

            return {'sparse': torch.from_numpy(input_hmd),
                    'poses_gt': torch.from_numpy(seq['poses_gt'][window]),
                    'betas_gt': torch.from_numpy(np.repeat(seq['betas'][np.newaxis], repeats=self.window_size, axis=0)),
                    'fov_l': torch.from_numpy(seq['fov_l'][window]),
                    'fov_r': torch.from_numpy(seq['fov_r'][window]),
                    'head_trans4x4_global': torch.from_numpy(seq['head_trans4x4_global'][[frame + self.window_size - 1]]),
                    'root_trans': torch.from_numpy(seq['root_trans'][[frame + self.window_size - 1]]),
                    'offset': self.offset,
                    'filename': seq['filename']
                    }

        else:

            seq = self.data[idx]
            num_frames = seq['sparse'].shape[0]

            # floor normalization on consecutive windows, as in training
            input_hmd = seq['sparse'].copy()
            floor_height = np.zeros(num_frames, dtype=np.float32)
            for frame in range(0, num_frames, self.window_size):
                window = slice(frame, frame + self.window_size)
                floor_height[window] = seq['feet_height'][window].min()
                input_hmd[window] = self.normalize_floor(input_hmd[window], seq['valid'][window], floor_height[frame])

            # horizontal offset of the tracked joints (see AMASS_Dataset)
            head_global_trans_list = seq['head_trans4x4_global'].copy()
            if self.offset:
                num_joints = seq['valid'].shape[1]
                for joint in range(num_joints):
                    input_hmd[:, 12*num_joints+3*joint:12*num_joints+3*joint+2] += self.offset * seq['valid'][:, [joint]]
                head_global_trans_list[:, :2, -1] += self.offset

            return {'sparse': torch.from_numpy(input_hmd),
                    'poses_gt': torch.from_numpy(seq['poses_gt']),
                    'betas_gt': torch.from_numpy(np.repeat(seq['betas'][np.newaxis], repeats=num_frames, axis=0)),
                    'fov_l': torch.from_numpy(seq['fov_l']),
                    'fov_r': torch.from_numpy(seq['fov_r']),
                    'head_trans4x4_global': torch.from_numpy(head_global_trans_list),
                    'root_trans': torch.from_numpy(seq['root_trans']),
                    'valid': torch.from_numpy(seq['valid']),
                    'feet_height': torch.from_numpy(seq['feet_height']),
                    'floor_height': torch.from_numpy(floor_height),    # already subtracted from the input heights
                    'offset': self.offset,
                    'filename': seq['filename']
                    }
