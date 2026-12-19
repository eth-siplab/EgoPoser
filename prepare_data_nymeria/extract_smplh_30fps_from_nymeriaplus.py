'''
# --------------------------------------------
# data preprocessing for Nymeria dataset, step 1: 30 fps SMPL-H ground truth from NymeriaPlus
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
# Jiaxi Jiang (https://jiaxi-jiang.com/)
# Sensing, Interaction & Perception Lab,
# Department of Computer Science, ETH Zurich
'''

"""
Reads the NymeriaPlus SMPL annotation <nymeria_root>/<seq>/body/xdata_smpl_neutral.npz (~244 Hz) and writes
to <out_root>/<split>/<seq>/:
    smplh_nymeriaplus.npz   t_ns (T,), trans (T,3), body_pose (T,66) = root + 21 body joints (axis-angle), betas (10,), gender
    meta.json               the 30 fps frame grid (t_start_ns, dt_ns, n_frames) that all per-sequence files follow
    timestamps.csv          frame_idx, t_ns of the grid

An existing meta.json is reused, so re-running keeps the grid of previously extracted files.

Usage (from the repository root):
    python prepare_data_nymeria/extract_smplh_30fps_from_nymeriaplus.py --nymeria_root /path/to/nymeria
"""

import argparse
import json
import os
import numpy as np

FPS = 30
DT_NS = int(1e9 / FPS)


def make_frame_grid(seq_name, nymeria_root, out_dir, smpl_t_ns):
    # first 30 fps tick within the NymeriaPlus timespan
    t_start_ns = ((int(smpl_t_ns[0]) + DT_NS - 1) // DT_NS) * DT_NS
    num_frames = int((int(smpl_t_ns[-1]) - t_start_ns) // DT_NS)

    subject_name = '_'.join(seq_name.split('_')[2:4])
    subject_gender = 'unknown'
    metadata_file = os.path.join(nymeria_root, seq_name, 'metadata.json')
    if os.path.isfile(metadata_file):
        with open(metadata_file) as f:
            metadata = json.load(f)
        subject_name = metadata.get('fake_name', subject_name)
        subject_gender = str(metadata.get('participant_gender', subject_gender)).lower()

    meta = {'seq_name': seq_name,
            'subject_name': subject_name,
            'subject_gender_metadata': subject_gender,
            't_start_ns': t_start_ns,
            'dt_ns': DT_NS,
            'n_frames': num_frames,
            'gender': 'neutral',
            'format_version': 1}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    t_ns = t_start_ns + np.arange(num_frames, dtype=np.int64) * DT_NS
    with open(os.path.join(out_dir, 'timestamps.csv'), 'w') as f:
        f.write('frame_idx,t_ns\n' + ''.join('{},{}\n'.format(i, t) for i, t in enumerate(t_ns)))
    return meta


def extract_sequence(seq_name, nymeria_root, out_dir, force=False):
    out_file = os.path.join(out_dir, 'smplh_nymeriaplus.npz')
    if os.path.exists(out_file) and not force:
        return 'exists'
    smpl_file = os.path.join(nymeria_root, seq_name, 'body', 'xdata_smpl_neutral.npz')
    if not os.path.isfile(smpl_file):
        return 'no NymeriaPlus body'    # a few sequences only have a placeholder
    os.makedirs(out_dir, exist_ok=True)

    smpl = np.load(smpl_file)
    smpl_t_ns = smpl['timestamps'].astype(np.int64) * 1000     # microseconds -> nanoseconds

    meta_file = os.path.join(out_dir, 'meta.json')
    if os.path.exists(meta_file):
        with open(meta_file) as f:
            meta = json.load(f)
        assert meta['dt_ns'] == DT_NS, '{}: unexpected frame period in meta.json'.format(seq_name)
    else:
        meta = make_frame_grid(seq_name, nymeria_root, out_dir, smpl_t_ns)
    t_ns = meta['t_start_ns'] + np.arange(meta['n_frames'], dtype=np.int64) * DT_NS

    # nearest NymeriaPlus frame for every 30 fps frame (at most ~2 ms apart)
    idx = np.clip(np.searchsorted(smpl_t_ns, t_ns), 0, len(smpl_t_ns) - 1)
    prev_idx = np.clip(idx - 1, 0, len(smpl_t_ns) - 1)
    idx = np.where(np.abs(smpl_t_ns[prev_idx] - t_ns) < np.abs(smpl_t_ns[idx] - t_ns), prev_idx, idx)

    # SMPL body pose (23 joints) -> SMPL-H body pose (21 joints): drop the SMPL hand joints, which SMPL-H models separately
    body_pose = np.concatenate([smpl['global_orient'][idx], smpl['body_pose'][idx, :63]], axis=1).astype(np.float32)
    trans = smpl['transl'][idx].astype(np.float32)
    betas = np.median(smpl['betas'], axis=0).astype(np.float32)    # NymeriaPlus provides per-frame betas

    np.savez_compressed(out_file, t_ns=t_ns, trans=trans, body_pose=body_pose, betas=betas, gender=np.array('neutral'))
    return 'ok'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nymeria_root', type=str, required=True, help='raw Nymeria download, <nymeria_root>/<seq>/body/xdata_smpl_neutral.npz')
    parser.add_argument('--out_root', type=str, default='dataset/nymeria_extracted')
    parser.add_argument('--split_file', type=str, default='data_split/nymeria/egoexo_nymeria_split.json')
    parser.add_argument('--split', type=str, nargs='+', default=['train', 'test'])
    parser.add_argument('--seqs', type=str, nargs='+', default=None, help='only process these sequences')
    parser.add_argument('--force', action='store_true', help='overwrite existing outputs')
    args = parser.parse_args()

    with open(args.split_file) as f:
        split_seqs = json.load(f)

    for split in args.split:
        seqs = [s for s in split_seqs[split] if args.seqs is None or s in args.seqs]
        for idx, seq_name in enumerate(seqs):
            status = extract_sequence(seq_name, args.nymeria_root, os.path.join(args.out_root, split, seq_name), args.force)
            print('[{}/{}] {}/{}: {}'.format(idx + 1, len(seqs), split, seq_name, status), flush=True)


if __name__ == '__main__':
    main()
