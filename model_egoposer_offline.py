'''
# --------------------------------------------
# offline version of EgoPoser: training on full windows, testing with overlapping windows
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
'''
import numpy as np
import torch
from model_egoposer import ModelEgoPoser
from utils import utils_transform


class ModelEgoPoserOffline(ModelEgoPoser):

    # ----------------------------------------
    # feed L/H data
    # ----------------------------------------
    def feed_data(self, data, last_frame_only=False):
        # the training loss uses all frames of each window
        super().feed_data(data, last_frame_only=False)
        # only given for testing on Nymeria, where the floor is the lowest foot within each window
        self.floor = {k: data[k].squeeze(0).to(self.device) for k in ('valid', 'feet_height', 'floor_height')} if 'floor_height' in data else None

    def window_input(self, sparse, w):
        # input of the window w; the heights are normalized with the floor of this window, as in training
        x = sparse[w]
        if self.floor is not None:
            valid = self.floor['valid'][w]
            num_joints = valid.shape[1]
            height_idx = [12*num_joints + 3*i + 2 for i in range(num_joints)]
            x = x.clone()
            x[:, height_idx] += (self.floor['floor_height'][w] - self.floor['feet_height'][w].min()).unsqueeze(-1) * valid
        return x.unsqueeze(0)

    # ----------------------------------------
    # feed L to net
    # ----------------------------------------
    def net_forward(self):
        output = self.net({'sparse_input':self.sparse, 'fov_l':self.fov_l, 'fov_r':self.fov_r})
        self.E_global_orientation = output['root_orient']    # (B, T, 6)
        self.E_joint_rotation = output['pose_body']          # (B, T, 126)
        self.E_betas = output['betas']
        betas = self.E_betas if self.E_betas is not None else self.GT_betas
        self.E_joint_position = self.fk(body_model=self.bm, global_orientation=self.E_global_orientation, joint_rotation=self.E_joint_rotation, betas=betas)

    # ----------------------------------------
    # update parameters and get loss
    # ----------------------------------------
    def optimize_parameters(self, current_step):
        self.optimizer.zero_grad()
        self.net_forward()

        zero = torch.tensor(0.).to(self.device)
        joint_rotation_loss = self.lossfn(self.E_joint_rotation, self.GT_joint_rotation)
        global_orientation_loss = self.lossfn(self.E_global_orientation, self.GT_global_orientation)
        joint_position_loss = self.lossfn(self.E_joint_position, self.GT_joint_position)
        shape_regularization = self.lossfn(self.E_betas, torch.zeros_like(self.E_betas)) if self.E_betas is not None else zero
        shape_loss = self.lossfn(self.E_betas, self.GT_betas) if self.E_betas is not None and self.GT_betas is not None else zero

        loss =  self.global_orientation_weight * global_orientation_loss \
              + self.joint_rotation_weight * joint_rotation_loss \
              + self.joint_position_weight * joint_position_loss \
              + self.shape_weight * shape_regularization

        loss.backward()
        optimizer_clipgrad = self.opt_train['optimizer_clipgrad'] if self.opt_train['optimizer_clipgrad'] else 0
        if optimizer_clipgrad > 0:
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=optimizer_clipgrad, norm_type=2)
        self.optimizer.step()

        self.log_dict['total_loss'] = loss.item()
        self.log_dict['global_orientation_loss'] = global_orientation_loss.item()
        self.log_dict['joint_rotation_loss'] = joint_rotation_loss.item()
        self.log_dict['joint_position_loss'] = joint_position_loss.item()
        self.log_dict['shape_loss'] = shape_loss.item()

    # ----------------------------------------
    # test / inference
    # ----------------------------------------
    def test(self):         # predicts all frames of the sequence
        self.net.eval()
        sparse = self.sparse.squeeze(0)
        fov_l, fov_r = self.fov_l.squeeze(0), self.fov_r.squeeze(0)
        num_frames, window = sparse.shape[0], self.window_size
        stride = self.opt['datasets']['test'].get('test_stride') or 32

        # windows every `stride` frames, the last one ends at the last frame; a shorter sequence is one shorter window
        if num_frames <= window:
            starts, window = [0], num_frames
            weight = torch.ones(num_frames, device=self.device)
        else:
            starts = list(range(0, num_frames-window+1, stride))
            if starts[-1]+window < num_frames:
                starts.append(num_frames-window)
            # the predictions of overlapping windows are averaged with lower weights near the ends of a window
            ramp = np.minimum(np.arange(1, window+1), np.arange(1, window+1)[::-1])
            weight = torch.from_numpy((np.minimum(window-stride, ramp) / (window-stride)).astype(np.float32)).to(self.device)

        E = torch.zeros((num_frames, 132), device=self.device)
        E_betas = None
        weight_sum = torch.zeros(num_frames, device=self.device)
        with torch.no_grad():
            for i in range(0, len(starts), 64):    # 64 windows at once
                windows = [slice(s, s+window) for s in starts[i:i+64]]
                output = self.net({'sparse_input':torch.cat([self.window_input(sparse, w) for w in windows]),
                                   'fov_l':torch.stack([fov_l[w] for w in windows]),
                                   'fov_r':torch.stack([fov_r[w] for w in windows])})
                for j, w in enumerate(windows):
                    E[w] += torch.cat([output['root_orient'][j], output['pose_body'][j]], dim=-1).float() * weight[:,None]
                    if output['betas'] is not None:
                        E_betas = torch.zeros((num_frames, 16), device=self.device) if E_betas is None else E_betas
                        E_betas[w] += output['betas'][j].float() * weight[:,None]
                    weight_sum[w] += weight
        self.E = E / weight_sum[:,None]

        predicted_angle = utils_transform.sixd2aa(self.E.reshape(-1,6)).reshape(num_frames,-1).float()
        self.predicted_betas = E_betas / weight_sum[:,None] if E_betas is not None else None
        betas = self.predicted_betas
        if betas is None and self.GT_betas is not None:
            betas = self.GT_betas.squeeze(0).float()
        t_head2world = self.head_trans4x4_global.squeeze(0)[:,:3,3]
        joints = self.body_model_joints(self.bm, pose_body=predicted_angle[...,3:66], root_orient=predicted_angle[...,:3], betas=betas)
        self.predicted_translation = t_head2world - joints[:,15]
        self.predicted_position = joints + self.predicted_translation.unsqueeze(1)
        self.predicted_angle = predicted_angle

        self.net.train()

    # ----------------------------------------
    # ground truth of all frames
    # ----------------------------------------
    def current_gt(self):
        window_size, self.window_size = self.window_size, 1
        body_parms = super().current_gt()
        self.window_size = window_size
        return body_parms
