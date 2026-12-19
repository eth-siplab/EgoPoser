'''
# --------------------------------------------
# offline network of EgoPoser
# --------------------------------------------
# EgoPoser: Robust Real-Time Egocentric Pose Estimation from Sparse and Intermittent Observations Everywhere (ECCV 2024)
# https://github.com/eth-siplab/EgoPoser
'''
import math
import torch
import torch.nn as nn
from networks.egoposer import AvatarNet as EgoPoserNet


class AvatarNet(nn.Module):
    """
    Differences from networks/egoposer.py (online):
        1. The network sees the past and the future: it predicts the poses of all frames of the window at once.
        2. The transformer reads every frame of the window, without SlowFast fusion, with a sinusoidal positional encoding.
    The input features, the global motion decomposition and the field-of-view masking are the same.
    """
    def __init__(self, input_dim, num_layer, embed_dim, nhead, window_size, spatial_normalization=True, shape_estimation=False, mask_hand_deltas=False):
        super(AvatarNet, self).__init__()
        self.spatial_normalization = spatial_normalization
        self.mask_hand_deltas = mask_hand_deltas    # also mask the temporal normalization features of untracked hands
        self.linear_embedding = nn.Linear(input_dim, embed_dim)

        pos_encoding = torch.zeros(window_size, embed_dim)
        pos = torch.arange(0, window_size, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / embed_dim))
        pos_encoding[:, 0::2] = torch.sin(pos * div)
        pos_encoding[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pos_encoding', pos_encoding)

        encoder_layer = nn.TransformerEncoderLayer(embed_dim, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layer)

        self.global_orientation_decoder = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 6))
        self.joint_rotation_decoder = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 126))
        self.shape_decoder = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 16)) if shape_estimation else None

    input_masking = EgoPoserNet.input_masking

    def forward(self, x):
        input_tensor = x['sparse_input'].clone()    # (B, T, 54)

        # spatial normalization
        if self.spatial_normalization:
            head_horizontal_trans = input_tensor[..., 36:38].clone()
            input_tensor[..., 36:38] -= head_horizontal_trans
            input_tensor[..., 39:41] -= head_horizontal_trans
            input_tensor[..., 42:44] -= head_horizontal_trans

        # temporal normalization
        delta = [input_tensor[..., i:i+2] - input_tensor[..., [0], i:i+2] for i in (36, 39, 42)]
        if self.mask_hand_deltas:
            # hand deltas are relative to the first frame of the window, so they are only valid if the hand is tracked in both frames
            for i, fov in ((1, x['fov_l']), (2, x['fov_r'])):
                delta[i] = delta[i].masked_fill(~(fov & fov[:, [0]]).unsqueeze(-1).to(delta[i].device), 0)
        input_tensor = torch.cat([input_tensor, *delta], dim=-1)    # (B, T, 60)

        input_tensor = self.input_masking(input_tensor, x['fov_l'], x['fov_r'])

        h = self.linear_embedding(input_tensor)
        h = h + self.pos_encoding[:h.shape[1]].unsqueeze(0)
        h = self.transformer_encoder(h.permute(1, 0, 2)).permute(1, 0, 2)

        return {'root_orient': self.global_orientation_decoder(h),    # (B, T, 6)
                'pose_body': self.joint_rotation_decoder(h),          # (B, T, 126)
                'betas': self.shape_decoder(h) if self.shape_decoder is not None else None}
