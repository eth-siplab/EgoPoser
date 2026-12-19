import torch
from utils import utils_transform


def head_only_input(head):
    """Input features of prepare_data.py from head poses only. head: (T, 4, 4) -> (T-1, 54), for the frames 1..T-1.

    The features of both hands are filled with the head pose, and both hands are marked as out of view. No hand
    information enters the network.
    """
    num_frames = head.shape[0]
    head = torch.as_tensor(head, dtype=torch.float32)
    R = head[:, None, :3, :3].repeat(1, 3, 1, 1)    # head, left hand, right hand
    p = head[:, None, :3, 3].repeat(1, 3, 1)
    rotation = utils_transform.matrot2sixd(R[1:].reshape(-1, 3, 3)).reshape(num_frames-1, -1)
    rotation_velocity = utils_transform.matrot2sixd(torch.matmul(torch.inverse(R[:-1]), R[1:]).reshape(-1, 3, 3)).reshape(num_frames-1, -1)
    position = p[1:].reshape(num_frames-1, -1)
    position_velocity = (p[1:]-p[:-1]).reshape(num_frames-1, -1)
    return torch.cat([rotation, rotation_velocity, position, position_velocity], dim=-1)


def load_model(opt_path, checkpoint):
    from models.select_model import define_Model
    from utils import utils_option as option
    opt = option.parse(opt_path, is_train=True)
    opt['path']['pretrained'] = checkpoint
    if not torch.cuda.is_available():
        opt['gpu_ids'] = None
    model = define_Model(option.dict_to_nonedict(opt))
    model.load(test=True)
    return model


def first_predicted_frame(model):
    # the offline model predicts the frames 1..T-1, the online model needs a full window before its first prediction
    return 1 if model.opt['model'] == 'egoposer_offline' else model.window_size


def predict(model, head):
    """Run a head-only model on the head poses (T, 4, 4) of one sequence at 30 FPS.

    Returns numpy arrays for the N frames first_predicted_frame(model)..T-1: poses (N, 66), trans (N, 3), joints (N, 22, 3), and
    betas (N, 16) if the model estimates the body shape.
    """
    T = head.shape[0]
    assert T > first_predicted_frame(model)+1, 'the sequence is too short'
    head = torch.as_tensor(head, dtype=torch.float32)
    model.feed_data({'sparse': head_only_input(head)[None],
                     'head_trans4x4_global': head[None, 1:],
                     'poses_gt': torch.tensor([1,0,0,0,1,0], dtype=torch.float32).repeat(T-1, 22)[None],    # not used
                     'root_trans': torch.zeros(1, T-1, 3),                                                  # not used
                     'offset': torch.tensor(0.),
                     'fov_l': torch.zeros(1, T-1, dtype=torch.bool),
                     'fov_r': torch.zeros(1, T-1, dtype=torch.bool)})
    model.test()
    prediction = model.current_prediction()
    out = {'poses': torch.cat([prediction['root_orient'], prediction['pose_body']], dim=1), 'trans': prediction['trans'], 'joints': prediction['position']}
    if 'betas' in prediction:
        out['betas'] = prediction['betas']
    return {k: v.cpu().numpy() for k, v in out.items()}
