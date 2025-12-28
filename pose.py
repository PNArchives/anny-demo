import torch

def make_default_pose(bone_labels: list[str], batch_size: int = 1) -> dict[str, torch.Tensor]:
    # pose_parameters = roma.Rigid.identity(dim=3, batch_shape=(batch_size, anny_model.bone_count))
    eye = torch.eye(4)[None].expand(batch_size, -1, -1)
    pose_parameters = {
        label: eye.clone()
        for label in bone_labels
    }
    return pose_parameters

def make_crossed_arms_pose(bone_labels: list[str], batch_size: int = 1) -> dict[str, torch.Tensor]:
    import roma
    eye = torch.eye(4)[None].expand(batch_size, -1, -1)
    pose_parameters = {
        label: eye.clone()
        for label in bone_labels
    }

    def rot(axis, deg):
        angle = torch.full((batch_size,), deg)
        return roma.euler_to_rotmat(axis, angle, degrees=True)

    def rigid(R):
        H = roma.Rigid(R, translation=None).to_homogeneous()
        # ★ batch 次元を必ず持たせる
        if H.ndim == 2:
            H = H[None]
        return H

    pose_parameters["upperarm01.L"] = rigid(rot("x", 60.0) @ rot("z", -10.0))
    pose_parameters["lowerarm01.L"] = rigid(rot("x", 60.0) @ rot("z", -45.0) @ rot("y", -90.0))
    pose_parameters["upperarm01.R"] = rigid(rot("x", 60.0) @ rot("z", 10.0))
    pose_parameters["lowerarm01.R"] = rigid(rot("x", 60.0) @ rot("z", 45.0) @ rot("y", 90.0))
    return pose_parameters
