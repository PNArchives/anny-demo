import torch
import roma # A PyTorch library useful to deal with space transformations.
import anny # The main library for the Anny model.

from demo import export_3d_model, print_phenotype_parameters

def main():
    anny_model = anny.create_fullbody_model(
        all_phenotypes=True, local_changes=True, remove_unattached_vertices=True
    )
    dtype = torch.float32
    device = torch.device('cpu')
    anny_model = anny_model.to(device=device, dtype=dtype)
    print("========== ========== ==========\n")

    from phenotype import make_default_phenotype, BodyMeasurement
    from pose import make_default_pose, make_crossed_arms_pose

    # batch_size = 2
    # pose_parameters = make_default_pose(
    #     anny_model.bone_labels,
    #     batch_size=batch_size
    # )
    # # 例:
    # # pose_parameters["upperarm01.L"][0] = default
    # # pose_parameters["upperarm01.L"][1] = crossed
    # pose_crossed = make_crossed_arms_pose(
    #     anny_model.bone_labels,
    #     batch_size=1
    # )
    # for label, mat in pose_crossed.items():
    #     # mat.shape == (1, 4, 4)
    #     pose_parameters[label][1] = mat[0]

    batch_size = 1
    pose_parameters = make_default_pose(anny_model.bone_labels, batch_size)
    # phenotype_kwargs = make_default_phenotype(dtype, device, anny_model.phenotype_labels, batch_size)
    body = BodyMeasurement(
        sex="male",
        age=25,
        height_cm=172.0,
        weight_kg=68.0,

        inseam_cm=78.0,          # 脚長比率 ≈ 0.45
        arm_length_cm=60.0,      # 肩〜手首

        top_bust_circ_cm=92.0,   # 胸囲
        under_bust_circ_cm=86.0, # 胸郭
        waist_circ_cm=78.0,      # ウエスト
        hip_circ_cm=94.0,        # ヒップ

        upper_arm_circ_cm=30.0,  # 上腕（力を抜いた状態）
        thigh_circ_cm=54.0,      # 太もも
        calf_circ_cm=36.0,       # ふくらはぎ

        muscle_level="normal",
        body_fat_level="average",
    )
    # phenotype_kwargs = body.make_phenotype(dtype, device, anny_model.phenotype_labels, batch_size)
    phenotype_kwargs = body.estimate_phenotype_test(dtype, device, anny_model.phenotype_labels, batch_size)
    output = anny_model(pose_parameters=pose_parameters, phenotype_kwargs=phenotype_kwargs)

    import trimesh
    import numpy as np
    offset = 0
    spacing = 0.3
    up_axis = 2    # Y軸が高さ（Z-upなら 2 に）
    scene = trimesh.Scene()
    for i in range(batch_size):
        # Create a mesh for each body in the batch.
        mesh = trimesh.Trimesh(
            vertices=output['vertices'][i].squeeze().cpu().numpy(),
            faces=anny_model.faces.cpu().numpy()
        )
        # --- ① 足裏を揃える ---
        bounds = mesh.bounds
        foot_height = bounds[0, up_axis]
        foot_align_translation = np.zeros(3)
        foot_align_translation[up_axis] = -foot_height
        # --- ② 一定間隔で横に並べる ---
        lateral_translation = np.array([offset, 0.0, 0.0])
        offset += bounds[1, 0] - bounds[0, 0] + spacing

        # 合成
        translation = foot_align_translation + lateral_translation
        transform = roma.Rigid(
            linear=None,
            translation=torch.tensor(translation, dtype=dtype, device=device) # [i * 1., 0., 0.]
        ).to_homogeneous().cpu().numpy()
        scene.add_geometry(mesh, transform=transform)

    scene.apply_transform(trimesh_scene_transform())  # Rotate the scene to have a better view.
    scene.show()  # This will open a window to visualize the scene with all the bodies in it.

def trimesh_scene_transform():
    # A simple transform to get a better view angle in 3D mesh visualizations.
    transform = roma.Rigid(
        linear=roma.euler_to_rotmat('x', [-90.], degrees=True), translation=None
    ).to_homogeneous().cpu().numpy()
    return transform

def export_all_models(i, output_dir, batch_size, output, anny_model, trimesh_scene_transform):
    for i in range(batch_size):
        export_3d_model(
            output_dir=output_dir,
            model_name=f"body_age_{i}.obj",
            vertices=output["vertices"][i].squeeze(),
            faces=anny_model.faces,
            transform=trimesh_scene_transform
        )

def make_dirs():
    from pathlib import Path
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)

if __name__ == "__main__":
    main()
