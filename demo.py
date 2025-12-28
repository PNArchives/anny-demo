def export_3d_model(output_dir, model_name, vertices, faces, transform=None):
    import trimesh
    mesh = trimesh.Trimesh(
        vertices=vertices.cpu().numpy(),
        faces=faces.cpu().numpy(),
    )
    if transform is not None:
        mesh.apply_transform(transform)
    out_path = output_dir / model_name
    mesh.export(out_path)
    print(f"Exported: {out_path}")

def print_model_info(anny_model):
    print(f"{anny_model.template_vertices.shape[0]} vertices -- {anny_model.faces.shape[0]} faces composed of {anny_model.faces.shape[1]} vertices each.")

def print_phenotype_parameters(anny_model):
    print("==> phenotype パラメータの一覧:")
    print(", ".join(anny_model.phenotype_labels))

def print_bone_ids(anny_model):
    print("==> bone ids:")
    bone_ids = {name: i for i, name in enumerate(anny_model.bone_labels)}
    print(bone_ids)
    print(bone_ids["upperarm01.L"])
