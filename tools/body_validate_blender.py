"""Check Body motion inside an isolated, offline Blender process. See desktop/BODY.md."""
from pathlib import Path
import json
import runpy
import sys

import bpy
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def validate(path, direct):
    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError("Run in a fresh Blender --background --factory-startup session.")
    script = runpy.run_path(str(ROOT / "desktop/body_blender.py"))
    scene = bpy.context.scene
    old = set(scene.objects)
    active = bpy.context.view_layer.objects.active
    chosen = set(bpy.context.selected_objects)
    with np.load(path.with_suffix(".ref.npz"), allow_pickle=False) as z:
        fps, duration = float(z["fps"]), float(z["duration"])
        faces, vertices, uv = z["faces"], z["vertices"], z["uv"]
        times, indices = z["times"], z["indices"]
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    rate = scene.render.fps / scene.render.fps_base
    guarded = False
    if direct:
        result = bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False, import_pack_images=True)
        assert "FINISHED" in result
    else:
        import_motion = script["import_motion"]
        import_motion(path)
        assert chosen == set(bpy.context.selected_objects)
        assert active == bpy.context.view_layer.objects.active
        count = len(scene.objects)
        try:
            import_motion(path)
        except ValueError as e:
            guarded = "已经导入" in str(e)
        assert guarded and len(scene.objects) == count
    imported = set(scene.objects) - old
    # glTF importers also create low-poly bone display meshes.
    obj, = [item for item in imported if item.type == "MESH" and len(item.data.polygons) == len(faces)]
    arm, = [item for item in imported if item.type == "ARMATURE"]
    mesh = obj.data
    assert len(mesh.polygons) == len(faces) and len(arm.data.bones) == 88
    assert obj.find_armature() == arm and len(obj.material_slots) == 1
    images = [n.image for n in mesh.materials[0].node_tree.nodes if n.type == "TEX_IMAGE"]
    # Headless Blender can defer decoding the embedded PNG until pixels are accessed.
    assert images and all(list(image.size) == [4096, 2048] and image.packed_file is not None
                          and np.isfinite(image.pixels[0]) for image in images)
    rig = arm.animation_data
    curves = list(script["_curves"](rig))
    assert len(curves) == 367
    counts = {len(fc.keyframe_points) for fc in curves}
    assert len(counts) == 1
    last = float(rig.action.frame_range[-1])
    loops = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    mapping = np.zeros(len(mesh.vertices), np.int32)
    mapping[loops] = faces.ravel()
    assert np.array_equal(mapping[loops], faces.ravel()) and len(np.unique(loops)) == len(mapping)
    measured = np.empty((len(loops), 2), "f")
    mesh.uv_layers.active.data.foreach_get("uv", measured.ravel())
    delta_uv = float(np.abs(measured - uv.reshape(-1, 2)).max())
    errors = []
    for i, seconds in enumerate(times):
        frame = float(seconds * rate)
        scene.frame_set(int(frame), subframe=frame-int(frame))
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        item = evaluated.to_mesh()
        try:
            xyz = np.empty((len(item.vertices), 3), "f")
            item.vertices.foreach_get("co", xyz.ravel())
            world = np.asarray(evaluated.matrix_world)
            xyz = xyz @ world[:3, :3].T + world[:3, 3]
            xyz = xyz[:, [0, 2, 1]] * [1, 1, -1]
            delta = np.linalg.norm(xyz - vertices[i][mapping], axis=-1)
            errors.append(float(delta.max()))
        finally:
            evaluated.to_mesh_clear()
    summary = dict(blender=bpy.app.version_string, direct=direct, duplicate_guard=guarded,
                   mesh_vertices=len(mapping), faces=len(faces), bones=len(arm.data.bones),
                   packed_image=list(images[0].size), max_uv_error=delta_uv,
                   curves=len(curves), keys_per_curve=counts.pop(), retimed=arm.get("gnm_body_retimed", 0),
                   fps=rate, last_key=last, expected_end=duration*rate,
                   check_frames_0based=indices.tolist(), frame_max_error_m=errors,
                   max_error_m=max(errors))
    output = path.with_suffix(".direct.json" if direct else ".blender.json")
    with output.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Vertex error (m)", max(errors), "UV error", delta_uv, "frames", len(indices))
    if not direct:
        assert delta_uv <= 2e-6 and max(errors) < 1e-4
        assert abs(last - duration * rate) <= max(.001, 2e-6 * duration * rate)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    validate(Path(args[0]).resolve(), "--direct" in args[1:])
