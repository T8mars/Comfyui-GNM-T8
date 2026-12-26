"""Blender-side checks for fixtures from validate_formats.py. Run in a fresh process."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def load(path):
    before = set(bpy.data.objects)
    if path.suffix == '.glb':
        result = bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False,
                                           import_pack_images=True)
    else:
        result = bpy.ops.wm.obj_import(filepath=str(path), forward_axis='NEGATIVE_Z',
                                       up_axis='Y')
    if 'FINISHED' not in result:
        raise AssertionError(f'Failed to import {path.name}')
    obj, = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    return obj


def coordinates(obj, mesh):
    xyz = np.empty((len(mesh.vertices), 3), 'f')
    mesh.vertices.foreach_get('co', xyz.ravel())
    world = np.asarray(obj.matrix_world)
    xyz = xyz @ world[:3, :3].T + world[:3, 3]
    # Convert Blender's Z-up world to glTF / OBJ's Y-up axes.
    return xyz[:, [0, 2, 1]] * [1, 1, -1]


def topology(mesh):
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get('vertex_index', indices)
    assert len(indices) == 3 * len(mesh.polygons)
    return indices.reshape(-1, 3)


def compare(actual, reference, label, tolerance=2e-6):
    if actual.shape != reference.shape:
        raise AssertionError((label, actual.shape, reference.shape))
    error = float(np.max(np.abs(actual - reference)))
    if not error <= tolerance:
        raise AssertionError(f'{label}: {error} > {tolerance}')
    return error


def textures(obj, body, name):
    mesh = obj.data
    uv = np.empty((len(mesh.loops), 2), 'f')
    mesh.uv_layers.active.data.foreach_get('uv', uv.ravel())
    uv = uv.reshape(-1, 3, 2)
    error = compare(uv, body['uv'], name + ' UV', 2e-7)
    tiles = (uv[..., 0] * 4).astype(int) + 4 * (1 - (uv[..., 1] * 2).astype(int))
    np.testing.assert_array_equal(tiles, np.repeat((body['tiles'] - 1001)[:, None], 3, axis=1))
    nodes = mesh.materials[0].node_tree.nodes
    shader, = [node for node in nodes if node.type == 'BSDF_PRINCIPLED']
    source = shader.inputs['Base Color'].links[0].from_node
    assert source.type == 'TEX_IMAGE'
    texture = source.image
    w, h = texture.size
    assert (w, h) == (2048, 1024) and texture.channels in (3, 4)
    colors = []
    for tile in range(8):
        x = (tile % 4) * 512 + 256
        y = (1 - tile // 4) * 512 + 256
        offset = (y*w + x)*texture.channels
        colors.append(texture.pixels[offset:offset+3])
    color_error = compare(np.asarray(colors), body['colors'], name + ' RGB', 1e-5)
    return dict(max_uv_error=error, max_rgb_error=color_error,
                uv_corners=uv.size // 2, used_tiles=len(np.unique(tiles)))


def verify_animation(scene, obj, head, vertices):
    keys = obj.data.shape_keys
    assert keys and len(keys.key_blocks) == len(vertices)
    assert keys.key_blocks[1].name == 'Frame_00002'
    assert keys.key_blocks[-1].name == f'Frame_{len(vertices):05d}'
    times = head['times']
    fps = scene.render.fps / scene.render.fps_base
    samples = []
    for i, seconds in enumerate(times):
        frame = float(seconds * fps)
        scene.frame_set(int(frame), subframe=frame-int(frame))
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            xyz = coordinates(evaluated, mesh)
            samples.append(compare(xyz, vertices[i], f'Animation {i+1}', 2e-5))
        finally:
            evaluated.to_mesh_clear()
    # Check ordinary in-between frames too. A STEP sampler must hold even
    # within a shot, while a single-shot LINEAR sampler blends positions.
    cuts = np.flatnonzero(np.diff(head['shots'])) + 1
    midpoints = np.unique(np.r_[cuts, np.linspace(1, len(times)-1,
                                                  min(600, len(times)-1), dtype=int)])
    errors = {}
    for i in midpoints:
        frame = float((times[i-1] + times[i]) * fps / 2)
        scene.frame_set(int(frame), subframe=frame-int(frame))
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            reference = vertices[i-1] if len(cuts) else (vertices[i-1] + vertices[i])*.5
            errors[i] = compare(coordinates(evaluated, mesh), reference,
                                f'Animation midpoint at {i}', 2e-5)
        finally:
            evaluated.to_mesh_clear()
    return dict(frames=len(samples), fps=float(head['fps']), scene_fps=fps,
                shape_keys=len(keys.key_blocks)-1, cuts=cuts.tolist(),
                cut_hold_errors=[errors[i] for i in cuts], midpoints=len(errors),
                max_midpoint_error_m=max(errors.values()),
                max_sample_error_m=max(samples), p95_sample_error_m=float(np.percentile(samples, 95)))


def main(folder):
    if not bpy.app.background or bpy.data.filepath or bpy.app.online_access:
        raise RuntimeError('Run only with a new offline Blender background process')
    scene = bpy.context.scene
    body = np.load(folder / 'body_ref.npz', allow_pickle=False)
    head = np.load(folder / 'head_ref.npz', allow_pickle=False)
    vertices = np.load(folder / 'head.npy', mmap_mode='r', allow_pickle=False)
    # The glTF importer maps seconds to scene frames. An integer time base also
    # lets us check fractional-frame takes at subframe times.
    scene.render.fps = min(32767, max(1, round(float(head['fps']))))
    scene.render.fps_base = 1.
    results = dict(blender=bpy.app.version_string, offline=True, meshes={})
    for name in ('head.glb', 'head.obj', 'body.glb', 'body.obj', 'Body_OBJ/body.obj',
                 'textured.glb', 'performance.glb'):
        obj = load(folder / name)
        mesh = obj.data
        xyz = coordinates(obj, mesh)
        faces = topology(mesh)
        is_head = name.startswith(('head', 'performance'))
        expected = vertices[0] if is_head else body['vertices']
        ref_faces = head['faces'] if is_head else body['faces']
        error = compare(xyz[faces], expected[ref_faces], name + ' position')
        row = dict(vertices=len(xyz), triangles=len(faces), max_error_m=error)
        if name in ('Body_OBJ/body.obj', 'textured.glb'):
            row.update(textures(obj, body, name))
        if name == 'performance.glb':
            row.update(verify_animation(scene, obj, head, vertices))
        print(name, row, flush=True)
        results['meshes'][name] = row
    with (folder / 'blender.json').open('w', encoding='utf8') as out:
        json.dump(results, out, indent=2, allow_nan=False)
    print('PASS Blender import and numerical round trip', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[sys.argv.index('--') + 1]).resolve())
