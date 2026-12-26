"""Generate local GNM exchange fixtures and optionally verify them with Blender.

Run with the development Python. Uses only the specified models and takes.
The output directory must be new. The independent Blender import is offline.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def generate(models, take_path, output, limit=0, *, dense=False):
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(ROOT))
    from gnmstudio import api, body

    t = api.load_take(take_path)
    if limit:
        t = t.slice(0, limit)
    if t.mode != 'video' or not 2 <= len(t) <= 4096 or not t.valid.all():
        raise ValueError('请选择已补齐的 2 至 4096 帧连续视频表演')
    output.mkdir(parents=True, exist_ok=False)
    engine = api.Engine(models, device='cpu')
    try:
        api.save_animation(output / 'performance.glb', engine, t, sparse_weights=False if dense else None)
        api.save_live2d(output / 'performance.motion3.json', engine.curves(t))
        v, f = engine.mesh(t, 0)
        for ext in ['obj', 'glb']:
            api.save_mesh(output / f'head.{ext}', v, f)
        # Keep independent geometry sampled from the engine, not the exported files.
        truth = np.lib.format.open_memmap(output / 'head.npy', mode='w+', dtype='f',
                                          shape=(len(t), len(v), 3))
        for i in range(len(t)):
            truth[i] = engine.mesh(t, i)[0] * [1, -1, -1]
        del truth
        np.savez(output / 'head_ref.npz', faces=f, times=t.times - t.times[0], fps=t.fps,
                 shots=t.shots)
        m = engine._get('body')
        p = body.Pose.neutral(m)
        for joint, angles in [('left_elbow', [31, 24, 13]), ('right_leg', [10, -5, 0]),
                              ('left_hand_index_2', [8, 15, 12]), ('neck', [-10, 12, 3])]:
            p.degrees[m.joint_names.index(joint)] = angles
        p.shape[m.identity_names.index('body_000')] = -1.25
        p.shape[m.identity_names.index('skel_left_knee')] = 1.15
        p.expression[:] = t.expression[0]
        p.save(output / 'body.json')
        loaded = body.Pose.load(output / 'body.json', m)
        vertices, joints = body.geometry(m, loaded)
        np.testing.assert_array_equal(vertices, body.geometry(m, p)[0])
        for ext in ['obj', 'glb']:
            body.save_mesh(output / f'body.{ext}', m, loaded)
        # Eight distinct RGB tiles, including one unused slot, detect vertical
        # inversion, swapped red/blue channels and the wrong texture being loaded.
        colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
                           [0, 1, 1], [1, 1, 1], [0, 0, 0]], dtype='uint8')
        pixels = np.repeat(np.repeat(colors.reshape(2, 4, 3), 512, axis=0), 512, axis=1)
        texture = output / 'atlas.png'
        Image.fromarray(pixels * 255).save(texture)
        body.save_atlas(output / 'Body_OBJ', m, loaded, texture)
        body.save_textured_glb(output / 'textured.glb', m, loaded, texture)
        np.savez(output / 'body_ref.npz', vertices=vertices, joints=joints, faces=m.triangles,
                 uv=body.atlas_uv(m), colors=colors, tiles=m.triangle_udim_tiles)
        print(json.dumps(dict(frames=len(t), fps=t.fps, joints=len(joints),
                              parameters=len(p.shape), body_vertices=len(vertices))))
    finally:
        engine.close()


def verify(blender, output):
    env = os.environ.copy()
    cache = output / 'blender_user'
    cache.mkdir(exist_ok=True)
    for name in ('TEMP', 'TMP', 'TMPDIR', 'BLENDER_USER_RESOURCES'):
        env[name] = str(cache)
    for name in ('CONFIG', 'DATAFILES', 'EXTENSIONS'):
        env['BLENDER_USER_' + name] = str(cache / name.lower())
    script = Path(__file__).with_name('validate_formats_blender.py')
    subprocess.run([str(blender), '--background', '--factory-startup', '--offline-mode',
                    '--disable-autoexec', '--python-exit-code', '1', '--python', str(script),
                    '--', str(output)], check=True, env=env, cwd=output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    parser.add_argument('--take', type=Path, default=ROOT / 'examples/First-Take/take.npz')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--blender', help='Optional Blender executable')
    parser.add_argument('--dense', action='store_true', help='Use dense weights for legacy readers')
    options = parser.parse_args()
    if options.limit < 0:
        parser.error('--limit must be non-negative')
    generate(options.models, options.take, options.out.resolve(), options.limit, dense=options.dense)
    if options.blender:
        verify(options.blender, options.out.resolve())
