"""Offline Blender regression. Pass the fixture directory from validate_formats.py."""
from pathlib import Path
import json
import sys
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'desktop'), str(ROOT / 'tools')]
import Blender_GNM as helper
from validate_formats_blender import verify_animation


def main(folder):
    if not bpy.app.background or bpy.app.online_access or bpy.data.filepath:
        raise RuntimeError('Use a fresh offline Blender background process')
    path = folder / 'performance.glb'
    with np.load(folder / 'head_ref.npz') as ref:
        head = dict(ref)
    vertices = np.load(folder / 'head.npy', mmap_mode='r')
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1.001
    settings = scene.render.fps, scene.render.fps_base, scene.frame_start, scene.frame_end
    selection = set(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    # Imported actions with the same name must not rewrite our existing action.
    untouched = bpy.data.actions.new('Performance')
    before = set(bpy.data.objects)
    cls = helper.IMPORT_SCENE_OT_gnm_studio_animation
    bpy.utils.register_class(cls)
    try:
        result = bpy.ops.import_scene.gnm_studio_animation('EXEC_DEFAULT', filepath=str(path))
        assert 'FINISHED' in result
    finally:
        if bpy.app.timers.is_registered(helper._cleanup):
            bpy.app.timers.unregister(helper._cleanup)
        helper._cleanup()
    assert not hasattr(bpy.types, cls.__name__)
    obj, = set(bpy.data.objects) - before
    assert selection == set(bpy.context.selected_objects)
    assert active == bpy.context.view_layer.objects.active
    assert settings == (scene.render.fps, scene.render.fps_base, scene.frame_start, scene.frame_end)
    assert len(untouched.layers) == 0
    assert untouched.name == 'Performance'
    installed = set(bpy.data.objects)
    try:
        helper.import_animation(path)
    except ValueError as exc:
        assert '已导入' in str(exc)
    else:
        raise AssertionError('Duplicate import was not blocked')
    assert installed == set(bpy.data.objects)
    data = obj.data.shape_keys.animation_data
    seconds, _ = helper._timeline(path)
    frames = (seconds * (scene.render.fps / scene.render.fps_base)).astype('f')
    legacy = (seconds * (scene.render.fps * scene.render.fps_base)).astype('f')
    assert helper._retime(data, frames, legacy) is False
    stats = verify_animation(scene, obj, head, vertices)
    original = next(helper._curves(data))
    points = np.empty(2 * len(frames), 'f')
    original.keyframe_points.foreach_get('co', points)
    other = helper.import_animation(path, allow_duplicate=True)
    assert obj != other and data.action != other.data.shape_keys.animation_data.action
    again = np.empty_like(points)
    original.keyframe_points.foreach_get('co', again)
    np.testing.assert_array_equal(points, again)
    stats.update(blender=bpy.app.version_string, offline=True, repeated_import_blocked=True,
                 correct_times_unchanged=True, retained_existing_action=True, kept_scene_settings=True,
                 explicit_copy_independent=True)
    with (folder / 'blender_import.json').open('x', encoding='utf8') as out:
        json.dump(stats, out, allow_nan=False, indent=2)
    print('PASS Blender importer', stats, flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[sys.argv.index('--') + 1]).resolve())
