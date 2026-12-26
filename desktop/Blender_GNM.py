"""GNM Studio animation importer for Blender 5.3.

Run this file in Blender's Text Editor, then select a trusted GNM animation
GLB. Only the newly imported shape-key action is retimed. Neither the source
file nor the scene's frame rate, playback range or existing actions change.
"""
import hashlib
import json
from pathlib import Path
import struct

import bpy
from bpy_extras.io_utils import ImportHelper
import numpy as np


def _timeline(path):
    """Read the embedded GNM glTF time vector, in seconds, before importing."""
    if path.suffix.lower() != '.glb':
        raise ValueError('请选择 GNM Studio 导出的动画 GLB 文件')
    with path.open('rb') as stream:
        magic, version, size, length, kind = struct.unpack('<4sIII4s', stream.read(20))
        if (magic != b'glTF' or version != 2 or size != path.stat().st_size or
                kind != b'JSON' or not 0 < length <= 8 * 1024**2):
            raise ValueError('不是完整的 GNM GLB')
        doc = json.loads(stream.read(length))
        if (doc['asset'].get('generator') != 'GNM Studio'
                or len(doc.get('animations', [])) != 1 or doc.get('images')
                or len(doc['buffers']) != 1 or 'uri' in doc['buffers'][0]):
            raise ValueError('请选择 GNM Studio 的多帧动画 GLB，静态网格可直接导入')
        binary_size, tag = struct.unpack('<I4s', stream.read(8))
        animation = doc['animations'][0]
        channel, = animation['channels']
        sampler = animation['samplers'][channel['sampler']]
        accessor = doc['accessors'][sampler['input']]
        view = doc['bufferViews'][accessor['bufferView']]
        n = accessor['count']
        offset = view.get('byteOffset', 0)
        if (tag != b'BIN\x00' or binary_size + stream.tell() != size
                or channel['target']['path'] != 'weights'
                or sampler['interpolation'] not in {'STEP', 'LINEAR'}
                or accessor['componentType'] != 5126 or accessor['type'] != 'SCALAR'
                or accessor.get('byteOffset', 0) or 'byteStride' in view
                or not 2 <= n <= 4096 or view['byteLength'] != n * 4
                or offset < 0 or offset + n * 4 > binary_size):
            raise ValueError('动画采样时间或帧数无效')
        stream.seek(offset, 1)
        seconds = np.frombuffer(stream.read(n * 4), dtype='<f4').astype(float)
        stream.seek(0)
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if not np.isfinite(seconds).all() or seconds[0] != 0 or np.any(np.diff(seconds) <= 0):
        raise ValueError('GLB 时间戳无效')
    return seconds, digest.hexdigest()


def _curves(data):
    action = data.action
    if hasattr(action, 'layers') and hasattr(data, 'action_slot'):
        for layer in action.layers:
            for strip in layer.strips:
                bag = strip.channelbag(data.action_slot)
                if bag is not None:
                    yield from bag.fcurves
    else:
        yield from action.fcurves


def _retime(data, frames, legacy_frames):
    """Correct only the known multiply-instead-of-divide import error."""
    if np.array_equal(frames, legacy_frames):
        return False
    curves = list(_curves(data))
    if (len(curves) != len(frames) - 1 or
            any(len(fc.keyframe_points) != len(frames) for fc in curves)):
        raise RuntimeError('已导入网格，动画曲线数量不符，未更改时间轴')
    coords = np.empty((len(frames), 2), 'f')
    # Already-correct importers and repeated calls leave existing keys alone.
    # Validate every channel before making any changes.
    change = []
    for fc in curves:
        fc.keyframe_points.foreach_get('co', coords.ravel())
        if np.all(np.abs(coords[:, 0] - frames) <= np.spacing(frames)):
            continue
        if not np.all(np.abs(coords[:, 0] - legacy_frames) <= np.spacing(legacy_frames)):
            raise RuntimeError('已导入网格，检测到其他时间基准，未更改时间轴')
        change.append(fc)
    if not change:
        return False
    for fc in change:
        points = fc.keyframe_points
        points.foreach_get('co', coords.ravel())
        coords[:, 0] = frames
        points.foreach_set('co', coords.ravel())
        fc.update()
    for track in data.nla_tracks:
        for strip in track.strips:
            if strip.action == data.action:
                strip.action_frame_end = float(frames[-1])
                strip.frame_end = strip.frame_start + float(frames[-1])
    data.action.update_tag()
    bpy.context.view_layer.update()
    return True


def import_animation(path, *, allow_duplicate=False):
    """Import a trusted GNM GLB at the current scene's true playback rate."""
    path = Path(path).resolve()
    if bpy.context.mode != 'OBJECT':
        raise ValueError('请在对象模式下导入动画')
    scene = bpy.context.scene
    render = scene.render
    seconds, digest = _timeline(path)
    frames = (seconds * (render.fps / render.fps_base)).astype('f')
    legacy = (seconds * (render.fps * render.fps_base)).astype('f')
    if not np.isfinite(frames).all() or np.any(np.diff(frames) <= 0):
        raise ValueError('请检查时间戳与场景帧率')
    if not allow_duplicate and any(o.get('gnm_glb_sha256') == digest for o in scene.objects):
        raise ValueError('该动画已导入。如需另建副本，请勾选“允许再次导入”。')
    before = set(bpy.data.objects)
    previous = set(bpy.data.actions)
    previous_keys = set(bpy.data.shape_keys)
    selected = set(bpy.context.selected_objects)
    layer = bpy.context.view_layer
    active = layer.objects.active
    try:
        result = bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False)
    finally:
        current = set(bpy.context.selected_objects)
        for obj in current - selected:
            obj.select_set(False)
        for obj in selected - current:
            obj.select_set(True)
        layer.objects.active = active
    if 'FINISHED' not in result:
        raise RuntimeError('Blender 无法导入该 GLB')
    obj, = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    keys = obj.data.shape_keys
    data = keys.animation_data if keys else None
    if not data or not data.action or data.action in previous or keys in previous_keys:
        raise RuntimeError('已导入网格，未发现可校准的新动画')
    obj['gnm_glb_sha256'] = digest
    _retime(data, frames, legacy)
    return obj


def _cleanup():
    operator = IMPORT_SCENE_OT_gnm_studio_animation
    if getattr(bpy.types, operator.__name__, None) is operator:
        bpy.utils.unregister_class(operator)


def _schedule_cleanup():
    if not bpy.app.timers.is_registered(_cleanup):
        bpy.app.timers.register(_cleanup)


class IMPORT_SCENE_OT_gnm_studio_animation(bpy.types.Operator, ImportHelper):
    bl_idname = 'import_scene.gnm_studio_animation'
    bl_label = '导入 GNM 动画 GLB'
    bl_options = {'UNDO'}
    filename_ext = '.glb'
    filter_glob: bpy.props.StringProperty(default='*.glb', options={'HIDDEN'})
    allow_duplicate: bpy.props.BoolProperty(name='允许再次导入', default=False, options={'SKIP_SAVE'})

    def cancel(self, context):
        _schedule_cleanup()

    def execute(self, context):
        try:
            obj = import_animation(self.filepath, allow_duplicate=self.allow_duplicate)
        except Exception as exc:
            self.report({'ERROR'}, str(exc) or '读取 GNM 动画失败')
            return {'CANCELLED'}
        finally:
            _schedule_cleanup()
        count = len(obj.data.shape_keys.key_blocks)
        self.report({'INFO'}, f'已导入 {count} 帧，时间轴从第 0 帧开始')
        return {'FINISHED'}


if __name__ == '__main__':
    if hasattr(bpy.types, IMPORT_SCENE_OT_gnm_studio_animation.__name__):
        raise RuntimeError('GNM 导入窗口已打开或操作名已被占用')
    bpy.utils.register_class(IMPORT_SCENE_OT_gnm_studio_animation)
    try:
        bpy.ops.import_scene.gnm_studio_animation('INVOKE_DEFAULT')
    except Exception:
        _cleanup()
        raise
