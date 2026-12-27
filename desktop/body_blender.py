"""Import animated GNM Body GLB into Blender, retaining the current scene rate.

Open this file in Blender's Text Editor and run it. Only the newly imported
armature is considered for timestamp correction. The GLB stays untouched.
"""
import hashlib
import json
from pathlib import Path
import struct

import bpy
from bpy_extras.io_utils import ImportHelper
import numpy as np


def _timeline(path):
    if path.suffix.lower() != ".glb":
        raise ValueError("请选择 GNM 身体骨骼动画 GLB")
    with path.open("rb") as f:
        magic, version, size, length, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic != b"glTF" or version != 2 or size != path.stat().st_size
                or kind != b"JSON" or not 0 < length <= 1024 * 1024):
            raise ValueError("请选择完整的 GLB 文件")
        data = json.loads(f.read(length))
        if (data["asset"].get("generator") != "GNM Studio"
                or len(data.get("animations", [])) != 1 or len(data.get("skins", [])) != 1
                or len(data["skins"][0]["joints"]) != 88 or len(data["buffers"]) != 1
                or "uri" in data["buffers"][0] or any("uri" in image for image in data.get("images", []))):
            raise ValueError("请选择「视频动作」导出的 GNM Body 绑定动画")
        animation = data["animations"][0]
        info = animation["extras"]
        if info.get("gnmBody") != 1:
            raise ValueError("不是支持的身体动作版本")
        samplers = animation["samplers"]
        tick, = {sampler["input"] for sampler in samplers}
        interpolation, = {sampler["interpolation"] for sampler in samplers}
        n = int(info["frames"]) + 1
        curves = 0
        for channel in animation["channels"]:
            curves += {"rotation": 4, "translation": 3}[channel["target"]["path"]]
            dest = samplers[channel["sampler"]]["output"]
            if data["accessors"][dest]["count"] != n:
                raise ValueError("关节采样数量不匹配")
        times = data["accessors"][tick]
        view = data["bufferViews"][times["bufferView"]]
        offset = view.get("byteOffset", 0)
        block, tag = struct.unpack("<I4s", f.read(8))
        if (tag != b"BIN\x00" or block + f.tell() != size or times["componentType"] != 5126
                or times["type"] != "SCALAR" or times.get("byteOffset", 0)
                or "byteStride" in view or not 2 <= n <= 200001 or times["count"] != n
                or view["byteLength"] != n * 4 or offset < 0 or offset + n * 4 > block
                or interpolation not in {"STEP", "LINEAR"}):
            raise ValueError("动画时间或帧数无效")
        f.seek(offset, 1)
        seconds = np.frombuffer(f.read(n * 4), dtype="<f4").astype(float)
        f.seek(0)
        hasher = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
        digest = hasher.hexdigest()
    if seconds[0] != 0 or not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0):
        raise ValueError("时间戳异常")
    return seconds, interpolation, curves, digest


def _curves(data):
    if hasattr(data.action, "layers") and hasattr(data, "action_slot"):
        for layer in data.action.layers:
            for strip in layer.strips:
                channelbag = strip.channelbag(data.action_slot)
                if channelbag:
                    yield from channelbag.fcurves
    else:
        yield from data.action.fcurves


def _retime(data, frames, legacy, expected):
    if np.array_equal(frames, legacy):
        return 0
    curves = list(_curves(data))
    if (len(curves) != expected or any(len(fc.keyframe_points) != len(frames) for fc in curves)
            or any(not fc.data_path.startswith("pose.bones[") for fc in curves)):
        raise RuntimeError("GLB 已导入，骨骼曲线数量与时间采样不匹配，未自动校时。")
    xy = np.empty((len(frames), 2), "f")
    changed = []
    for curve in curves:
        curve.keyframe_points.foreach_get("co", xy.ravel())
        # Handle already-correct importers without modifying those actions.
        if np.all(np.abs(xy[:, 0] - frames) <= 2 * np.spacing(frames)):
            continue
        if not np.all(np.abs(xy[:, 0] - legacy) <= 2 * np.spacing(legacy)):
            raise RuntimeError("GLB 已导入，发现其他时间基准，未自动校时。")
        changed.append(curve)
    if not changed:
        return 0
    for curve in changed:
        curve.keyframe_points.foreach_get("co", xy.ravel())
        xy[:, 0] = frames
        curve.keyframe_points.foreach_set("co", xy.ravel())
        curve.update()
    for track in data.nla_tracks:
        for strip in track.strips:
            if strip.action == data.action:
                strip.action_frame_end = float(frames[-1])
                strip.frame_end = strip.frame_start + float(frames[-1])
    data.action.update_tag()
    bpy.context.view_layer.update()
    return len(changed)


def import_motion(path, *, allow_duplicate=False):
    """Import one locally trusted Body animation and return its armature."""
    if bpy.context.mode != "OBJECT":
        raise ValueError("请先切换到对象模式")
    path = Path(path).resolve()
    seconds, interpolation, count, digest = _timeline(path)
    scene = bpy.context.scene
    render = scene.render
    exact = seconds * (render.fps / render.fps_base)
    frames = exact.astype("f")
    if interpolation == "STEP":
        late = frames > exact
        frames[late] = np.nextafter(frames[late], np.float32(0))
    # In some Blender versions the importer multiplies by fps_base instead
    # of dividing. Compare the whole action before correcting any component.
    legacy = (seconds * (render.fps * render.fps_base)).astype("f")
    if not np.isfinite(frames).all() or np.any(np.diff(frames) <= 0):
        raise ValueError("请检查场景帧率及动作时间")
    if not allow_duplicate and any(o.get("gnm_body_glb_sha256") == digest for o in scene.objects):
        raise ValueError("本文件已经导入。如需保留副本，请选择「允许再次导入」。")
    before = set(bpy.data.objects)
    previous = set(bpy.data.actions)
    selected = set(bpy.context.selected_objects)
    layer = bpy.context.view_layer
    active = layer.objects.active
    try:
        result = bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=False, import_pack_images=True)
    finally:
        now = set(bpy.context.selected_objects)
        for obj in now - selected:
            obj.select_set(False)
        for obj in selected - now:
            obj.select_set(True)
        layer.objects.active = active
    if "FINISHED" not in result:
        raise RuntimeError("无法导入骨骼动画")
    arm, = [obj for obj in bpy.data.objects if obj not in before and obj.type == "ARMATURE"]
    data = arm.animation_data
    if not data or not data.action or data.action in previous:
        raise RuntimeError("GLB 已导入，没有独立的骨骼动作可校准。")
    arm["gnm_body_glb_sha256"] = digest
    arm["gnm_body_frames"] = len(seconds) - 1
    arm["gnm_body_retimed"] = _retime(data, frames, legacy, count)
    return arm


def _cleanup():
    operator = IMPORT_SCENE_OT_gnm_body_motion
    if getattr(bpy.types, operator.__name__, None) is operator:
        bpy.utils.unregister_class(operator)


def _schedule_cleanup():
    if not bpy.app.timers.is_registered(_cleanup):
        bpy.app.timers.register(_cleanup)


class IMPORT_SCENE_OT_gnm_body_motion(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.gnm_body_motion"
    bl_label = "导入 GNM 身体动画"
    bl_options = {"UNDO"}
    filename_ext = ".glb"
    filter_glob: bpy.props.StringProperty(default="*.glb", options={"HIDDEN"})
    allow_duplicate: bpy.props.BoolProperty(name="允许再次导入", default=False, options={"SKIP_SAVE"})

    def cancel(self, context):
        _schedule_cleanup()

    def execute(self, context):
        try:
            arm = import_motion(self.filepath, allow_duplicate=self.allow_duplicate)
        except Exception as exc:
            self.report({"ERROR"}, str(exc) or "身体动画读取失败")
            return {"CANCELLED"}
        finally:
            _schedule_cleanup()
        self.report({"INFO"}, f'已导入身体动作 {arm["gnm_body_frames"]} 帧，从场景第 0 帧开始')
        return {"FINISHED"}


if __name__ == "__main__":
    if hasattr(bpy.types, IMPORT_SCENE_OT_gnm_body_motion.__name__):
        raise RuntimeError("GNM 身体动画的导入窗口已打开，或操作名已被占用")
    bpy.utils.register_class(IMPORT_SCENE_OT_gnm_body_motion)
    try:
        bpy.ops.import_scene.gnm_body_motion("INVOKE_DEFAULT")
    except Exception:
        _cleanup()
        raise
