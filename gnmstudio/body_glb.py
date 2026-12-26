"""Skinned animated GLB for the GNM v4 Body, including its twist helpers.

One indexed mesh, the full deformation skeleton and small joint channels.
The output buffer is filled in blocks without retaining all posed meshes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import body, render
from .animation import _glb_times, _timestamps
from .gltf import binary_scene


def _attribute(scene, data, kind, target=None):
    """Additional accessor types used by skins but not the static mesh writer."""
    a = np.ascontiguousarray(data)
    width = {"MAT4": 16, "VEC4": 4}[kind]
    if (a.ndim != 2 or a.shape[1] != width or not len(a) or a.dtype.str not in ("|u1", "<f4")
            or not np.isfinite(a).all()):
        raise ValueError("蒙皮属性类型或形状无效")
    index = len(scene.accessors)
    scene.accessors.append(dict(bufferView=scene._view(a.nbytes, target), count=len(a), type=kind,
                                componentType=5121 if a.dtype == np.uint8 else 5126))
    scene.stream.write(memoryview(a).cast("B"))
    return index


def _skin_attributes(scene, weights, ids):
    w = np.asarray(weights, dtype="f")
    if w.shape[0] > 256 or np.min(w) < 0 or not np.isfinite(w).all():
        raise ValueError("身体骨骼权重无效")
    # All non-zero influences matter. The Body v4 rig has up to six weights
    # per vertex, so a second JOINTS/WEIGHTS pair is necessary on some limbs.
    counts = np.count_nonzero(w, axis=0)
    if counts.min() < 1 or counts.max() > 8:
        raise ValueError("身体蒙皮权重数量无效")
    num = int((counts.max() + 3) // 4) * 4
    joints = np.argsort(-w.T, axis=1, kind="stable")[:, :num]
    values = np.take_along_axis(w.T, joints, axis=1)
    values /= values.sum(axis=1, keepdims=True)
    joints[values == 0] = 0
    attrs = {}
    for i in range(num // 4):
        part = slice(4 * i, 4 * i + 4)
        attrs[f"JOINTS_{i}"] = _attribute(scene, joints[ids, part].astype("u1"), "VEC4", 34962)
        attrs[f"WEIGHTS_{i}"] = _attribute(scene, values[ids, part].astype("<f4"), "VEC4", 34962)
    return attrs


def _mesh(scene, model, vertices, texture):
    vertices, faces = render._geometry(vertices, model.triangles)
    normals = render._normals(vertices, faces)
    attrs = {}
    if texture is not None:
        uv = body.atlas_uv(model).reshape(-1, 2)
        uv[:, 1] = 1 - uv[:, 1]
        corners = np.column_stack((faces.ravel().astype("u4"), uv.view("u4")))
        _, first, indices = np.unique(corners, axis=0, return_index=True, return_inverse=True)
        ids = faces.ravel()[first]
        attrs["TEXCOORD_0"] = scene.write(uv[first].astype("<f4"), "VEC2")
        scene.image(body._png(body._texture(texture)))
        color = dict(baseColorTexture=dict(index=0))
    else:
        indices = faces
        ids = np.arange(len(vertices))
        color = dict(baseColorFactor=[.46, .65, .75, 1.])
    scene.doc["materials"] = [dict(name="GNM Body", doubleSided=True,
                                   pbrMetallicRoughness=dict(**color, metallicFactor=0, roughnessFactor=.72))]
    attrs["POSITION"] = scene.write(vertices[ids].astype("<f4"))
    attrs["NORMAL"] = scene.write(normals[ids].astype("<f4"))
    attrs.update(_skin_attributes(scene, model.deformation_rig.skinning_weights, ids))
    ix = scene.write(indices.astype("<u4").ravel(), "SCALAR", 34963)
    scene.mesh["primitives"].append(dict(attributes=attrs, indices=ix, material=0))


def _skeleton(scene, model, bind):
    rig = model.deformation_rig
    controls = len(model.joint_names)
    parents = np.r_[np.array(model.joint_parent_indices), rig.control_joint_indices[controls:]].astype(int)
    if not np.all(parents[1:] < np.arange(1, len(parents))) or np.any(parents[1:] < 0):
        raise ValueError("身体骨骼层级异常")
    joint_ids = list(range(1, len(parents) + 1))
    rest = bind[rig.control_joint_indices]
    shifts = rest.copy()
    shifts[1:] -= rest[parents[1:]]
    scene.doc["nodes"][0]["skin"] = 0
    scene.doc["scenes"][0]["nodes"].append(1)
    for i, name in enumerate(rig.joint_names):
        node = dict(name=name, translation=shifts[i].tolist())
        child = np.flatnonzero(parents == i) + 1
        if len(child):
            node["children"] = child.tolist()
        scene.doc["nodes"].append(node)
    inverse = np.broadcast_to(np.eye(4, dtype="<f4"), (len(parents), 4, 4)).copy()
    inverse[:, 3, :3] = -rest  # glTF matrices are column-major
    ibm = _attribute(scene, inverse.reshape(-1, 16), "MAT4")
    scene.doc["skins"] = [dict(name="GNM Body", skeleton=1, joints=joint_ids, inverseBindMatrices=ibm)]
    return parents, shifts


def _channels(model, bind, parents, values, offsets):
    from ._google.shape import gnm_common, gnm_deformation_rig

    rig = model.deformation_rig
    # GNM applies twist correction to four *control* joints as well as the
    # 24 helpers. Recover local transforms from the resulting world transforms.
    angles = model.bone_aligned_to_world_aligned_rotations(np.deg2rad(values))
    control = gnm_common.joint_transforms_world(
        np.broadcast_to(bind, angles.shape), angles, offsets, model.joint_parent_indices)
    world = gnm_deformation_rig.deformation_joint_transforms_world(
        control, angles, model.bone_aligned_template_joint_orientations, rig)
    parent = world[:, parents[1:]]
    rotation = world[:, :, :3, :3].copy()
    translation = world[:, :, :3, 3].copy()
    inv = parent[:, :, :3, :3].swapaxes(-1, -2)
    rotation[:, 1:] = inv @ rotation[:, 1:]
    translation[:, 1:] = (inv @ (translation[:, 1:] - parent[:, :, :3, 3])[..., None])[..., 0]
    quats = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_quat().reshape(*rotation.shape[:2], 4)
    return quats, translation


def _animation(scene, model, motion, bind, parents, shifts, progress):
    n = len(motion)
    step = bool(motion.shots[-1]) or bool(np.any(~(motion.valid | motion.filled | motion.edited)))
    seconds = _timestamps(motion.times, motion.fps, n, hold_last=True, last_duration=motion.last_duration)
    times = _glb_times(seconds, step)
    time_id = scene.write(times, "SCALAR", None)
    extras = dict(gnmBody=1, frames=n, fps=motion.fps, offset=motion.offset, seconds=motion.duration,
                  captured=int(motion.valid.sum()), interpolated=int(motion.filled.sum()),
                  shots=int(motion.shots[-1]) + 1, unit="m")
    anim = dict(name="Body Motion", channels=[], samplers=[], extras=extras)
    scene.doc["animations"] = [anim]
    # A child of a twist-corrected control may need a time-varying translation
    # when the user changes the Body identity and bone lengths.
    drivers = model.deformation_rig.twist_driver_indices
    moving = [0] + [i for i in range(1, len(model.joint_names)) if drivers[parents[i]] >= 0]
    still = np.setdiff1d(np.arange(len(parents)), moving)
    streams = []
    for path, indices, width in (("rotation", range(len(parents)), 4), ("translation", moving, 3)):
        for joint in indices:
            count = len(times)
            start = scene.stream.tell()
            size = 4 * count * width
            view = scene._view(size)
            scene.stream.seek(start + size)
            dest = len(scene.accessors)
            scene.accessors.append(dict(bufferView=view, componentType=5126, count=count, type=f"VEC{width}"))
            anim["channels"].append(dict(sampler=len(anim["samplers"]), target=dict(node=joint + 1, path=path)))
            anim["samplers"].append(dict(input=time_id, output=dest, interpolation="STEP" if step else "LINEAR"))
            streams.append((start, joint, width))
    end = scene.stream.tell()
    previous = None
    for start in range(0, n, 512):
        if progress:
            progress(start, n, "正在写入骨骼动画")
        stop = min(start + 512, n)
        angles, positions = _channels(model, bind, parents, motion.degrees[start:stop], motion.translation[start:stop])
        if (not np.isfinite(angles).all() or not np.isfinite(positions).all()
                or np.max(np.abs(positions[:, still] - shifts[still])) > 3e-6):
            raise ValueError("身体变形骨骼位置或旋转异常")
        # Quaternions have two equivalent signs. Keep interpolation on the
        # short arc both within each block and across block boundaries.
        if previous is not None:
            angles[:, np.sum(angles[0] * previous, axis=1) < 0] *= -1
        flip = np.sum(angles[:-1] * angles[1:], axis=-1) < 0
        angles[1:] *= np.cumprod(np.where(flip, -1, 1), axis=0)[..., None]
        previous = angles[-1].copy()
        for byte, joint, width in streams:
            array = angles if width == 4 else positions
            scene.stream.seek(byte + start * width * 4)
            chunk = np.ascontiguousarray(array[:, joint], dtype="<f4")
            scene.stream.write(memoryview(chunk).cast("B"))
            if stop == n:
                scene.stream.write(chunk[-1].tobytes())
    scene.stream.seek(end)


def export(path, model, motion, texture=None, progress=None):
    path = Path(path)
    if path.suffix.lower() != ".glb":
        raise ValueError("身体动画文件需使用 .glb 扩展名")
    source = texture.source if isinstance(texture, body.ColorAtlas) else texture
    if source is not None and path.resolve() == Path(source).resolve():
        raise ValueError("请另选动画保存位置")
    motion.validate()
    if (model.deformation_rig is None or model.deformation_rig.num_deformation_joints != 88
            or model.pose_correctives_regressor is not None):
        raise ValueError("请使用完整的 GNM v4 Body 蒙皮模型")
    if progress:
        progress(0, len(motion), "正在建立蒙皮和贴图")
    identity = body.identity_coefficients(model, motion.pose(0))
    bind = model.joint_positions_bind_pose(identity)
    vertices = model.vertex_positions_bind_pose(identity, motion.expression)
    # Header space depends on joint and accessor counts, not frame count.
    with binary_scene(path, "GNM Body", frames=128) as scene:
        _mesh(scene, model, vertices, texture)
        parents, shifts = _skeleton(scene, model, bind)
        _animation(scene, model, motion, bind, parents, shifts, progress)
        if progress:
            progress(len(motion), len(motion), "身体动画写入完成")
    return path
