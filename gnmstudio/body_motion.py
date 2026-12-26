"""Portable motion for GNM Body v4. Angles are local bone rotation vectors in degrees."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from pathlib import Path
import zipfile
import zlib

import numpy as np

from .body import Pose, _array_header
from .takes import atomic


MAX_FRAMES = 200000
_SCHEMA = 1
_FIELDS = {
    "degrees": ("<f4", (-1, 64, 3)),
    "shape": ("<f4", (352,)),
    "expression": ("<f4", (383,)),
    "translation": ("<f4", (-1, 3)),
    "times": ("<f8", (-1,)),
    "shots": ("<i4", (-1,)),
    "valid": ("|b1", (-1,)),
    "filled": ("|b1", (-1,)),
    "edited": ("|b1", (-1,)),
    "locked": ("|b1", (-1,)),
    "confidence": ("<f4", (-1,)),
    "points": ("<f4", (-1, 33, 3)),  # pixel x, pixel y, visibility
}
_HEADER = ("<i4", (6,))  # schema, frames, source width/height, offset, smooth radius
_CLOCK = ("<f8", (2,))  # fps, last-frame duration
_HINT = ("|u1", (32,))  # same optional relocation hint as Studio's video reader
_OPTIONAL = {
    "joint_source": ("|u1", (-1, 33)),  # observed, interpolated, held, unknown
    "depth_confidence": ("<f4", (-1,)),
    "depth_base": ("<f4", (-1,)),  # untouched solver Z, in metres
    "camera_motion": ("<f4", (-1, 3)),  # scale about image centre, x and y in source pixels
    "stance_zoom": ("|b1", (-1,)),  # scale estimated with the in-place assumption
    "camera_roll": ("<f4", (-1,)),  # clockwise image rotation in radians
    "focal_estimate": ("<f4", (-1,)),  # optional per-shot fit, zero on fallback shots
}
_DEPTH_KEYS = ("<f8", (-1, 2))  # explicit marker and signed offset, including zero
_LENS = ("<f8", (3,))
MAX_DEPTH_OFFSET = 100.


def _depth_settings(meta):
    if (type(meta) is not dict or set(meta) - {"source_content_sha256"} !=
            {"depth_mode", "focal_px", "effective_focal_px"}
            or meta["depth_mode"] not in ("fixed", "auto")):
        raise ValueError("身体动作的深度设置无效")
    digest = meta.get("source_content_sha256", "")
    if (type(digest) is not str or len(digest) not in (0, 64)
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("身体动作的原片内容摘要无效")
    for name in ("focal_px", "effective_focal_px"):
        value = meta[name]
        if name == "focal_px" and value is None:
            continue
        if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                or not 0 < value <= 1.e7):
            raise ValueError("身体动作的焦距需为正的有限像素值")
    if meta["focal_px"] is not None and meta["focal_px"] != meta["effective_focal_px"]:
        raise ValueError("身体动作的焦距与解算设置不匹配")


def _checked_keys(keys, n):
    if not isinstance(keys, dict) or len(keys) > n:
        raise ValueError("请提供有效的深度锚点")
    checked = {}
    for index, value in keys.items():
        if (not isinstance(index, Integral) or isinstance(index, (bool, np.bool_)) or not 0 <= index < n):
            raise ValueError("深度锚点帧号超出片段")
        if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                or not -MAX_DEPTH_OFFSET <= value <= MAX_DEPTH_OFFSET):
            raise ValueError(f"深度偏移应在正负 {MAX_DEPTH_OFFSET:g} 米以内")
        checked[int(index)] = float(value)
    return checked


def _offsets(times, shots, keys):
    """Give both sides of each cut independent endpoints, even on a one-frame shot."""
    edges = np.flatnonzero(np.diff(shots))
    pins = np.zeros(len(times), bool)
    pins[np.r_[0, edges, edges+1, len(times)-1]] = True
    values = np.zeros(len(times))
    for index, metres in keys.items():
        pins[index] = True
        values[index] = metres
    return np.interp(times, times[pins], values[pins])


def _shape(spec, n):
    return (n, *spec[1:]) if spec[0] == -1 else spec


def _read(archive, name, spec, n):
    info = archive.getinfo(name + ".npy")
    want, dims = spec[0], _shape(spec[1], n)
    if info.file_size > math.prod(dims) * np.dtype(want).itemsize + 4096:
        raise ValueError(f"身体动作数组 {name} 大小异常")
    with archive.open(info) as f:
        shape, column_major, dtype = _array_header(f, info)
        if column_major or shape != dims or dtype.str != want:
            raise ValueError(f"身体动作数组 {name} 规格异常")
        out = np.empty(dims, dtype=want)
        buf = memoryview(out).cast("B")
        for start in range(0, len(buf), 1024**2):
            part = buf[start:start + 1024**2]
            if f.readinto(part) != len(part):
                raise ValueError(f"身体动作数组 {name} 不完整")
        return out


@dataclass
class Motion:
    """A self-contained take. No original frames, machine paths or executable objects."""
    degrees: np.ndarray
    shape: np.ndarray
    expression: np.ndarray
    translation: np.ndarray
    times: np.ndarray
    shots: np.ndarray
    valid: np.ndarray
    filled: np.ndarray
    edited: np.ndarray
    locked: np.ndarray
    confidence: np.ndarray
    points: np.ndarray
    width: int
    height: int
    offset: int
    radius: int
    fps: float
    last_duration: float
    source_hint: str = ""
    joint_source: np.ndarray | None = None
    depth_confidence: np.ndarray | None = None
    depth_base: np.ndarray | None = None
    depth_keys: dict[int, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    camera_motion: np.ndarray | None = None
    camera_roll: np.ndarray | None = None
    focal_estimate: np.ndarray | None = None
    stance_zoom: np.ndarray | None = None

    def __len__(self):
        return len(self.times)

    @property
    def duration(self):
        return float(self.times[-1] - self.times[0]) + self.last_duration

    def pose(self, i):
        if not 0 <= i < len(self):
            raise IndexError("动作帧号超出范围")
        return Pose(self.degrees[i].copy(), self.shape.copy(), self.expression.copy())

    def set_depth_keys(self, keys):
        """Replace manual Z offsets atomically. Index zero is the first frame here."""
        checked = _checked_keys(keys, len(self))
        if not checked and not self.depth_keys:
            return
        original = self.translation[:, 2].copy() if self.depth_base is None else self.depth_base
        result = original + _offsets(self.times, self.shots, checked)
        if not np.isfinite(result).all() or np.any(np.abs(result) > 1.e4):
            raise ValueError("修正后的骨盆位置超出有效范围")
        # A sub-selection may share read-only storage with another motion.
        values = self.translation.copy()
        values[:, 2] = result
        self.translation, self.depth_base, self.depth_keys = values, original, checked

    def segment(self, first, last):
        """An inclusive read-only selection for export, retaining the original PTS."""
        if not 0 <= first <= last < len(self):
            raise ValueError("请在动作范围内选择要导出的片段")
        if not (self.valid[first:last + 1].any() or self.edited[first:last + 1].any()):
            raise ValueError("所选片段没有有效人物或手动修正，请调整导出范围")
        fields = {k: getattr(self, k)[first:last + 1] if spec[1][0] < 0 else getattr(self, k)
                  for k, spec in _FIELDS.items()}
        for key in _OPTIONAL:
            value = getattr(self, key)
            if value is not None:
                fields[key] = value[first:last+1]
        if self.depth_keys:
            # A crop may start and end between manual pins. Preserve the
            # correction at either new endpoint without extending it across cuts.
            keys = {i-first: value for i, value in self.depth_keys.items() if first <= i <= last}
            delta = _offsets(self.times, self.shots, self.depth_keys)
            for i in (first, last):
                if delta[i] != 0:
                    keys[i-first] = float(delta[i])
            fields["depth_keys"] = keys
        fields["shots"] = fields["shots"] - self.shots[first]
        last_duration = self.last_duration if last == len(self) - 1 else self.times[last + 1] - self.times[last]
        return Motion(**fields, width=self.width, height=self.height, offset=self.offset + first,
                      radius=self.radius, fps=self.fps, last_duration=float(last_duration),
                      source_hint=self.source_hint, meta=self.meta.copy()).validate()

    def validate(self):
        if (type(self.width) is not int or type(self.height) is not int
                or not 1 <= min(self.width, self.height) <= max(self.width, self.height) <= 32768
                or type(self.offset) is not int or not 0 <= self.offset < 2**31
                or type(self.radius) is not int or not 0 <= self.radius <= 30
                or not 0 < self.fps <= 10000 or not 0 < self.last_duration <= 86400):
            raise ValueError("身体动作的时间或规格异常")
        if not isinstance(self.times, np.ndarray) or self.times.ndim != 1 or not 1 <= len(self) <= MAX_FRAMES:
            raise ValueError("身体动作帧数无效")
        if (not isinstance(self.source_hint, str) or len(self.source_hint) not in (0, 64)
                or any(c not in "0123456789abcdef" for c in self.source_hint)):
            raise ValueError("身体动作的原片标识无效")
        n = len(self)
        for name, (dtype, shape) in {**_FIELDS, **_OPTIONAL}.items():
            a = getattr(self, name)
            if name in _OPTIONAL and a is None:
                continue
            if not isinstance(a, np.ndarray) or a.dtype.str != dtype or a.shape != _shape(shape, n):
                raise ValueError(f"身体动作数据 {name} 无效")
            if a.dtype.kind == "f":
                for first in range(0, len(a), 1024):
                    block = a[first:first + 1024]
                    if not np.isfinite(block).all():
                        raise ValueError(f"身体动作数据 {name} 中存在非有限数值")
        if (self.offset + n > 2**31 or self.times[0] < 0 or self.times[-1] > 31536000
                or np.any(self.times[1:] <= self.times[:-1])
                or self.shots[0] != 0 or np.any(self.shots[1:] < self.shots[:-1])
                or np.any(np.diff(self.shots) > 1)):
            raise ValueError("身体动作时间戳或镜头次序无效")
        if (not (self.valid.any() or self.edited.any()) or np.any(self.filled & self.valid)
                or np.any(self.locked & (~self.valid | self.edited))
                or not np.array_equal(self.valid, self.confidence > 0)
                or self.confidence.min() < 0 or self.confidence.max() > 1
                or self.points[..., 2].min() < 0 or self.points[..., 2].max() > 1
                or self.points.min() < -1e6 or self.points.max() > 1e6):
            raise ValueError("身体动作有效帧、置信度或观测点无效")
        if (self.degrees.min() < -180 or self.degrees.max() > 180
                or np.abs(self.shape).max() > 3 or np.abs(self.translation).max() > 1e4
                or np.abs(self.expression).max() > 1e5):
            raise ValueError("身体动作角度、表情、体型或位置超出范围")
        if type(self.meta) is not dict or self.meta:
            _depth_settings(self.meta)
        if ((self.joint_source is not None and np.any(self.joint_source > 3)) or
                (self.depth_confidence is not None and
                 (self.depth_confidence.min() < 0 or self.depth_confidence.max() > 1))):
            raise ValueError("身体动作观测来源或深度置信度无效")
        if self.camera_motion is not None:
            scale = self.camera_motion[:, 0]
            pan = self.camera_motion[:, 1:]
            if scale.min() < .25 or scale.max() > 4. or np.abs(pan).max() > 4*max(self.width, self.height):
                raise ValueError("身体动作背景缩放或平移超出范围")
        if self.camera_roll is not None:
            if self.camera_motion is None or np.abs(self.camera_roll).max() > np.float32(np.pi):
                raise ValueError("身体动作背景滚转角缺少相机参数或超出范围")
        if self.stance_zoom is not None:
            assumed = self.stance_zoom
            if (self.camera_motion is None or self.meta.get("depth_mode") != "auto" or
                    self.meta.get("focal_px") is not None or
                    (self.camera_motion[assumed, 1:] != 0.).any() or
                    (self.camera_roll is not None and (self.camera_roll[assumed] != 0.).any()) or
                    ((assumed[1:] != assumed[:-1]) & (self.shots[1:] == self.shots[:-1])).any()):
                raise ValueError("原地稳脚变焦标记与相机记录不一致")
        if self.focal_estimate is not None:
            estimate = self.focal_estimate
            edge = max(self.width, self.height)
            if (self.meta.get("depth_mode") != "auto" or self.meta.get("focal_px") is not None
                    or np.any((estimate != 0) & ((estimate < .4*edge) | (estimate > 2.5*edge)))
                    or np.any((estimate[1:] != estimate[:-1]) & (self.shots[1:] == self.shots[:-1]))):
                raise ValueError("身体动作的分镜估计焦距无效")
        keys = _checked_keys(self.depth_keys, n)
        if keys and self.depth_base is None:
            raise ValueError("含深度锚点的动作需要保留原始深度")
        if self.depth_base is not None:
            expected = self.depth_base if not keys else self.depth_base + _offsets(self.times, self.shots, keys)
            if (np.any(np.abs(self.depth_base) > 1.e4) or
                    not np.allclose(expected.astype("f"), self.translation[:, 2], rtol=0., atol=1.e-6)):
                raise ValueError("身体动作的深度锚点与骨盆位置不一致")
        return self

    def save(self, path, progress=None):
        self.validate()
        path = Path(path)
        if path.suffix.lower() != ".npz":
            raise ValueError("保存身体动作请使用 .npz 扩展名")
        content = dict(
            body_v4=np.array([_SCHEMA, len(self), self.width, self.height, self.offset, self.radius], "<i4"),
            clock=np.array([self.fps, self.last_duration], "<f8"),
        )
        if self.source_hint:
            content["source_hint"] = np.frombuffer(bytes.fromhex(self.source_hint), np.uint8)
        content.update({name: getattr(self, name) for name in _FIELDS})
        content.update({name: getattr(self, name) for name in _OPTIONAL if getattr(self, name) is not None})
        if self.meta:
            content["depth_settings"] = np.array([int(self.meta["depth_mode"] == "auto"),
                                                   self.meta["focal_px"] or 0.,
                                                   self.meta["effective_focal_px"]], "<f8")
            if self.meta.get("source_content_sha256"):
                content["source_content_sha256"] = np.frombuffer(
                    bytes.fromhex(self.meta["source_content_sha256"]), np.uint8)
        if self.depth_keys:
            pins = np.zeros((len(self), 2), "<f8")
            for index, value in self.depth_keys.items():
                pins[index] = [1., value]
            content["depth_keys"] = pins
        with atomic(path) as tmp:
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for index, (key, array) in enumerate(content.items()):
                    if progress:
                        progress(index, len(content), "正在保存身体动作")
                    with z.open(key + ".npy", "w") as f:
                        np.lib.format.write_array(f, np.ascontiguousarray(array), allow_pickle=False)
            if progress:
                progress(len(content), len(content), "已完成动作写入")
        return path

    @classmethod
    def load(cls, path, progress=None):
        path = Path(path)
        if path.stat().st_size > 300 * 1024**2:
            raise ValueError("身体动作文件超过容量范围")
        try:
            with zipfile.ZipFile(path) as z:
                keys = {"body_v4", "clock", *_FIELDS}
                keys.update(k for k in (*_OPTIONAL, "depth_keys", "depth_settings",
                                        "source_hint", "source_content_sha256")
                            if k + ".npy" in z.namelist())
                if (len(z.infolist()) != len(keys) or set(z.namelist()) != {k + ".npy" for k in keys}
                        or any(i.compress_type not in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED) or
                               i.flag_bits & 1 for i in z.infolist())):
                    raise ValueError("请选择由 GNM Studio 保存的身体动作 NPZ")
                schema, n, width, height, offset, radius = _read(z, "body_v4", _HEADER, 1).tolist()
                fps, last_duration = _read(z, "clock", _CLOCK, 1).tolist()
                hint = _read(z, "source_hint", _HINT, 1).tobytes().hex() if "source_hint" in keys else ""
                if schema != _SCHEMA or not 1 <= n <= MAX_FRAMES:
                    raise ValueError("身体动作版本或帧数无效")
                fields = {}
                arrays = {**_FIELDS, **{key: spec for key, spec in _OPTIONAL.items() if key in keys}}
                for index, (key, spec) in enumerate(arrays.items()):
                    if progress:
                        progress(index, len(arrays), "正在验证身体动作")
                    fields[key] = _read(z, key, spec, n)
                if "depth_settings" in keys:
                    mode, focal, effective = _read(z, "depth_settings", _LENS, n).tolist()
                    if mode not in (0., 1.):
                        raise ValueError("身体动作的深度模式无效")
                    fields["meta"] = dict(depth_mode="auto" if mode else "fixed", focal_px=focal or None,
                                          effective_focal_px=effective)
                if "source_content_sha256" in keys:
                    if "meta" not in fields:
                        raise ValueError("身体动作缺少解算设置")
                    digest = _read(z, "source_content_sha256", _HINT, n)
                    fields["meta"]["source_content_sha256"] = digest.tobytes().hex()
                if "depth_keys" in keys:
                    rows = _read(z, "depth_keys", _DEPTH_KEYS, n)
                    if (not np.isfinite(rows).all() or not np.isin(rows[:, 0], [0., 1.]).all()
                            or np.any(rows[rows[:, 0] == 0., 1] != 0)):
                        raise ValueError("身体动作深度锚点格式无效")
                    fields["depth_keys"] = {int(i): float(rows[i, 1]) for i in np.flatnonzero(rows[:, 0])}
        except (zipfile.BadZipFile, EOFError, KeyError, OverflowError, zlib.error) as exc:
            raise ValueError("身体动作无法读取，请检查文件完整性") from exc
        return cls(**fields, width=width, height=height, offset=offset, radius=radius,
                   fps=fps, last_duration=last_duration, source_hint=hint).validate()


class StageCache:
    """Cache one bind pose across preview frames, never store a clip of meshes."""

    def __init__(self, model, pose):
        from . import body

        self.model = model
        self.neutral = pose.copy()
        identity = body.identity_coefficients(model, pose)
        self.vertices = model.vertex_positions_bind_pose(identity, pose.expression)
        self.joints = model.joint_positions_bind_pose(identity)
        self.uv = self.key = self.value = None

    def evaluate(self, model, pose):
        if (model is not self.model or not np.array_equal(pose.shape, self.neutral.shape)
                or not np.array_equal(pose.expression, self.neutral.expression)):
            raise ValueError("身体角色已更改，请重新载入动作")
        pose.validate()
        key = pose.degrees.tobytes()
        if key != self.key:
            zero = np.zeros(3, dtype="f")
            angles = np.deg2rad(pose.degrees)
            vertices = self.vertices
            if model.pose_correctives_regressor is not None:
                vertices = vertices + model.compute_pose_correctives(angles)
            v = model.vertex_positions_world(vertices, self.joints, angles, zero)
            j = model.joint_transforms_world(self.joints, angles, zero)[:, :3, 3]
            if not np.isfinite(v).all() or not np.isfinite(j).all():
                raise ValueError("动作几何异常")
            self.key = key
            self.value = v, j
        return self.value

    def atlas(self):
        if self.uv is None:
            from .body import atlas_uv
            self.uv = atlas_uv(self.model)
        return self.uv

    def stage(self, motion):
        extent = self.vertices.max(axis=0) - self.vertices.min(axis=0)
        span = float(max(extent[1], 1.25))
        low = motion.translation.min(axis=0)
        high = motion.translation.max(axis=0)
        middle = (low + high) * .5
        middle[1] = self.vertices[:, 1].min() + .54 * span + max(0., float(high[1])) * .5
        width = 1.15 * span + float(_xz(high - low))
        height = 1.27 * span + max(0., float(high[1])) + max(0., float(-low[1]) - .65)
        return middle, (width, height)


def _xz(vector):
    return np.hypot(vector[0], vector[2])

