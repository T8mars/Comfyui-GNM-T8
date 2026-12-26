"""GNM Body v4: bone-local posing, meshes and editable UV atlases."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np

from . import render
from .gltf import binary_scene
from .takes import SHAPES, atomic


# Positions in the top-left-origin 4 × 2 atlas, matching the seven Body UDIMs.
TILE_NAMES = ("皮肤", "左眼内部", "左眼外层", "右眼内部", "右眼外层", "牙齿牙龈", "舌头")


@dataclass
class Pose:
    degrees: np.ndarray
    shape: np.ndarray
    expression: np.ndarray

    @classmethod
    def neutral(cls, model):
        if (model.num_joints, model.identity_dim, model.expression_dim) != (64, 352, 383):
            raise ValueError("请加载 v4 的 gnm_body.npz")
        return cls(np.zeros((64, 3), "f"), np.zeros(352, "f"), np.zeros(383, "f"))

    def copy(self):
        return Pose(self.degrees.copy(), self.shape.copy(), self.expression.copy())

    def validate(self):
        for key, shape, limit in (("degrees", (64, 3), 180), ("shape", (352,), 3),
                                  ("expression", (383,), None)):
            a = getattr(self, key)
            if (not isinstance(a, np.ndarray) or a.shape != shape or a.dtype.kind != "f"
                    or not np.isfinite(a).all() or (limit is not None and np.abs(a).max() > limit)):
                raise ValueError("无效姿势字段 " + key)

    def save(self, path):
        self.validate()
        with atomic(path) as tmp:
            tmp.write_text(json.dumps(dict(schema="gnm-body-4.0/1", degrees=self.degrees.tolist(),
                                           shape=self.shape.tolist(), expression=self.expression.tolist()),
                                      allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path, model):
        path = Path(path)
        if path.stat().st_size > 1024**2:
            raise ValueError("Body 姿势文件过大")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        pose = cls.neutral(model)
        if not isinstance(data, dict) or data.get("schema") != "gnm-body-4.0/1":
            raise ValueError("不是 Body v4 姿势文件")
        for key in ("degrees", "shape", "expression"):
            try:
                values = np.asarray(data[key])
                if values.dtype.kind not in "iuf":
                    raise ValueError(key)
                with np.errstate(over='ignore', invalid='ignore'):
                    setattr(pose, key, values.astype(np.float32))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("无效姿势字段 " + key) from exc
        pose.validate()
        return pose


def opposite_joint(model, index):
    """Return the paired joint, or the same index for an axial joint."""
    name = model.joint_names[index]
    if name.startswith('left_'):
        return model.joint_names.index('right_' + name[5:])
    if name.startswith('right_'):
        return model.joint_names.index('left_' + name[6:])
    return index


def mirror_pose(model, pose, selected=None):
    """Reflect joint rotations in the sagittal plane, keeping the same identity."""
    pose.validate()
    if selected is None:
        source = np.arange(len(model.joint_names))
    elif not 0 <= selected < len(model.joint_names) or opposite_joint(model, selected) == selected:
        raise ValueError("请选择有左右配对的关节")
    else:
        source = [selected]
    target = [opposite_joint(model, i) for i in source]
    # Axis-angle vectors are axial. For an X reflection P, use det(P) P on
    # world-aligned vectors, then convert into the target bone's local frame.
    world = model.bone_aligned_to_world_aligned_rotations(pose.degrees.astype(float))
    mirrored = np.zeros_like(world)
    mirrored[target] = world[source] * [1, -1, -1]
    local = model.world_aligned_to_bone_aligned_rotations(mirrored)[target]
    # Keep an equivalent rotation in the editable range even when the original
    # vector has a norm above 180 degrees. Never clip a rotated component.
    wrap = np.abs(local).max(axis=1) > 180
    local[wrap] *= 1 - 360 / np.linalg.norm(local[wrap], axis=1, keepdims=True)
    result = pose.copy()
    result.degrees[target] = local
    result.validate()
    return result


def _array_header(data, info):
    fmt = np.lib.format
    version = fmt.read_magic(data)
    if version not in ((1, 0), (2, 0)):
        raise ValueError("不支持的表演数组版本")
    read = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    shape, column_major, dtype = read(data)
    if (dtype.hasobject or math.prod(shape) * dtype.itemsize != info.file_size - data.tell()
            or any(size < 0 for size in shape)):
        raise ValueError("表演数组大小或类型不正确")
    return shape, column_major, dtype


def read_expression(path, frame=None):
    """Read one zero-based frame without loading the entire mesh/landmark track."""
    expected = {name + '.npy' for name in (*SHAPES, 'manifest')}
    try:
        with zipfile.ZipFile(path) as archive:
            if (len(archive.infolist()) != len(expected) or set(archive.namelist()) != expected
                    or archive.getinfo('manifest.npy').file_size > 32 * 1024**2
                    or sum(i.file_size for i in archive.infolist()) > 3 * 1024**3):
                raise ValueError("表演文件结构异常或过大")
            info = archive.getinfo('manifest.npy')
            with archive.open(info) as data:
                shape, _, dtype = _array_header(data, info)
                if shape or dtype.kind != 'U':
                    raise ValueError("表演参数清单无效")
                manifest = json.loads(np.frombuffer(data.read(), dtype=dtype).item())
                meta = manifest.get('meta', {}) if isinstance(manifest, dict) else {}
                if (not isinstance(meta, dict) or meta.get('version') != '4.0'
                        or meta.get('variant') != 'head' or manifest.get('schema') != 1):
                    raise ValueError("请选择 Head v4 的表演 NPZ")
            info = archive.getinfo('valid.npy')
            with archive.open(info) as data:
                shape, _, dtype = _array_header(data, info)
                if len(shape) != 1 or not 0 < shape[0] <= 200000 or dtype.kind != 'b':
                    raise ValueError("有效帧索引损坏")
                valid = np.frombuffer(data.read(), dtype=dtype)
                if frame is None:
                    if not valid.any():
                        raise ValueError("表演里没有有效帧")
                    frame = int(valid.argmax())
                if not isinstance(frame, (int, np.integer)) or not 0 <= frame < len(valid):
                    raise ValueError(f"表演帧号应在 1 到 {len(valid)} 之间")
                if not valid[frame]:
                    raise ValueError(f"表演第 {frame+1} 帧无效，请先修补或改用其他帧")
            info = archive.getinfo('expression.npy')
            with archive.open(info) as data:
                shape, column_major, dtype = _array_header(data, info)
                if shape != (len(valid), 383) or dtype.kind != 'f':
                    raise ValueError("Head 表情数组损坏")
                stride = dtype.itemsize
                offset = data.tell()
                if column_major:
                    chunks = []
                    for j in range(383):
                        data.seek(offset + (j*len(valid) + frame)*stride)
                        chunks.append(data.read(stride))
                    raw = b''.join(chunks)
                else:
                    data.seek(offset + frame*383*stride)
                    raw = data.read(383*stride)
                with np.errstate(over='ignore', invalid='ignore'):
                    values = np.frombuffer(raw, dtype=dtype).astype('f')
                if len(values) != 383 or not np.isfinite(values).all():
                    raise ValueError("表演帧包含无效表情数值")
                return int(frame), values
    except (zipfile.BadZipFile, EOFError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("无法读取表演，请检查 NPZ 文件是否完整") from exc


def identity_coefficients(model, pose):
    """The 61 scale coefficients are length deltas. Expose these as marginal sigmas."""
    pose.validate()
    identity = pose.shape.copy()
    skeletal = [i for i, key in enumerate(model.identity_names) if key.startswith("skel_")]
    identity[skeletal] *= np.linalg.norm(model.skeletal_pca_mapping, axis=0)
    return identity


def geometry(model, pose):
    identity = identity_coefficients(model, pose)
    angles = np.deg2rad(pose.degrees)
    zero = np.zeros(3, "f")
    vertices = model(identity=identity, expression=pose.expression, rotations=angles, translation=zero)
    joints = model.joint_transforms_world(model.joint_positions_bind_pose(identity),
                                          angles, zero)[:, :3, 3]
    if not np.isfinite(vertices).all() or not np.isfinite(joints).all():
        raise ValueError("当前姿势无法生成有效几何")
    return vertices, joints


class PreviewGeometry:
    """One pose per editor. Changing view or selection never re-evaluates the rig."""
    def __init__(self):
        self._model = self._key = self._value = self._uv = None

    def evaluate(self, model, pose):
        pose.validate()
        key = tuple((a.dtype.str, a.tobytes()) for a in (pose.degrees, pose.shape, pose.expression))
        if self._model is not model or self._key != key:
            self._value = geometry(model, pose)
            if self._model is not model:
                self._uv = None
            self._model, self._key = model, key
        return self._value

    def atlas(self):
        if self._uv is None:
            self._uv = atlas_uv(self._model)
        return self._uv


def preview(model, pose, width, height, yaw=0, pitch=0, zoom=1, mode="clay", selected=-1,
            *, focus=-1, cache=None, texture=None, supersample=1, framing=None):
    """Frame bounds in perspective. View manipulations never change exported geometry."""
    if type(supersample) is not int or supersample not in (1, 2):
        raise ValueError("全身预览的采样倍数应为 1 或 2")
    if not (0 < width <= 16384 and 0 < height <= 16384
            and width * height * supersample**2 <= 64000000
            and 0 < zoom <= 20 and -1 <= selected < 64 and -1 <= focus < 64):
        raise ValueError("预览大小、倍率或关节索引无效")
    v, joints = cache.evaluate(model, pose) if cache is not None else geometry(model, pose)
    points = np.vstack((v, joints)) * np.float32([1, -1, -1])
    f = 1.7 * max(width, height)
    if framing is None:
        points = render.orbit(points, yaw=yaw, pitch=pitch)
        points -= (points.max(0) + points.min(0)) / 2
        extent = 2 * np.maximum(np.abs(points[:, 0]) / width, np.abs(points[:, 1]) / height)
        points[:, 2] += np.max(f * extent / 0.88 - points[:, 2])
    else:
        # A fixed stage preserves body movement across a clip. Rotating a
        # symmetric basis avoids recentering or zooming at each pose change.
        center, spans, offset = framing
        points += (offset - center) * np.float32([1, -1, -1])
        axes = np.vstack((np.eye(3, dtype="f"), -np.eye(3, dtype="f")))
        points = points @ render.orbit(axes, yaw=yaw, pitch=pitch)[:3]
        points[:, 2] += f * max(spans[0] / width, spans[1] / height)
    K = np.array([[f*zoom, 0, width/2], [0, f*zoom, height/2], [0, 0, 1]], dtype=np.float32)
    if focus >= 0:
        anchor = points[len(v) + focus]
        K[:2, 2] -= f * zoom * anchor[:2] / anchor[2]
    # Composite against the actual stage before area downsampling, including
    # along the silhouette. Keep joint picking and overlays in display pixels.
    camera = K.copy()
    camera[:2] *= supersample
    w, h = width * supersample, height * supersample
    if mode in ("texture", "material"):
        atlas = cache.atlas() if cache is not None else atlas_uv(model)
        pixels = _texture(texture) if texture is not None else _checker()
        image, _ = _textured_view(points[:len(v)], model.triangles, atlas, camera, w, h, pixels,
                                  lit=mode == "material", background=(13, 16, 21))
    else:
        image, mask = render.render(points[:len(v)], model.triangles, camera, w, h, mode,
                                    line_width=supersample)
        image[mask == 0] = (13, 16, 21)
    if supersample > 1:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    q = points[len(v):] @ K.T
    xy = q[:, :2] / q[:, 2:]
    if selected >= 0:
        for i, parent in enumerate(model.joint_parent_indices):
            point = tuple(np.rint(xy[i]).astype(int))
            if parent >= 0:
                cv2.line(image, point, tuple(np.rint(xy[parent]).astype(int)), (46, 150, 147),
                         1, cv2.LINE_AA)
            cv2.circle(image, point, 2, (124, 247, 223), -1, cv2.LINE_AA)
        p = tuple(np.rint(xy[selected]).astype(int))
        cv2.circle(image, p, 7, (255, 171, 86), 2, cv2.LINE_AA)
        cv2.circle(image, p, 3, (255, 171, 86), -1, cv2.LINE_AA)
    return image, xy


def save_view(path, model, pose, *view, **options):
    """Render the submitted pose, material, skeleton and camera to a local PNG."""
    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("视图图片请使用 .png 扩展名")
    texture = options.get("texture")
    source = texture.source if isinstance(texture, ColorAtlas) else texture
    if source is not None and path.resolve() == Path(source).resolve():
        raise ValueError("请另选文件名，避免覆盖当前颜色图集")
    rgb, _ = preview(model, pose, *view, **options)
    with atomic(path) as tmp:
        tmp.write_bytes(_png(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
    return path


def save_mesh(path, model, pose):
    vertices, _ = geometry(model, pose)
    # Shared writer converts camera coordinates back to Y-up. Body starts Y-up.
    return render.save_mesh(path, vertices * np.float32([1, -1, -1]), model.triangles,
                            name="GNM Body")


def atlas_uv(model):
    """Pack seven native face-corner UV tiles into two rows of four square tiles."""
    uv = np.array(model.triangle_uvs_udim, dtype=np.float32, copy=True)
    tiles = np.asarray(model.triangle_udim_tiles).reshape(-1, 1) - 1001
    if (uv.shape != (len(model.triangles), 3, 2) or len(tiles) != len(uv)
            or not len(tiles) or tiles.min() < 0 or tiles.max() > 6):
        raise ValueError("无法识别 Body 贴图分区")
    uv[..., 0] = (uv[..., 0] - tiles + tiles % 4) / 4
    uv[..., 1] = (uv[..., 1] + 1 - tiles // 4) / 2
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        raise ValueError("Body UV 坐标无效")
    return uv


@lru_cache(maxsize=1)
def _checker():
    """A local, non-exported checker for inspecting seams before painting."""
    colors = np.array([[175, 196, 224], [103, 218, 200], [76, 161, 228], [163, 148, 224],
                       [238, 164, 120], [217, 188, 137], [217, 121, 164], [53, 61, 75]], 'f')
    y, x = np.indices((512, 1024), dtype='int16')
    grid = .52 + .48 * ((x // 16 + y // 16) % 2)
    pixels = (colors[y // 256 * 4 + x // 256, ::-1] * grid[..., None]).astype('uint8')
    pixels.flags.writeable = False
    return pixels


def _shade_atlas(v, f, normals, uv, pixels, depth, owner, basis, width, half, lit, selected):
    """Fused CPU UV and light evaluation, bounded to a visible-pixel chunk."""
    coords = np.empty((len(selected), 2), np.float32)
    tones = np.empty((len(selected) if lit else 0, 3), np.float64)
    height_tex, width_tex = pixels.shape[0], pixels.shape[1]
    for k in range(len(selected)):
        pos = selected[k]
        i = owner[pos]
        dx, dy = pos % width - basis[i, 0], pos // width - basis[i, 1]
        a = dx * basis[i, 2] + dy * basis[i, 3]
        b = dx * basis[i, 4] + dy * basis[i, 5]
        c = (1 - a - b) * basis[i, 8]
        a, b = a * basis[i, 6], b * basis[i, 7]
        # The triangle ID selects three distinct UVs at a seam. Positions and
        # smooth normals still use the shared, unsplit vertex indices.
        u = (a*uv[i, 0, 0] + b*uv[i, 1, 0] + c*uv[i, 2, 0]) / depth[pos]
        t = (a*uv[i, 0, 1] + b*uv[i, 1, 1] + c*uv[i, 2, 1]) / depth[pos]
        # Keep OpenCV sampling in both paths. Different cv2 builds use
        # different interpolation precision even with the same INTER_BITS.
        coords[k, 0] = u * width_tex - .5
        coords[k, 1] = (1 - t) * height_tex - .5
        if not lit:
            continue
        i0, i1, i2 = f[i, 0], f[i, 1], f[i, 2]
        x = a*normals[i0, 0] + b*normals[i1, 0] + c*normals[i2, 0]
        y = a*normals[i0, 1] + b*normals[i1, 1] + c*normals[i2, 1]
        z = a*normals[i0, 2] + b*normals[i1, 2] + c*normals[i2, 2]
        length = math.sqrt(x*x + y*y + z*z)
        if length > 1e-20:
            x, y, z = x/length, y/length, z/length
        else:
            x, y, z = 0., 0., -1.
        if x*v[i0, 0] + y*v[i0, 1] + z*v[i0, 2] > 0:
            x = -x
        else:
            y, z = -y, -z
        # Keep unrounded clay lighting until the final color multiplication.
        diffuse = min(1., max(0., (-.48*x + .52*y + .71*z + .18) / 1.18))
        fill = min(1., max(0., .81*x + .24*y + .53*z))
        shine = .075 * min(1., max(0., x*half[0] + y*half[1] + z*half[2])) ** 30
        rim = min(1., max(0., 1-z)) ** 3 * min(1., max(0., .7 + .4*x + .4*y))
        r = .066 + diffuse*.69 + fill*.115 + rim*.18 + shine
        g = .077 + diffuse*.65 + fill*.147 + rim*.23 + shine
        b = .10 + diffuse*.60 + fill*.18 + rim*.30 + shine
        for j, tone in enumerate((r, g, b)):
            tones[k, j] = min(tone, 1.) ** (1/2.2) * 255 / 216
    return coords, tones


def _sample_atlas(pixels, coords, tones):
    rgb = cv2.remap(pixels, coords[None], None, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    values = rgb[0, :, ::-1]
    if tones is not None:
        values = np.rint(values * tones).clip(0, 255).astype('uint8')
    return values


_compiled_shader = None


def _canvas(width, height, background):
    # The material shader writes every visible pixel. Prefill the background
    # once, avoiding an expensive second indexed pass over the silhouette.
    if background is None:
        return np.zeros((width * height, 3), dtype=np.uint8)
    image = np.empty((height, width, 3), dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (width-1, height-1), background, cv2.FILLED)
    return image.reshape(-1, 3)


def _textured_view(vertices, faces, uv, K, width, height, pixels, *, lit=False,
                   backend='auto', background=None):
    """Sample per-corner UVs at visible pixels only, with perspective correction."""
    global _compiled_shader
    v, f = render._geometry(vertices, faces)
    if np.any(v[:, 2] <= 0):
        raise ValueError("请调整机位，使模型位于相机前方")
    if (uv.shape != (len(f), 3, 2) or not np.isfinite(uv).all()
            or pixels.ndim != 3 or pixels.shape[2] != 3 or not pixels.size
            or pixels.dtype != np.uint8):
        raise ValueError("贴图或面角 UV 无效")
    if backend == 'numba' or (backend == 'auto' and len(f) > 500 and _compiled_shader is not False):
        try:
            from .fastpaint import scan
            if not _compiled_shader:
                import numba
                if numba.config.DISABLE_JIT:
                    raise RuntimeError("Numba 已停用")
                disk = __name__ == 'gnmstudio.body' and bool(os.environ.get('NUMBA_CACHE_DIR'))
                _compiled_shader = numba.njit(nogil=True, cache=disk)(_shade_atlas)
            projection = v @ K[:2].T / v[:, 2:3] - .5
            if not np.isfinite(projection).all() or (len(v) and np.abs(projection).max() > 1e15):
                raise ValueError("投影坐标超出范围")
            depth, owner, basis = scan(v, f, projection, width, height)
            normals = render._normals(v, f) if lit else np.empty((0, 3))
            half = np.array([-.48, .52, 1.71])
            half /= np.linalg.norm(half)
            rgb = _canvas(width, height, background)
            visible = owner >= 0
            selected = np.flatnonzero(visible)
            for start in range(0, len(selected), 32000):
                pos = selected[start:start+32000]
                coords, tones = _compiled_shader(v, f, normals, uv, pixels, depth, owner,
                                                  basis, width, half, bool(lit), pos)
                rgb[pos] = _sample_atlas(pixels, coords, tones if lit else None)
            return rgb.reshape(height, width, 3), visible.reshape(height, width)
        except (ValueError, MemoryError):
            raise
        except Exception:
            if backend == 'numba':
                raise
            _compiled_shader = False
    # Preserve distinct UVs on either side of a seam. _setup drops subpixel
    # triangles, so give the rasterizer explicit corner IDs rather than weld.
    corners = np.arange(f.size, dtype=np.int32).reshape(-1, 3)
    kept, boxes, basis = render._setup(v[f.ravel()], corners, K, width, height)
    inv_z, owner = render._raster(boxes, basis, width, height, backend)
    visible = owner >= 0
    image = _canvas(width, height, background)
    selected = np.flatnonzero(visible)
    coords = uv.reshape(-1, 2)
    if lit:
        # Evaluate smooth normals on the original welded mesh, before UV splits.
        normals = render._normals(v, f, compiled=backend != 'numpy')[f.ravel()]
        light = np.array([-.48, .52, .71])
    tex_h, tex_w = pixels.shape[:2]
    # cv2.remap requires each dimension to fit a signed short.
    for start in range(0, len(selected), 32000):
        pos = selected[start:start+32000]
        ids = owner[pos]
        weights = render._barycentric(basis, ids, pos % width, pos // width)
        sample = np.zeros((len(pos), 2))
        if lit:
            shading = np.zeros((len(pos), 3))
        for j, w in enumerate(weights):
            adjusted = (w * basis[ids, 6+j])[:, None]
            sample += coords[kept[ids, j]] * adjusted
            if lit:
                shading += normals[kept[ids, j]] * adjusted
        sample /= inv_z[pos, None]
        sample[:, 0] = sample[:, 0] * tex_w - .5
        sample[:, 1] = (1 - sample[:, 1]) * tex_h - .5
        tone = None
        if lit:
            normal = render._unit(shading)
            outward = v[f.ravel()[kept[ids, 0]]]
            normal[np.einsum('ij,ij->i', normal, outward) > 0] *= -1
            tone = render._clay(normal * render._GL, light) / 216
        image[pos] = _sample_atlas(pixels, sample.astype('f'), tone)
    return image.reshape(height, width, 3), visible.reshape(height, width)


@dataclass(frozen=True, eq=False)
class ColorAtlas:
    """A decoded texture snapshot shared by viewport and export until replaced."""
    source: Path | None
    pixels: np.ndarray

    @classmethod
    def load(cls, path):
        pixels = _texture(path)
        pixels.flags.writeable = False
        return cls(Path(path), pixels)

    def save(self, path):
        path = Path(path)
        if path.suffix.lower() != ".png":
            raise ValueError("请使用 .png 扩展名保存图集")
        with atomic(path) as tmp:
            tmp.write_bytes(_png(self.pixels))
        return ColorAtlas(path, self.pixels)


def _tile_view(pixels, tile):
    if not isinstance(tile, (int, np.integer)) or not 0 <= tile < len(TILE_NAMES):
        raise ValueError("无效的 Body 图集分区")
    h, w = pixels.shape[:2]
    if w % 4 or w != h*2:
        raise ValueError("分区合成要求图集宽度为 4 的倍数，宽高比为 2∶1")
    side = w // 4
    row, col = divmod(tile, 4)
    return pixels[row*side:(row+1)*side, col*side:(col+1)*side]


@dataclass(frozen=True, eq=False)
class TileBackup:
    """Only retain one affected square for undo, even on an 8192-pixel atlas."""
    tile: int
    previous: np.ndarray | None
    source: Path | None

    def restore(self, texture):
        if self.previous is None:
            return None
        pixels = texture.pixels.copy()
        _tile_view(pixels, self.tile)[:] = self.previous
        pixels.flags.writeable = False
        return ColorAtlas(self.source, pixels)


def replace_tile(texture, tile, path):
    """Compose one native UDIM region from a square tile or a matching atlas."""
    incoming = _decode(path, tile=True)
    h, w = incoming.shape[:2]
    if h != w:
        incoming = _tile_view(incoming, tile).copy()
    if texture is None:
        side = min(incoming.shape[0], 2048)
        pixels = np.full((side*2, side*4, 3), 219, np.uint8)
    else:
        pixels = texture.pixels.copy()
    region = _tile_view(pixels, tile)
    backup = TileBackup(tile, None if texture is None else region.copy(),
                        None if texture is None else texture.source)
    if incoming.shape != region.shape:
        side = region.shape[0]
        method = cv2.INTER_AREA if incoming.shape[0] > side else cv2.INTER_LINEAR
        incoming = cv2.resize(incoming, (side, side), interpolation=method)
    region[:] = incoming
    pixels.flags.writeable = False
    return ColorAtlas(None, pixels), backup


def _texture(texture):
    """Decode the RGB atlas only after checking its dimensions."""
    if isinstance(texture, ColorAtlas):
        return texture.pixels
    if not texture:
        return np.full((1024, 2048, 3), 219, dtype=np.uint8)
    return _decode(texture)


def _decode(texture, *, tile=False):
    from PIL import Image
    try:
        with Image.open(texture, formats=["PNG", "JPEG"]) as source:
            w, h = source.size
            if tile and not ((w == h and w <= 4096) or (w == 2*h and w <= 8192)):
                raise ValueError("请选择方形分区图（最大 4096 边长）或完整的 2∶1 图集")
            if not tile and (w != 2 * h or w > 8192):
                raise ValueError("请按模板选择宽高比 2:1、最大 8192 × 4096 的贴图")
            return cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("无法打开颜色贴图，请选择有效的 PNG 或 JPEG 文件") from exc


def _png(image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError("贴图编码失败")
    return data.tobytes()


def save_textured_glb(path, model, pose, texture):
    """Embed a local RGB atlas in a static glTF, preserving face-corner UV seams."""
    source = texture.source if isinstance(texture, ColorAtlas) else texture
    if not texture or (source is not None and Path(source).resolve() == Path(path).resolve()):
        raise ValueError("请选择贴图文件，并将 GLB 写入新位置")
    pixels = _texture(texture)
    vertices, _ = geometry(model, pose)
    vertices, faces = render._geometry(vertices, model.triangles)
    normals = render._normals(vertices, faces)
    uv = atlas_uv(model).reshape(-1, 2)
    # OBJ UVs start at the lower left, glTF texture coordinates at the upper left.
    uv[:, 1] = 1 - uv[:, 1]
    # A glTF index addresses the whole vertex, unlike OBJ's separate position
    # and texture indices. Split only vertices whose UV corners differ.
    corners = np.column_stack((faces.ravel().astype("u4"), uv.view("u4")))
    _, first, indices = np.unique(corners, axis=0, return_index=True, return_inverse=True)
    ids = faces.ravel()[first]
    with binary_scene(path, "GNM Body") as scene:
        attrs = dict(POSITION=scene.write(vertices[ids].astype("<f4")),
                     NORMAL=scene.write(normals[ids].astype("<f4")),
                     TEXCOORD_0=scene.write(uv[first].astype("<f4"), 'VEC2'))
        ix = scene.write(indices.astype("<u4").ravel(), "SCALAR", 34963)
        scene.image(_png(pixels))
        scene.mesh["primitives"].append(dict(attributes=attrs, indices=ix, material=0))
        scene.doc["materials"] = [dict(name="Body", doubleSided=True,
            pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),
                                      metallicFactor=0, roughnessFactor=0.72))]
    return Path(path)


def save_atlas(folder, model, pose, texture=None):
    """Export an OBJ package without welding UV seams; publish into a new directory."""
    folder = Path(folder)
    if folder.exists():
        raise FileExistsError(f"请另选未使用的文件夹名，已存在 {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    pixels = _texture(texture)
    v, _ = geometry(model, pose)
    uv = atlas_uv(model)
    faces = np.asarray(model.triangles, dtype=np.int32)
    h, w = pixels.shape[:2]
    guide = np.zeros((h, w), dtype=np.uint8)
    corners = np.rint((uv * [1, -1] + [0, 1]) * [w-1, h-1]).astype(np.int32)
    cv2.polylines(guide, list(corners), True, 255, 1, cv2.LINE_AA)
    with tempfile.TemporaryDirectory(dir=folder.parent) as parent:
        tmp = Path(parent) / "mesh"
        tmp.mkdir()
        for name, image in (("basecolor.png", pixels), ("uv_guide.png", guide)):
            (tmp / name).write_bytes(_png(image))
        (tmp / "body.mtl").write_text("newmtl Body\nKd 1 1 1\nmap_Kd basecolor.png\n", "ascii")
        with (tmp / "body.obj").open("wb") as handle:
            handle.write(b"mtllib body.mtl\no GNM_Body\n")
            np.savetxt(handle, v, fmt="v %.9g %.9g %.9g")
            np.savetxt(handle, uv.reshape(-1, 2), fmt="vt %.9g %.9g")
            handle.write(b"usemtl Body\ns 1\n")
            indices = np.empty((len(faces), 6), dtype=np.int32)
            indices[:, ::2] = faces + 1
            indices[:, 1::2] = np.arange(1, faces.size+1).reshape(-1, 3)
            np.savetxt(handle, indices, fmt="f %d/%d %d/%d %d/%d")
        tmp.rename(folder)
    return folder / "body.obj"
