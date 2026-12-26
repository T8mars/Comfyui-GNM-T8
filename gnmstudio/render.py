"""Offline GNM camera-space rasterizer and static mesh exporters.

GNM uses metres, +X right, +Y down, +Z forward, pixel centres (x+.5,y+.5).
Normal RGB and exported geometry use +X right, +Y up, +Z toward the viewer.
The normal pass can reverse G with flip_y. No OpenGL context is required.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import tempfile

import cv2
import numpy as np


MODES = ("clay", "depth", "normal", "wire", "overlay", "points", "contour", "mask")
REGIONS = ("head", "eyes", "mouth", "left_eye", "right_eye")
_GL = np.array([1, -1, -1], dtype=np.float32)
_CHUNK = 131072


def _geometry(vertices, faces):
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("顶点必须是有限的 N×3 坐标")
    if (f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu"
            or (f.size and (f.min() < 0 or f.max() >= len(v)))):
        raise ValueError("三角面必须是有效的 F×3 顶点索引")
    return v, f.astype(np.int32, copy=False)


def orbit(vertices, yaw=0, pitch=0, roll=0, zoom=1.0):
    """Turn a head about its bounding-box centre. Positive = right, down, clockwise."""
    v = np.asarray(vertices)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("顶点必须是有限的 N×3 坐标")
    if not np.isfinite([yaw, pitch, roll, zoom]).all() or zoom <= 0:
        raise ValueError("旋转角度必须有限，缩放倍数必须大于零")
    if not len(v) or (yaw == pitch == roll == 0 and zoom == 1):
        return v.copy()
    y, p, r = np.deg2rad([-yaw, pitch, roll])
    sy, sp, sr = np.sin([y, p, r])
    cy, cp, cr = np.cos([y, p, r])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    centre = (v.min(0).astype(np.float64) + v.max(0)) * 0.5
    out = (v - centre) @ (rz @ rx @ ry).T * zoom + centre
    return out.astype(np.result_type(v.dtype, np.float32), copy=False)


def _unit(a):
    length = np.sqrt(np.einsum("ij,ij->i", a, a))
    a /= np.maximum(length[:, None], 1e-20)
    a[length <= 1e-20] = (0, 0, -1)
    return a


_fast_normals = None


def _normals(v, f, *, compiled=True):
    """Area-weighted smooth normals. The original winding is preserved for export."""
    global _fast_normals
    if (compiled and _fast_normals is not False and len(f)>500
            and v.ndim==2 and v.shape[1]==3 and v.dtype in (np.float32,np.float64)
            and f.ndim==2 and f.shape[1]==3 and f.dtype.kind in "iu"
            and f.min()>=0 and f.max()<len(v)):
        try:
            if _fast_normals is None:
                from .fastpaint import normal_sums
                _fast_normals = normal_sums
            return _unit(_fast_normals(v, f))
        except MemoryError:
            raise
        except Exception:
            _fast_normals = False
    a, b, c = (v[i] for i in f.T)
    n = np.cross(b - a, c - a)
    out = np.zeros_like(v)
    for i in f.T:
        for j in range(3):
            out[:, j] += np.bincount(i, n[:, j], minlength=len(v))
    return _unit(out)


def _weights(groups, region, size):
    if region == "head":
        return None
    names = {
        "left_eye": ("left_eye", "left_orbital_region", "left_eye_region", "left_eyelid", "left_eyelids"),
        "right_eye": ("right_eye", "right_orbital_region", "right_eye_region", "right_eyelid", "right_eyelids"),
        "mouth": ("mouth", "mouth_region", "mouth_sock", "lips", "upper_lip", "lower_lip",
                  "upper_lip_region", "lower_lip_region", "upper_teeth_and_gums",
                  "lower_teeth_and_gums", "upper_teeth", "lower_teeth", "teeth", "gums", "tongue"),
    }
    names["eyes"] = names["left_eye"] + names["right_eye"] + ("eyes", "eye_interiors", "eye_exteriors")
    weights = np.zeros(size, dtype=np.float32)
    selected = [k for k in names[region] if groups is not None and k in groups]
    if not selected:
        raise ValueError(f"模型未提供 {region} 的局部顶点组")
    for name in selected:
        values = np.asarray(groups[name], dtype=np.float32).reshape(-1)
        if len(values) != size or not np.isfinite(values).all():
            raise ValueError(f"无效顶点权重 {name}，预期长度 {size}")
        np.maximum(weights, values, out=weights)
    return np.minimum(weights, 1)


def _clip(v, f, attributes, near):
    """Clip straddling triangles before division, interpolating vertex attributes."""
    inside = v[:, 2] >= near
    if inside.all():
        return v, f, attributes
    count = inside[f].sum(axis=1)
    kept = f[count == 3]
    extra, new_faces = [], []
    data = np.column_stack((v, attributes))
    for tri in f[(count > 0) & (count < 3)]:
        poly = []
        for i, j in zip((tri[2], tri[0], tri[1]), tri):
            if inside[i] != inside[j]:
                a, b = data[i], data[j]
                t = (near - a[2]) / (b[2] - a[2])
                poly.append(len(v) + len(extra))
                extra.append(a + t * (b - a))
            if inside[j]:
                poly.append(j)
        for i in range(1, len(poly) - 1):
            new_faces.append((poly[0], poly[i], poly[i + 1]))
    if not extra:
        return v, kept, attributes
    data = np.vstack((data, extra))
    return data[:, :3], np.vstack((kept, np.int32(new_faces))), data[:, 3:]


def _setup(v, f, K, width, height):
    # Screen-space affine barycentrics u, v, 1-u-v. Reciprocal Z is affine too.
    proj = v @ K[:2].T / v[:, 2:3] - 0.5
    xy = proj[f]
    lo = np.ceil(xy.min(1)).clip((0, 0), (width, height)).astype(np.int32)
    hi = np.floor(xy.max(1)).clip((-1, -1), (width - 1, height - 1)).astype(np.int32)
    x, y = xy[:, 2].T
    a, b = (xy[:, 0] - xy[:, 2]).T
    c, d = (xy[:, 1] - xy[:, 2]).T
    det = a * d - b * c
    valid = (np.abs(det) > 1e-12) & np.all(lo <= hi, axis=1)
    det[~valid] = 1.0
    basis = np.column_stack((x, y, d / det, -c / det, -b / det, a / det,
                             1.0 / v[f, 2]))
    return f[valid], np.column_stack((lo, hi))[valid], basis[valid]


def _barycentric(B, ids, x, y):
    dx = x - B[ids, 0]
    dy = y - B[ids, 1]
    u = dx * B[ids, 2] + dy * B[ids, 3]
    v = dx * B[ids, 4] + dy * B[ids, 5]
    return u, v, 1.0 - u - v


def _raster_numpy(boxes, B, width, depth, owner):
    """Bounded memory even when a single projected triangle fills a 4K frame."""
    span = (boxes[:, 2] - boxes[:, 0] + 1).astype(np.int64)
    ends = np.cumsum(span * (boxes[:, 3] - boxes[:, 1] + 1))
    for start in range(0, int(ends[-1]), _CHUNK):
        stop = min(int(ends[-1]), start + _CHUNK)
        first = int(ends.searchsorted(start, side="right"))
        last = int(ends.searchsorted(stop))
        bounds = ends[first:last + 1]
        sizes = np.diff(bounds, prepend=start)
        sizes[-1] -= bounds[-1] - stop
        ids = np.repeat(np.arange(first, last + 1, dtype=np.int32), sizes)
        j = np.arange(start, stop) - ends[ids]
        x = boxes[ids, 0] + j % span[ids]
        y = boxes[ids, 3] + 1 + j // span[ids]
        u, v, w = _barycentric(B, ids, x, y)
        inside = (u >= -1e-10) & (v >= -1e-10) & (w >= -1e-10)
        pix = y[inside] * width + x[inside]
        ids = ids[inside]
        z = u[inside] * B[ids, 6] + v[inside] * B[ids, 7] + w[inside] * B[ids, 8]
        better = z > depth[pix]
        np.maximum.at(depth, pix, z)
        winner = better & (depth[pix] == z)
        # A shared edge has equal depth. In this case the first face wins.
        owner[pix[winner][::-1]] = ids[winner][::-1]


def _raster_loop(boxes, B, width, depth, owner):
    for i in range(len(boxes)):
        x0, y0, x1, y1 = boxes[i]
        ox, oy, a, b, c, d, za, zb, zc = B[i]
        for y in range(y0, y1 + 1):
            dy = y - oy
            for x in range(x0, x1 + 1):
                dx = x - ox
                u = dx * a + dy * b
                v = dx * c + dy * d
                w = 1.0 - u - v
                if u >= -1e-10 and v >= -1e-10 and w >= -1e-10:
                    z = u * za + v * zb + w * zc
                    pix = y * width + x
                    if z > depth[pix]:
                        depth[pix] = z
                        owner[pix] = i


_compiled = None
_fast_paint = None


def _raster(boxes, B, width, height, backend):
    global _compiled
    depth = np.zeros(width * height, dtype=np.float64)
    owner = np.full(width * height, -1, dtype=np.int32)
    if not len(boxes):
        return depth, owner
    if backend == "numba" or (backend == "auto" and len(boxes) > 500 and _compiled is not False):
        try:
            if _compiled is None or _compiled is False:
                import numba
                _compiled = numba.njit(nogil=True, cache=False)(_raster_loop)
            _compiled(boxes, B, width, depth, owner)
            return depth, owner
        except Exception:
            if backend == "numba":
                raise
            # Some portable Python builds have a partial Numba/LLVM installation.
            _compiled = False
            depth.fill(0)
            owner.fill(-1)
    _raster_numpy(boxes, B, width, depth, owner)
    return depth, owner


def _clay(normal, light):
    """Soft key, cool fill, edge and a broad highlight in viewer coordinates."""
    x, y, z = normal.T
    diffuse = np.clip((x*light[0] + y*light[1] + z*light[2] + 0.18) / 1.18, 0, 1)
    fill = np.clip(0.81*x + 0.24*y + 0.53*z, 0, 1)
    half = light + np.array([0, 0, 1])
    half /= max(1e-8, np.linalg.norm(half))
    shine = np.clip(x*half[0] + y*half[1] + z*half[2], 0, 1) ** 30
    rim = np.clip(1 - z, 0, 1) ** 3 * np.clip(0.7 + 0.4*x + 0.4*y, 0, 1)
    linear = (np.array([0.066, 0.077, 0.10])
              + diffuse[:, None] * [0.69, 0.65, 0.60]
              + fill[:, None] * [0.115, 0.147, 0.18]
              + rim[:, None] * [0.18, 0.23, 0.30] + 0.075*shine[:, None])
    return np.power(np.clip(linear, 0, 1), 1/2.2) * 255


def _paint(v, f, K, width, height, mode, weights, near, depth_range, flip_y,
           backend, light, line_width, pool=None):
    global _fast_paint
    shading = mode in ("clay", "normal", "overlay")
    attributes = _normals(v, f, compiled=backend!="numpy") if shading else np.empty((len(v), 0))
    if weights is not None:
        attributes = np.column_stack((attributes, weights))
    v, f, attributes = _clip(v, f, attributes, near)
    # Referenced vertices are all in front of the clipping plane.
    v = v.copy()
    v[:, 2] = np.maximum(v[:, 2], near)
    if backend == "numba" or (backend == "auto" and len(f)>500 and _fast_paint is not False):
        try:
            if not _fast_paint:
                from .fastpaint import paint
                _fast_paint = paint
            return _fast_paint(v, f, attributes, K, width, height, mode, weights is not None,
                               depth_range, flip_y, light, line_width, pool=pool)
        except (ValueError, MemoryError):
            raise
        except Exception:
            if backend == "numba":
                raise
            _fast_paint = False
    f, boxes, B = _setup(v, f, K, width, height)
    inv_z, owner = _raster(boxes, B, width, height, backend)
    visible = (owner >= 0).reshape(height, width)
    mask = visible.astype(np.float32)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    if not visible.any():
        return rgb, mask, visible
    pix = np.flatnonzero(visible)
    flat = rgb.reshape(-1, 3)
    if mode == "depth":
        metres = 1 / inv_z[pix]
        front, back = depth_range if depth_range is not None else (metres.min(), metres.max())
        if back - front < 1e-10:
            flat[pix] = 128
        else:
            tone = np.clip((back - metres) / (back - front), 0, 1)
            flat[pix] = np.rint(tone * 255).astype(np.uint8)[:, None]
    elif mode == "contour":
        eroded = cv2.erode(visible.view(np.uint8), np.ones((3, 3), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
        rgb[visible & (eroded == 0)] = 255
    if not shading and weights is None and mode != "wire":
        return rgb, mask, visible
    if mode == "wire":
        gradient = np.stack((B[:, 2:4], B[:, 4:6], B[:, 2:4] + B[:, 4:6]), axis=1)
        altitudes = 1 / np.maximum(np.linalg.norm(gradient, axis=2), 1e-20)
    for start in range(0, len(pix), _CHUNK):
        p = pix[start:start + _CHUNK]
        ids = owner[p]
        bary = _barycentric(B, ids, p % width, p // width)
        if mode == "wire":
            # Distance in pixels to the nearest edge of the *visible* triangle.
            dist = np.minimum.reduce([b * altitudes[ids, j] for j, b in enumerate(bary)])
            alpha = np.clip(0.5 + 0.5 * line_width - dist, 0, 1)
            flat[p] = np.rint(255 * alpha[:, None]).astype(np.uint8)
        if shading or weights is not None:
            interp = np.zeros((len(ids), attributes.shape[1]))
            for j, b in enumerate(bary):
                interp += attributes[f[ids, j]] * (b * B[ids, 6 + j])[:, None]
            interp /= inv_z[p, None]
            if weights is not None:
                mask.ravel()[p] = interp[:, -1].clip(0, 1)
            if shading:
                n = _unit(interp[:, :3])
                # Make back-facing surfaces intelligible on uncapped / double-sided meshes.
                n[np.einsum("ij,ij->i", n, v[f[ids, 0]]) > 0] *= -1
                n *= _GL
                if mode == "normal":
                    if flip_y:
                        n[:, 1] *= -1
                    values = (n + 1) * 127.5
                else:
                    values = _clay(n, light)
                flat[p] = np.rint(values).clip(0, 255).astype(np.uint8)
    return rgb, mask, visible


def _process_mask(mask, dilate, feather, invert, external_mask):
    radius = int(abs(dilate))
    if radius:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        mask = (cv2.dilate if dilate > 0 else cv2.erode)(mask, kernel)
    if feather > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(0.5, feather * 0.5))
    if invert:
        mask = 1.0 - mask
    if external_mask is not None:
        other = np.asarray(external_mask, dtype=np.float32)
        if other.shape != mask.shape or not np.isfinite(other).all():
            raise ValueError("外部遮罩应为与输出同尺寸的二维数组")
        mask *= other.clip(0, 1)
    return np.clip(mask, 0, 1, out=mask)


def render(vertices, faces, K, width, height, mode="clay", *, image=None,
           points=None, groups=None, region="head", dilate=0, feather=0,
           invert=False, depth_range=None, flip_y=False, backend="auto",
           near=1e-4, supersample=1, external_mask=None, opacity=0.62,
           light=(-0.48, 0.52, 0.71), line_width=1.0, _pool=None):
    """Return uint8 RGB and float32 HW selection. depth_range is in metres.

    Groups are dense per-vertex weights. A negative dilation erodes the mask.
    Specifying depth_range across a shot avoids changes in depth-map contrast.
    Pass supersample=2 for antialiased output, backend='numpy' to disable JIT.
    Points are already-projected landmarks, in output pixel coordinates.
    """
    if mode not in MODES or region not in REGIONS or backend not in ("auto", "numpy", "numba"):
        raise ValueError(f"不支持的渲染配置 {mode}/{region}/{backend}")
    width, height = int(width), int(height)
    if width < 1 or height < 1 or supersample not in (1, 2, 3, 4):
        raise ValueError("输出宽高必须为正数，超采样倍数为 1 至 4")
    if (not np.isfinite([near, opacity, feather, dilate, line_width]).all()
            or near <= 0 or not 0 <= opacity <= 1 or feather < 0 or line_width <= 0):
        raise ValueError("请检查近裁剪、透明度、遮罩和线宽参数")
    K = np.array(K, dtype=np.float64, copy=True)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1])):
        raise ValueError("需要 3×3 像素坐标相机内参")
    if depth_range is not None:
        if (np.shape(depth_range) != (2,) or not np.isfinite(depth_range).all()
                or depth_range[0] >= depth_range[1]):
            raise ValueError("深度范围需要有限的近端和远端，且近端小于远端")
    light = np.asarray(light, dtype=np.float64)
    if light.shape != (3,) or not np.isfinite(light).all() or np.linalg.norm(light) < 1e-8:
        raise ValueError("光源方向必须是非零三维向量")
    light = light / np.linalg.norm(light)
    v, f = _geometry(vertices, faces)
    weights = _weights(groups, region, len(v))
    s = int(supersample)
    K[:2] *= s
    rgb, mask, visible = _paint(v, f, K, width*s, height*s, mode, weights,
                                near, depth_range, flip_y, backend, light, line_width*s, _pool)
    if s > 1:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
    mask = _process_mask(mask, dilate, feather, invert, external_mask)
    if mode == "mask":
        rgb = cv2.cvtColor(np.rint(mask * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if mode in ("points", "overlay"):
        if image is None:
            base = np.zeros_like(rgb)
        else:
            base = np.asarray(image)
            if base.ndim != 3 or base.shape[2] != 3 or base.dtype != np.uint8:
                raise ValueError("叠加底图必须是 RGB uint8")
            if base.shape[:2] != (height, width):
                base = cv2.resize(base, (width, height), interpolation=cv2.INTER_LINEAR)
        if mode == "overlay":
            coverage = visible.astype(np.float32)
            if s > 1:
                coverage = cv2.resize(coverage, (width, height), interpolation=cv2.INTER_AREA)
            done = False
            if backend!="numpy" and _fast_paint:
                try:
                    from .fastpaint import overlay
                    rgb = overlay(rgb, np.ascontiguousarray(base), coverage, float(opacity))
                    done = True
                except (ValueError, MemoryError):
                    raise
                except Exception:
                    if backend == "numba":
                        raise
            if not done:
                rgb = np.rint(base * (1 - opacity * coverage[..., None])
                              + rgb * opacity).clip(0, 255).astype(np.uint8)
        else:
            rgb = base.copy(order="C")
            if points is not None:
                xy = np.asarray(points, dtype=np.float64).reshape(-1, 2)
                radius = max(0.8, min(width, height) / 640)
                for x, y in xy:
                    if 0 <= x < width and 0 <= y < height:
                        centre = (round((x - 0.5) * 16), round((y - 0.5) * 16))
                        cv2.circle(rgb, centre, round(radius*16), (48, 238, 207),
                                   -1, cv2.LINE_AA, shift=4)
    return rgb, mask


def _glb(v, n, f, name="GNM Head"):
    # glTF buffers are little-endian. Using uint32 indices keeps every view aligned.
    arrays = (v.astype("<f4", copy=False), n.astype("<f4", copy=False), f.astype("<u4"))
    offsets = [0, arrays[0].nbytes, arrays[0].nbytes + arrays[1].nbytes]
    binary = b"".join(a.tobytes() for a in arrays)
    document = {
        "asset": {"version": "2.0", "generator": "GNM Studio"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"name": name, "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [0.79, 0.78, 0.76, 1], "metallicFactor": 0,
            "roughnessFactor": 0.72}}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": offsets[i], "byteLength": a.nbytes,
                         "target": 34963 if i == 2 else 34962} for i, a in enumerate(arrays)],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": len(v),
             "min": v.min(0).tolist(), "max": v.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "type": "VEC3", "count": len(n)},
            {"bufferView": 2, "componentType": 5125, "type": "SCALAR", "count": f.size},
        ],
    }
    meta = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    meta += b" " * (-len(meta) % 4)
    return (struct.pack("<4sII", b"glTF", 2, 28 + len(meta) + len(binary))
            + struct.pack("<I4s", len(meta), b"JSON") + meta
            + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def save_mesh(path, vertices, faces, *, name="GNM Head"):
    """Write one static, untextured OBJ or GLB in metres. Caller selects the destination."""
    path = Path(path)
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError("网格名称不能为空或包含控制字符")
    fmt = path.suffix.lower()
    if fmt not in (".obj", ".glb"):
        raise ValueError("网格文件扩展名必须是 .obj 或 .glb")
    v, f = _geometry(vertices, faces)
    if not len(f) or np.abs(v).max() > np.finfo(np.float32).max:
        raise ValueError("请提供可导出的非空网格和有限坐标")
    n = _normals(v, f).astype(np.float32) * _GL
    v = v.astype(np.float32) * _GL
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same-volume atomic publication: a failed write cannot truncate a previous export.
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".gnm-", suffix=".tmp", delete=False)
    try:
        with tmp as handle:
            if fmt == ".glb":
                handle.write(_glb(v, n, f, name))
            else:
                obj_name = "_".join(name.split())
                handle.write(f"# GNM Studio | metres | +Y up | +Z toward camera\no {obj_name}\n".encode("utf8"))
                np.savetxt(handle, v, fmt="v %.9g %.9g %.9g")
                np.savetxt(handle, n, fmt="vn %.9g %.9g %.9g")
                np.savetxt(handle, np.repeat(f + 1, 2, axis=1), fmt="f %d//%d %d//%d %d//%d")
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return path
