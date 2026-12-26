"""Optional, double precision scan conversion for CPU previews and offline exports.

All clipping, projection, selection and output conventions are shared with render.py.
Large frames are split into independent horizontal bands without changing a
host's global thread limits. A host without Numba uses the NumPy reference path.
"""
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import numpy as np
from numba import config, njit

if config.DISABLE_JIT:
    raise ImportError("Numba JIT disabled")

# A ComfyUI loader may use an absolute path as the package namespace. Compiled
# cache entries contain that module name and would not survive a new loader.
_compile = njit(nogil=True, cache=(__name__ == "gnmstudio.fastpaint"
                                  and bool(os.environ.get("NUMBA_CACHE_DIR"))))


@_compile
def normal_sums(v, f):
    """Accumulate in the same face/corner order as the NumPy bincount path."""
    normals = np.empty((len(f), 3), dtype=v.dtype)
    for i in range(len(f)):
        a, b, c = f[i, 0], f[i, 1], f[i, 2]
        bx, by, bz = v[b, 0]-v[a, 0], v[b, 1]-v[a, 1], v[b, 2]-v[a, 2]
        cx, cy, cz = v[c, 0]-v[a, 0], v[c, 1]-v[a, 1], v[c, 2]-v[a, 2]
        normals[i, 0] = by*cz - bz*cy
        normals[i, 1] = bz*cx - bx*cz
        normals[i, 2] = bx*cy - by*cx
    out = np.zeros_like(v)
    part = np.empty((len(v), 3), np.float64)
    for corner in range(3):
        part[:] = 0.
        for i in range(len(f)):
            p = f[i, corner]
            for j in range(3):
                part[p, j] += normals[i, j]
        for p in range(len(v)):
            for j in range(3):
                out[p, j] += part[p, j]
    return out


@njit(inline="always")
def _triangle(i, left, right, top, bottom, ox, oy, a, b, c, d, za, zb, zc, width, depth, owner):
    for y in range(top, bottom):
        dy = y - oy
        for x in range(left, right + 1):
            dx = x - ox
            u, w = dx * a + dy * b, dx * c + dy * d
            r = 1.0 - u - w
            if u >= -1e-10 and w >= -1e-10 and r >= -1e-10:
                z = u * za + w * zb + r * zc
                p = y * width + x
                if z > depth[p]:
                    depth[p] = z
                    owner[p] = i


@_compile
def _setup(v, f, screen, width, height, depth, owner, direct):
    # Single-band previews can draw each triangle as soon as its basis is
    # known. Avoid writing and re-reading one bounding box per triangle.
    boxes = np.zeros((0 if direct else len(f), 4), np.int32)
    if direct:
        depth[:] = 0.
        owner[:] = -1
    B = np.empty((len(f), 9), dtype=np.float64)
    for i in range(len(f)):
        i0, i1, i2 = f[i, 0], f[i, 1], f[i, 2]
        x0, y0 = screen[i0, 0], screen[i0, 1]
        x1, y1 = screen[i1, 0], screen[i1, 1]
        ox, oy = screen[i2, 0], screen[i2, 1]
        left = math.ceil(max(0., min(x0, x1, ox)))
        right = math.floor(min(width - 1., max(x0, x1, ox)))
        if left > right:
            continue
        top = math.ceil(max(0., min(y0, y1, oy)))
        bottom = math.floor(min(height - 1., max(y0, y1, oy)))
        if top > bottom:
            continue
        ax, ay, bx, by = x0 - ox, y0 - oy, x1 - ox, y1 - oy
        det = ax * by - ay * bx
        if abs(det) <= 1e-12:
            continue
        a, b, c, d = by / det, -bx / det, -ay / det, ax / det
        za, zb, zc = 1. / v[i0, 2], 1. / v[i1, 2], 1. / v[i2, 2]
        B[i, 0], B[i, 1] = ox, oy
        B[i, 2], B[i, 3], B[i, 4], B[i, 5] = a, b, c, d
        B[i, 6], B[i, 7], B[i, 8] = za, zb, zc
        if direct:
            _triangle(i, left, right, top, bottom + 1, ox, oy, a, b, c, d, za, zb, zc, width, depth, owner)
        else:
            boxes[i, 0], boxes[i, 1] = top, bottom + 1
            boxes[i, 2], boxes[i, 3] = left, right
    return boxes, B


@_compile
def _scan(boxes, B, width, start, stop, depth, owner, need_range):
    # A worker owns all writes to its rows. Traverse faces in the original
    # order, including when the same triangle straddles many bands.
    begin, end = start*width, stop*width
    if len(boxes):
        owner[begin:end] = -1
        depth[begin:end] = 0.
    for i in range(len(boxes)):
        top, bottom = max(start, boxes[i, 0]), min(stop, boxes[i, 1])
        if top >= bottom:
            continue
        left, right = boxes[i, 2], boxes[i, 3]
        ox, oy = B[i, 0], B[i, 1]
        a, b, c, d = B[i, 2], B[i, 3], B[i, 4], B[i, 5]
        za, zb, zc = B[i, 6], B[i, 7], B[i, 8]
        _triangle(i, left, right, top, bottom, ox, oy, a, b, c, d, za, zb, zc, width, depth, owner)
    front, back = math.inf, 0.
    if need_range:
        for p in range(begin, end):
            if owner[p] >= 0:
                z = 1. / depth[p]
                front = min(front, z)
                back = max(back, z)
    return front, back


@njit(inline="always")
def _sat(x):
    return min(1., max(0., x))


# Gamma is monotone. Only shortcut intervals whose endpoints round to
# the very same byte. Evaluate the original power at all boundaries.
_TONES = np.rint(np.linspace(0., 1., 16385) ** (1 / 2.2) * 255).astype(np.int32)


@njit(inline="always")
def _tone(value):
    x = _sat(value)
    i = min(16383, int(x * 16384))
    if _TONES[i] == _TONES[i+1]:
        return _TONES[i]
    return round(x ** (1 / 2.2) * 255)


@_compile
def shade(v, f, attributes, depth, owner, B, width, mode, weighted, flip,
          light, half, line, front, back, rgb, mask, begin, end):
    # The mode numbers follow a private mapping in paint() below.
    for p in range(begin, end):
        i = owner[p]
        if i < 0:
            continue
        if mode == 1:
            level = 128
            if back - front >= 1e-10:
                level = round(_sat((back - 1. / depth[p]) / (back - front)) * 255.)
            rgb[p, 0] = rgb[p, 1] = rgb[p, 2] = level
        if mode <= 1 and not weighted:
            continue
        dx, dy = p % width - B[i, 0], p // width - B[i, 1]
        a, b, c, d = B[i, 2], B[i, 3], B[i, 4], B[i, 5]
        u, w = dx * a + dy * b, dx * c + dy * d
        r = 1. - u - w
        if mode == 2:
            distance = min(u / max(math.sqrt(a*a + b*b), 1e-20),
                           w / max(math.sqrt(c*c + d*d), 1e-20),
                           r / max(math.sqrt((a+c)**2 + (b+d)**2), 1e-20))
            level = round(255. * _sat(.5 + .5 * line - distance))
            rgb[p, 0] = rgb[p, 1] = rgb[p, 2] = level
        i0, i1, i2 = f[i, 0], f[i, 1], f[i, 2]
        u, w, r = u * B[i, 6], w * B[i, 7], r * B[i, 8]
        inv_z = depth[p]
        if weighted:
            mask[p] = _sat((attributes[i0, -1] * u + attributes[i1, -1] * w
                            + attributes[i2, -1] * r) / inv_z)
        if mode < 3:
            continue
        x = (attributes[i0, 0]*u + attributes[i1, 0]*w + attributes[i2, 0]*r) / inv_z
        y = (attributes[i0, 1]*u + attributes[i1, 1]*w + attributes[i2, 1]*r) / inv_z
        z = (attributes[i0, 2]*u + attributes[i1, 2]*w + attributes[i2, 2]*r) / inv_z
        norm = math.sqrt(x*x + y*y + z*z)
        if norm <= 1e-20:
            x, y, z = 0., 0., -1.
        else:
            x, y, z = x / norm, y / norm, z / norm
        if x*v[i0, 0] + y*v[i0, 1] + z*v[i0, 2] > 0.:
            x = -x
        else:
            y, z = -y, -z
        if mode == 3:
            if flip:
                y = -y
            rgb[p, 0] = round((x + 1.) * 127.5)
            rgb[p, 1] = round((y + 1.) * 127.5)
            rgb[p, 2] = round((z + 1.) * 127.5)
            continue
        diffuse = _sat((x * light[0] + y * light[1] + z * light[2] + .18) / 1.18)
        fill = _sat(.81*x + .24*y + .53*z)
        shine = .075 * _sat(x * half[0] + y * half[1] + z * half[2]) ** 30
        rim = _sat(1. - z) ** 3 * _sat(.7 + .4*x + .4*y)
        rgb[p, 0] = _tone(.066 + diffuse*.69 + fill*.115 + rim*.18 + shine)
        rgb[p, 1] = _tone(.077 + diffuse*.65 + fill*.147 + rim*.23 + shine)
        rgb[p, 2] = _tone(.10 + diffuse*.60 + fill*.18 + rim*.30 + shine)


@contextmanager
def _rasterized(v, f, proj, width, height, auto_depth, pool=None):
    size = width * height
    depth, owner = np.empty(size, np.float64), np.empty(size, np.int32)
    # A warmed session amortizes submission even at preview resolution.
    # For single calls, include the cost of starting and joining workers.
    budget = 40000 if pool is not None else 145000
    workers = min(8, os.cpu_count() or 1, max(1, size // budget), max(1, height // 48))
    boxes, B = _setup(v, f, proj, width, height, depth, owner, workers == 1 or not len(f))
    step = height if workers == 1 else (height + 3*workers - 1) // (3*workers)
    rows = [(i, min(i+step, height)) for i in range(0, height, step)]
    if workers == 1:
        executor = nullcontext()
    elif pool is not None:
        executor = nullcontext(pool)
    else:
        executor = ThreadPoolExecutor(workers, thread_name_prefix="GNM-Raster")
    with executor as active:
        def bands(fn):
            return list(active.map(fn, rows) if active else map(fn, rows))
        bounds = bands(lambda r: _scan(boxes, B, width, *r, depth, owner, auto_depth))
        yield depth, owner, B, bounds, bands


def scan(v, f, screen, width, height):
    """Depth, winning face and perspective basis for the Body atlas shader."""
    with _rasterized(v, f, screen, width, height, False) as result:
        return result[:3]


@_compile
def overlay(rgb, base, coverage, opacity):
    """In-place equivalent of the mixed float32/float64 NumPy composition."""
    for y in range(rgb.shape[0]):
        for x in range(rgb.shape[1]):
            amount = np.float32(1.) - np.float32(opacity) * coverage[y, x]
            for channel in range(3):
                left = np.float32(base[y, x, channel]) * amount
                rgb[y, x, channel] = min(255, round(left + rgb[y, x, channel] * opacity))
    return rgb


def paint(v, f, attributes, K, width, height, mode, weighted, depth_range, flip, light, line, pool=None):
    proj = v @ K[:2].T / v[:, 2:3] - .5
    if not np.isfinite(proj).all() or (len(proj) and np.abs(proj).max() > 1e15):
        raise ValueError("投影坐标超出范围")
    rgb = np.zeros((height, width, 3), np.uint8)
    code = {"depth": 1, "wire": 2, "normal": 3, "clay": 4, "overlay": 4}.get(mode, 0)
    auto_depth = code == 1 and depth_range is None
    with _rasterized(v, f, proj, width, height, auto_depth, pool) as (depth, owner, B, bounds, bands):
        visible = (owner >= 0).reshape(height, width)
        mask = visible.astype(np.float32)
        if visible.any() and (code or weighted):
            half = light + np.array([0, 0, 1])
            half /= max(1e-8, np.linalg.norm(half))
            front, back = depth_range if depth_range is not None else (0., 0.)
            if auto_depth:
                front = min(a for a, _ in bounds)
                back = max(b for _, b in bounds)
            target, alpha = rgb.reshape(-1, 3), mask.ravel()
            bands(lambda r: shade(v, f, attributes, depth, owner, B, width, code, weighted,
                                  bool(flip), light, half, float(line), float(front),
                                  float(back), target, alpha, r[0]*width, r[1]*width))
    if mode == "contour":
        import cv2
        eroded = cv2.erode(visible.view(np.uint8), np.ones((3, 3), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
        rgb[visible & (eroded == 0)] = 255
    return rgb, mask, visible
