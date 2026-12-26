"""Tensor adapters imported only when a GNM node is executed."""

from __future__ import annotations

import re
import logging
import math
import zlib

import numpy as np
import torch

from . import host


def _check_batch_bytes(size):
    """Reject impossible multi-GiB allocations before attempting a large CPU tensor."""
    if size < 2 * 1024**3:
        return
    gib = size / 1024**3
    advice = "请缩短选段、减小输出尺寸，或用示例 05 直接处理 VIDEO。"
    try:
        import psutil
        # Include swap for machines that deliberately use large page files.
        available = psutil.virtual_memory().available + psutil.swap_memory().free
    except (ImportError, OSError, AttributeError, NotImplementedError):
        available = None
    if available is not None and size > available:
        raise RuntimeError(f"此批次需要 {gib:.2f} GiB，超过可用内存与交换空间。{advice}")
    logging.warning("GNM 批次约占 %.2f GiB。%s", gib, advice)


def rgb_pixels(pixels, index):
    """Quantize host-decoded floats exactly as an IMAGE. Leave uint8 unchanged."""
    if pixels.ndim != 3 or pixels.shape[-1] != 3 or not pixels.size:
        raise ValueError(f"第 {index} 帧不是有效的 RGB 图像。")
    if pixels.dtype == np.uint8:
        return np.ascontiguousarray(pixels)
    if not np.issubdtype(pixels.dtype, np.floating) or not np.isfinite(pixels).all():
        raise ValueError(f"第 {index} 帧含非有限像素或不支持的数据类型。")
    scaled = np.clip(np.asarray(pixels, dtype=np.float32), 0, 1)
    scaled *= 255
    np.rint(scaled, out=scaled)
    return np.ascontiguousarray(scaled, dtype=np.uint8)


class RGBFrames:
    """Convert just the current frame, retaining only per-frame checksums and one RGB copy."""

    dtype = np.dtype(np.uint8)
    mismatch = "预测与跟踪使用了不同的图像。请把同一原图直接接到两个 images 端口。"

    def __init__(self, images, expected=None):
        if images.ndim != 4 or images.shape[-1] != 3 or min(images.shape) < 1:
            raise ValueError("IMAGE 需要非空 [B,H,W,3] RGB 图像。")
        self.images = images
        self.shape = tuple(images.shape)
        if expected is not None and (expected[0] != self.shape or len(expected[1]) != len(self)):
            raise ValueError(self.mismatch)
        self.expected = expected[1] if expected is not None else None
        self.checks = [None] * len(self)
        self.last = self.frame = None

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        host.interrupt()
        if self.last == index:
            return self.frame
        pixels = self.images[index].detach().to(device="cpu", dtype=torch.float32).numpy()
        frame = rgb_pixels(pixels, index)
        checksum = zlib.crc32(frame)
        if self.expected is not None and checksum != self.expected[index]:
            raise ValueError(f"第 {index} 帧不一致。{self.mismatch}")
        self.checks[index] = checksum
        self.last, self.frame = index, frame
        return frame

    def signature(self):
        for i, value in enumerate(self.checks):
            if value is None:
                self[i]
        return self.shape, tuple(self.checks)


def rgb_batch(images):
    frames = RGBFrames(images)
    return frames, frames.signature()


def box_pixels(text, width, height):
    if not text.strip():
        return None
    try:
        left, top, right, bottom = map(float, re.split(r"[,，\s]+", text.strip()))
    except ValueError as exc:
        raise ValueError("选区填原图像素坐标，例如 100,80,420,500。") from exc
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"选区应在 {width}×{height} 画幅内，顺序为左、上、右、下。")
    return left, top, right, bottom


def masks_for(mask, shape, strict):
    if mask is None:
        return None
    count, height, width, _ = shape
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or mask.shape[0] not in (1, count):
        raise ValueError("MASK 只接受单张遮罩或与图像等长的批次。")
    if min(mask.shape) < 1:
        raise ValueError("MASK 尺寸不能为空。")
    # The detector consumes a binary selection above the same threshold.
    _check_batch_bytes(len(mask) * height * width)
    values = np.empty((len(mask), height, width), dtype=np.uint8)
    nonempty = False
    for i, part in enumerate(mask):
        host.interrupt()
        frame = part.detach().to(device="cpu", dtype=torch.float32)
        if not np.isfinite(frame.numpy()).all():
            raise ValueError(f"第 {i} 帧 MASK 中含非有限值。")
        if tuple(frame.shape) != (height, width):
            frame = torch.nn.functional.interpolate(frame[None, None], size=(height, width),
                                                    mode="nearest")[0, 0]
        pixels = frame.numpy()
        if not strict and not nonempty:
            nonempty = bool(np.any(pixels > 0))
        values[i] = pixels > .1
    if not strict and not nonempty:
        # Load Image supplies this placeholder for photographs without alpha.
        return None
    return np.broadcast_to(values, (count, height, width))


def image_tensor(frame):
    return torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32)).div_(255)


def preview_batch(frames, track, api):
    _check_batch_bytes(math.prod(frames.shape) * 4)
    result = torch.empty(frames.shape, dtype=torch.float32, device="cpu")
    for i, frame in enumerate(frames):
        host.interrupt()
        pixels = api.preview(frame, track, i) if track.valid[i] else frame
        result[i] = image_tensor(pixels)
    return result


def mesh_batch(engine, params, frame, yaw, pitch, roll, zoom):
    from comfy_api.latest import Types
    if not hasattr(Types, "MESH"):
        raise RuntimeError("该版本 ComfyUI 缺少原生 MESH 类型，请升级后再使用网格分支。")
    valid = np.flatnonzero(params.valid)
    if frame == -1 and len(valid):
        frame = int(valid[0])
    if not 0 <= frame < len(params) or not params.valid[frame]:
        raise ValueError("所选帧无有效网格。选 -1 可使用第一张有效帧。")
    host.interrupt()
    vertices, faces = engine.mesh(params, frame, yaw=yaw, pitch=pitch, roll=roll, zoom=zoom)
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if (vertices.ndim != 2 or faces.ndim != 2 or vertices.shape[-1] != 3
            or faces.shape[-1] != 3 or not len(faces) or not np.isfinite(vertices).all()
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("网格为空，或坐标、面索引无效。")
    # OpenCV camera axes → glTF (meters, Y up, camera looks toward -Z).
    # The transform has determinant +1, so keep triangle winding untouched.
    vertices = vertices * np.array([1, -1, -1], np.float32)
    return Types.MESH(vertices=torch.from_numpy(vertices)[None], faces=torch.as_tensor(faces.copy())[None])


def render_limits(params, mode, width, height, near, far, supersample):
    if bool(width) != bool(height):
        raise ValueError("宽高需同时指定，或同时填 0 沿用参数画幅。")
    width, height = width or params.width, height or params.height
    if not (0 < width <= 16384 and 0 < height <= 16384
            and width * height * supersample ** 2 <= 64_000_000):
        raise ValueError("输出画幅超出当前渲染器支持范围。")
    limits = None
    if mode == "depth" and (near or far):
        if not np.isfinite([near, far]).all() or not 0 <= near < far:
            raise ValueError("深度范围需要 0 ≤ near < far，或同时填 0 自动计算。")
        limits = near, far
    ranges = host.core().depth_ranges(params) if mode == "depth" and limits is None else {}
    return width, height, limits, ranges


def render_batch(engine, params, mode, images, width, height, near, far, camera, progress, **options):
    width, height, limits, ranges = render_limits(params, mode, width, height, near, far,
                                                  options.get("supersample", 1))
    count = len(params)
    if mode == "overlay" and images is None:
        raise ValueError("叠加模式需要连接原始 IMAGE，或选择白模 clay。")
    use_source = images is not None and mode in ("overlay", "points")
    if use_source and tuple(images.shape) != (count, params.height, params.width, 3):
        raise ValueError("叠加图需使用与跟踪相同的原始批次和画幅。")
    frames = RGBFrames(images) if use_source else None
    needed = count * height * width * 16
    _check_batch_bytes(needed)
    progress(0, count)
    try:
        result = torch.empty((count, height, width, 3), dtype=torch.float32, device="cpu")
        masks = torch.empty((count, height, width), dtype=torch.float32, device="cpu")
    except (MemoryError, RuntimeError) as exc:
        raise RuntimeError(f"图像与遮罩需约 {needed / 1024**3:.2f} GiB，分配失败。请缩短选段或缩小输出尺寸。") from exc
    for i in range(count):
        if i:
            progress(i, count)
        if not params.valid[i] and (not use_source or (width, height) == (params.width, params.height)):
            masks[i].zero_()
            if use_source:
                if not torch.isfinite(images[i]).all():
                    raise ValueError(f"第 {i} 帧含非有限像素。")
                result[i].copy_(images[i])
                result[i].clamp_(0, 1)
            else:
                result[i].zero_()
            continue
        source = frames[i] if use_source else None
        frame_range = ranges.get(int(params.shots[i])) if ranges else limits
        pixels, region = engine.render(params, i, mode=mode, image=source, width=width,
                                       height=height, depth_range=frame_range, **camera, **options)
        result[i] = image_tensor(pixels)
        masks[i] = torch.as_tensor(np.ascontiguousarray(region, dtype=np.float32)).clamp(0, 1)
    progress(count, count)
    return result, masks
