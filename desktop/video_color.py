"""Optional float RGB conversion for exchange of file-backed video takes.

No host imports or host services. Use the file's presentation timestamps and
apply display rotation before interpreting crop coordinates in display space.
"""
from __future__ import annotations

import numpy as np


def validate_crop(rect):
    if rect is None:
        return None
    if (type(rect) not in (list, tuple) or len(rect) != 4
            or any(type(q) is not int or q < 0 for q in rect) or min(rect[2:]) < 1):
        raise ValueError("视频裁剪范围无效，需要左上角和宽高四个整像素值")
    return tuple(rect)


def is_relative_clip(meta):
    # A VIDEO selection is timed from its own first presented frame. A
    # Studio take uses the beginning of the entire linked movie, even after
    # trimming. source_decode also marks a successfully relinked selection.
    return ("source_crop_xywh" in meta and "source_decode" not in meta
            and "source_start_seconds" in meta and "source_sample_sha256" in meta)


def input_options(data):
    """Read the decoder selection from a project, a tracking result or a take."""
    if not isinstance(data, dict):
        return {}
    mode = data.get("source_decode", "float_rgb" if is_relative_clip(data) else "standard")
    if mode not in ("standard", "float_rgb"):
        raise ValueError("无法识别工程使用的视频解码方式，请使用相同或更新版本")
    crop = validate_crop(data.get("source_crop_xywh"))
    if mode == "standard" and crop is None:
        return {}
    return {"float_rgb": mode == "float_rgb", "crop": crop}


class FloatRGB:
    """Convert one frame at a time, rounding once at the final RGB8 boundary."""

    def __init__(self):
        self.graph = self.key = None

    def _aligned(self, frame):
        # Keep swscale's planar float conversion away from an unaligned
        # right edge. Extend with border pixels so black padding cannot bleed
        # into the final column. Discard all padding after color conversion.
        import av
        w, h = frame.width, frame.height
        if w % 32 == 0:
            return frame
        key = (w, h, frame.format.name, frame.time_base)
        if key != self.key:
            right, bottom = (-w) % 32, (-h) % 32
            graph = av.filter.Graph()
            graph.link_nodes(
                graph.add_buffer(template=frame),
                graph.add("pad", f"width={w+right}:height={h+bottom}:x=0:y=0"),
                graph.add("fillborders", f"right={right}:bottom={bottom}:mode=smear"),
                graph.add("buffersink"),
            )
            graph.configure()
            self.graph, self.key = graph, key
        try:
            self.graph.push(frame)
            return self.graph.pull()
        except Exception:
            self.graph = self.key = None
            raise

    def convert(self, frame):
        fmt = frame.format
        if fmt.name in ("rgb24", "rgba", "pal8", "yuvj420p", "yuvj422p", "yuvj444p"):
            return frame.to_ndarray(format="rgb24")
        alpha = any(c.is_alpha for c in fmt.components)
        plane = self._aligned(frame).to_ndarray(format="gbrapf32le" if alpha else "gbrpf32le")
        rgb = plane[:frame.height, :frame.width, :3]
        if not np.isfinite(rgb).all():
            raise ValueError("视频解码得到无效颜色，请检查素材或用普通方式重新导入")
        scaled = np.clip(rgb, 0., 1.)
        np.multiply(scaled, 255, out=scaled)
        np.rint(scaled, out=scaled)
        return np.ascontiguousarray(scaled, dtype=np.uint8)
