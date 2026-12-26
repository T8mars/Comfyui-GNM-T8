"""Local video timing and exact frame selection for VFR and ambiguous containers."""
from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
import numpy as np


def _open(path):
    import av
    return av.open(str(path), options={"protocol_whitelist": "file"})


def _display_matrix(data):
    """Return quarter turns counterclockwise and the display's reflection parity."""
    if data is None or len(bytes(data)) < 36:
        return None
    a, b, _, c, d = map(int, np.frombuffer(data, dtype=np.int32, count=5))
    if a*d == b*c:
        return None
    return round(math.atan2(-b, a) * (2/math.pi)) % 4, a*d < b*c


def _frame_transform(frame):
    side = getattr(frame, "side_data", {})
    matrix = _display_matrix(side.get("DISPLAYMATRIX"))
    if matrix is not None:
        return matrix
    return round(getattr(frame, "rotation", 0) / 90) % 4, False


def display_transform(path, stream):
    data = getattr(stream.codec_context, "coded_side_data", None)
    if data is not None:
        return _display_matrix(data.get("display_matrix")) or (0, False)
    # Older PyAV builds only expose the matrix on a decoded frame. Probe a
    # separate reader to leave the timestamp scan at the first packet.
    with _open(path) as probe:
        frame = next(probe.decode(video=0), None)
        return _frame_transform(frame) if frame is not None else (0, False)


def mirror_filters(turns):
    # The quadrant from the first matrix row already includes horizontal
    # reflection. A vertical flip followed by that quadrant restores parity.
    return ("vflip,", "vflip,transpose=cclock,", "hflip,", "vflip,transpose=clock,")[turns]


def _clock_error(stamps, tick, fps):
    """Largest timing deviation from the nominal clock, in seconds."""
    if len(stamps) < 2 or not 0 < fps <= 1000:
        return 0.
    stamps = np.asarray(stamps, dtype=np.int64)
    if int(stamps[-1]) - int(stamps[0]) > np.iinfo(np.int64).max:
        raise ValueError("视频时间跨度无效，请检查源文件")
    # Compare every displayed frame. A slow interval followed by an equally
    # fast interval can leave both duration and average frame rate unchanged.
    # Work in blocks even when a long source will only be used for a short take.
    error = 0.
    for start in range(0, len(stamps), 16384):
        stop = min(len(stamps), start+16384)
        relative = (stamps[start:stop] - stamps[0]) * tick
        error = max(error, float(np.max(np.abs(relative - np.arange(start, stop) / fps))))
    return error


def _probe_packets(container, stream, limit):
    # Decode order can differ from presentation order. Exclude the tail
    # of a bounded sample so pending B-frames don't look like timing gaps.
    pts = []
    for packet in container.demux(stream):
        if packet.pts is not None and not getattr(packet, "is_discard", False):
            pts.append(packet.pts)
            if len(pts) >= limit:
                break
    pts.sort()
    return pts[:-16] if len(pts) >= limit and limit > 20 else pts


def variable_timing(path, fps, max_packets=None):
    """Use the full clock by default. A bounded probe is only advisory."""
    try:
        if max_packets is None:
            return inspect_video(path, fps, 0, index_all=True).variable
        with _open(path) as container:
            stream = container.streams.video[0]
            tick = float(stream.time_base)
            return (0 < fps <= 1000 and
                    _clock_error(_probe_packets(container, stream, max_packets), tick, fps) > max(1.5*tick, .04/fps))
    except (OSError, IndexError, ValueError, TypeError, ImportError, OverflowError):
        return False


@dataclass
class VideoTiming:
    fps: float
    total: int
    tick: float = 0.
    pts: np.ndarray | None = None
    last_duration: float = 0.
    first_pts_s: float = 0.
    source_origin_s: float = 0.
    variable: bool = False
    mirrored: bool = False

    def seconds(self, index):
        if self.pts is None:
            return index / self.fps
        if index == self.total:
            return float((self.pts[-1] - self.pts[0]) * self.tick + self.last_duration)
        return float((self.pts[index] - self.pts[0]) * self.tick)

    def segment(self, start, stop):
        if self.pts is None:
            return np.arange(start, stop, dtype=np.float64) / self.fps
        return (self.pts[start:stop] - self.pts[0]) * self.tick


def _collect(container, stream, expected, progress, *, decode=False):
    """Keep one int64 per presentation timestamp, never a batch of pixels."""
    if decode:
        stream.codec_context.thread_count = 2
    label = "核对视频帧时间" if decode else "建立视频时间索引"
    step = 64 if decode else 512
    items = container.decode(stream) if decode else container.demux(stream)
    stamps, last_pts, duration = array("q"), None, None
    missing = False
    if progress:
        progress(0, max(expected, 1), label)
    for index, item in enumerate(items, 1):
        if progress and index % step == 0:
            progress(index, max(expected, index), label)
        if not decode and getattr(item, "is_discard", False):
            continue
        stamp = item.pts
        if stamp is None:
            if decode:
                raise ValueError("视频缺少可用的显示时间戳，请按 Ctrl+T 转为恒帧率副本")
            # A zero-size packet with no PTS is the normal end-of-stream flush.
            missing |= bool(item.size)
            continue
        stamps.append(stamp)
        if last_pts is None or stamp > last_pts:
            last_pts, duration = stamp, getattr(item, "duration", None)
    values = np.frombuffer(stamps, dtype=np.int64)
    if not decode:
        values.sort()  # B-frames arrive in decode order.
    if progress:
        progress(len(values), max(1, len(values)), label)
    return values, duration, missing


def _strictly_increasing(stamps):
    if not len(stamps):
        return False
    for start in range(0, len(stamps)-1, 16384):
        stop = min(len(stamps)-1, start+16384)
        if np.any(stamps[start+1:stop+1] <= stamps[start:stop]):
            return False
    return True


def inspect_video(path, fps, total, progress=None, *, index_all=False):
    """Keep the existing decoder for ordinary CFR files with a known frame count.

    MKV/WebM often report a duration covering both audio and video. Multiplying
    that value by a guessed FPS creates non-existent frames at the end. In that
    case and for variable timing, index only the selected video stream.
    """
    import av
    with _open(path) as container:
        if not container.streams.video:
            raise ValueError("素材没有可用的视频流")
        stream = container.streams.video[0]
        tick = float(stream.time_base or 0.)
        if not math.isfinite(tick) or tick <= 0:
            raise ValueError("视频时间基准无效，请按 Ctrl+T 转为恒帧率副本")
        declared = int(stream.frames or 0)
        base = float((stream.start_time or 0) * stream.time_base)
        origin = (container.start_time or 0) / av.time_base
        _, mirrored = display_transform(path, stream)
        nominal = float(stream.average_rate or stream.guessed_rate or 0.)
        if not 0 < fps <= 1000:
            fps = nominal
        expected = max(total, declared)
        stamps, duration, missing = _collect(container, stream, expected, progress)
    # Demux the selected video stream once. Only ambiguous packet timelines
    # need a separate decoded-frame check, never a second packet scan.
    ambiguous = missing or (declared and declared != len(stamps)) or not _strictly_increasing(stamps)
    if ambiguous:
        with _open(path) as container:
            stamps, duration, _ = _collect(container, container.streams.video[0], expected, progress, decode=True)
    if ambiguous and not _strictly_increasing(stamps):
        raise ValueError("视频显示时间不连续，请按 Ctrl+T 转为恒帧率副本")
    if not 0 < fps <= 1000 and len(stamps) >= 2:
        fps = float((len(stamps) - 1) / ((int(stamps[-1]) - int(stamps[0])) * tick))
    if not math.isfinite(fps) or not 0 < fps <= 1000:
        raise ValueError("视频帧率无效，请按 Ctrl+T 转为恒帧率副本")
    tail = float(duration * tick) if duration and duration > 0 else 1. / fps
    first = int(stamps[0]) * tick
    deviation = max(_clock_error(stamps, tick, fps), abs(tail - 1/fps))
    # OpenCV is faster for ordinary CFR. Keep only the nominal clock once
    # its frame count, presentation times and final duration are confirmed.
    if (not index_all and not ambiguous and not mirrored and declared == total == len(stamps)
            and abs(base) <= tick and abs(first) <= tick and deviation < 2e-6):
        return VideoTiming(fps, total, first_pts_s=first, source_origin_s=origin)
    return VideoTiming(fps, len(stamps), tick, stamps, tail, first, origin,
                       deviation > max(1.5*tick, .04/fps), mirrored)


class IndexedDecoder:
    """Seek to a keyframe, then confirm the requested presentation timestamp."""

    def __init__(self, path, timing, *, float_rgb=False):
        self.path, self.timing = path, timing
        self.color = None
        if float_rgb:
            from desktop.video_color import FloatRGB
            self.color = FloatRGB()
        self.container = self.frames = None
        self.index = -1
        self._open()

    def _open(self):
        self.close()
        self.container = _open(self.path)
        self.stream = self.container.streams.video[0]
        self.stream.codec_context.thread_count = 2
        self.frames = self.container.decode(self.stream)
        self.index = -1

    def close(self):
        self.frames = None
        if self.container is not None:
            self.container.close()
            self.container = None

    def _find(self, target):
        for frame in self.frames:
            if frame.pts is None or frame.pts < target:
                continue
            if frame.pts == target:
                return frame
            break
        return None

    def read(self, index):
        stamp = int(self.timing.pts[index])
        found = None
        try:
            if not self.index < index <= self.index + 8:
                self.frames = None
                self.container.seek(stamp, stream=self.stream, backward=True, any_frame=False)
                self.frames = self.container.decode(self.stream)
            found = self._find(stamp)
        except (OSError, ValueError):
            pass
        if found is None:
            # A container without a seek index can still be read in order.
            # Never silently substitute an adjacent frame for a missing one.
            self._open()
            found = self._find(stamp)
        if found is None:
            self.index = -1
            raise ValueError(f"无法精确读取第 {index+1} 帧，请按 Ctrl+T 转为恒帧率副本")
        self.index = index
        rgb = self.color.convert(found) if self.color is not None else found.to_ndarray(format="rgb24")
        turns, mirrored = _frame_transform(found)
        if mirrored:
            rgb = rgb[::-1]
        return np.ascontiguousarray(np.rot90(rgb, turns)) if turns or mirrored else rgb
