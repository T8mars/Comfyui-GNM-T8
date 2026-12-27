"""Bounded, frame-accurate access to a native ComfyUI file-backed VIDEO."""

from contextlib import ExitStack
from fractions import Fraction
from itertools import chain
import inspect
import math
from pathlib import Path
import threading
import weakref

import av
import numpy as np

from . import cache, host
from .tensors import RGBFrames, render_limits, rgb_pixels

_IMAGE_WINDOW_BYTES = 256 * 1024**2
_INDEXES = weakref.WeakKeyDictionary()
_INDEX_LOCK = threading.Lock()
_MAX_INDEXES = 8


def _index(video, key, build):
    """Share PTS only for the same live host VIDEO and unchanged local file."""
    try:
        with _INDEX_LOCK:
            item = _INDEXES.get(video)
    except TypeError:  # Some host wrappers are not hashable or weak-referenceable.
        return build(), False
    if item is not None and item[0] == key:
        return item[1], True
    result = build()
    with _INDEX_LOCK:
        try:
            while len(_INDEXES) >= _MAX_INDEXES:
                _INDEXES.pop(next(iter(_INDEXES)))
            _INDEXES[video] = key, result
        except TypeError:
            pass
    return result, False


def _can_stream(video):
    """Prefer the host's per-frame iterator only on compatible implementations."""
    decoder = getattr(video, "_decode_frames", None)
    if not inspect.isgeneratorfunction(decoder):
        return False
    try:
        return tuple(inspect.signature(decoder).parameters) == (
            "container", "video_stream", "audio_stream", "audio_frames", "alphas")
    except (TypeError, ValueError):
        return False


def _audio_track(container):
    """An unsupported stream can have no codec context. Never try decoding it."""
    streams = container.streams.audio
    for i, stream in enumerate(streams):
        codec = stream.codec_context
        layout = codec.layout if codec is not None else None
        if layout and layout.channels:
            return i, {1: "mono", 2: "stereo"}.get(len(layout.channels), layout.name)
    return None, "" if streams else None


def video_file_type():
    try:
        from comfy_api.latest import InputImpl
        return InputImpl.VideoFromFile
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("宿主缺少原生文件 VIDEO 接口，请升级 ComfyUI 或改用示例 02。") from exc


def _source(video):
    if not isinstance(video, video_file_type()):
        raise ValueError("长片分析需要 Load Video 导入的本地文件，可先接 Trim Video 或 Crop Video。")
    if any(not callable(getattr(video, method, None)) for method in
           ("get_stream_source", "get_active_trim_window", "get_frame_rate", "as_trimmed")):
        raise RuntimeError("当前宿主缺少原生文件 VIDEO 选段接口，请升级 ComfyUI 或改用示例 02。")
    source = video.get_stream_source()
    if isinstance(source, Path):
        source = str(source)
    if not isinstance(source, str) or "://" in source or source.startswith(("//", "\\\\")):
        raise ValueError("长片分析仅支持本机视频文件。")
    if not Path(source).is_file():
        raise FileNotFoundError("视频文件不可用。请重新选择本地素材。")
    return source


class VideoFrames:
    """Index selected timestamps, then decode consecutive frames in bounded windows.

    Using the host's decoder for pixels keeps orientation, crop, colors and
    quantization identical to Get Video Components. Windows are only for I/O.
    Tracking, shot detection and identity calibration see the full sequence.
    """

    def __init__(self, video, chunk_size, progress):
        source = _source(video)
        self.path = Path(source)
        if type(chunk_size) is not int or not 1 <= chunk_size <= 128:
            raise ValueError("每段解码帧数请填 1～128。")
        self.signature = self._signature()
        self.revision = cache.file_revision(self.path)
        self.content = cache.content(self.path, video=True)
        self.sample = self.source_sample()
        self.chunk = None
        self.chunk_start = None
        self.peak_frames = 0
        self._reader = None
        self._next = None
        self.decode_passes = 0
        with av.open(source, mode="r", options={"protocol_whitelist": "file"}) as container:
            if not container.streams.video:
                raise ValueError("所选文件没有视频轨道。")
            if set(container.format.name.split(",")) & {"hls", "dash", "concat", "sdp", "rtsp"}:
                raise ValueError("长片分析需要本地单文件视频，请先将播放列表转为视频文件。")
            stream = container.streams.video[0]
            if stream.codec_context is None:
                raise ValueError("视频编码不受当前解码器支持，请先转为常规 H.264 文件。")
            self.start, duration = video.get_active_trim_window()
            self.fps = float(video.get_frame_rate())
            if not math.isfinite(self.fps) or not 0 < self.fps <= 10000:
                raise ValueError("视频缺少有效帧率。")
            if not math.isfinite(self.start) or not math.isfinite(duration) or min(self.start, duration) < 0:
                raise ValueError("无效的视频起点或选段时长。")
            # as_trimmed() adds to the original, possibly negative start.
            # Use an untrimmed reader so a start before the beginning of the
            # file, clamped to zero by the host, cannot repeat the first chunk.
            self.crop = None
            if callable(getattr(video, "get_active_crop_rect", None)):
                crop = video.get_active_crop_rect()
                self.crop = [int(x) for x in crop] if crop else None
                self.video = video_file_type()(source, crop=crop) if crop else video_file_type()(source)
                self.offset = 0.
            else:
                self.video, self.offset = video, self.start
            self.streaming = _can_stream(self.video)
            # Bound the live RGB float32 tensor even if a user picks a large window.
            # A single UHD frame already needs ~95 MiB. Decoder buffers are additional.
            pixels = stream.codec_context.width * stream.codec_context.height
            if pixels <= 0:
                raise ValueError("无法读取视频画幅。")
            self.chunk_size = min(int(chunk_size), max(1, _IMAGE_WINDOW_BYTES // (pixels * 12)))
            if duration:
                estimate = round(duration * self.fps)
            elif stream.duration and stream.time_base:
                estimate = round(max(0., float(stream.duration * stream.time_base) - self.start) * self.fps)
            else:
                estimate = int(stream.frames or 1)
            estimate = max(1, estimate)
            progress(0, estimate)
            self.audio_index, self.audio_layout = _audio_track(container)
            self.time_base = stream.time_base
            if not self.time_base or self.time_base <= 0:
                raise ValueError("视频时间基无效，请先转换为恒帧率素材。")
            first = int(self.start / self.time_base)
            end = int((self.start + duration) / self.time_base) if duration else None
            key = (source, self.signature, self.content, first, end, self.time_base)
            (self.pts, last_ticks), self.index_cached = _index(
                video, key, lambda: self._scan(container, stream, first, end, estimate, progress))
        progress(len(self), len(self))
        self.times = (self.pts - self.pts[0]) * float(self.time_base)
        self.first_time = float(int(self.pts[0]) * self.time_base)
        self.last_duration = float(last_ticks * self.time_base) if last_ticks > 0 else 1 / self.fps

    def _scan(self, container, stream, first, end, estimate, progress):
        pts = []
        last_ticks = 0
        if first:
            container.seek(first, stream=stream)
        for frame in container.decode(stream):
            host.interrupt()
            if frame.pts is None or (pts and frame.pts <= pts[-1]):
                raise ValueError("视频时间戳缺失或顺序异常。请先转换为恒帧率视频。")
            if frame.pts < first:
                continue
            if end is not None and frame.pts >= end:
                # Some containers report only a nominal packet duration.
                if pts:
                    last_ticks = frame.pts - pts[-1]
                break
            pts.append(frame.pts)
            last_ticks = getattr(frame, "duration", 0) or 0
            if len(pts) > 200000:
                raise ValueError("选段超过 200000 帧，请先用 Trim Video 分段。")
            if len(pts) % 32 == 0:
                progress(len(pts), max(estimate, len(pts)))
        if not pts:
            raise ValueError("选段内没有有效视频帧。")
        self.check_unchanged()
        values = np.asarray(pts, dtype=np.int64)
        values.setflags(write=False)
        return values, last_ticks

    def _signature(self):
        stat = self.path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino

    def check_unchanged(self):
        try:
            current = self._signature()
        except OSError as exc:
            raise ValueError("处理期间视频文件已不可用，请重新加载。") from exc
        if self.signature != current:
            raise ValueError("处理期间视频文件已改变，请重新加载。")

    def source_sample(self):
        """Check the change clock at pass boundaries, not on every frame."""
        host.interrupt()
        self.check_unchanged()
        if cache.file_revision(self.path) != self.revision:
            raise ValueError("处理期间视频内容已改变，请重新加载。")
        value = host.core().video_sample_hash(self.path)
        if getattr(self, "sample", value) != value:
            raise ValueError("处理期间视频内容已改变，请重新加载。")
        return value

    def match_repair(self, take, width, height, sample):
        """Keep a replacement shot on the same timeline, source and crop."""
        if (take.width, take.height) != (width, height):
            raise ValueError("镜头修正需要与原分析相同的视频画幅和裁剪范围。")
        _check_alignment(self, take, strict=True)
        if "source_content_sha256" in take.meta and take.meta["source_content_sha256"] != self.content:
            raise ValueError("视频内容与原分析不一致，请为镜头修正接入同一素材。")
        if "source_sample_sha256" in take.meta and take.meta["source_sample_sha256"] != sample:
            raise ValueError("视频内容与原分析不一致，请为镜头修正接入同一素材。")
        if "source_crop_xywh" in take.meta and take.meta["source_crop_xywh"] != self.crop:
            raise ValueError("视频裁剪区域与原分析不一致，请为镜头修正接入同一画面。")

    def __len__(self):
        return len(self.pts)

    def reset(self):
        self.chunk = self.chunk_start = None
        self._close_reader()

    def _close_reader(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = self._next = None

    def _window(self, start, stop):
        # Host trims [int(start/tick), int(end/tick)). A quarter tick
        # keeps conversion stable even on fractional frame rates.
        tick = float(self.time_base)
        begin_time = (int(self.pts[start]) + .25) * tick
        end_time = (int(self.pts[stop - 1]) + 1.25) * tick
        selected = self.video.as_trimmed(
            start_time=begin_time - self.offset, duration=end_time - begin_time, strict_duration=False)
        if selected is None:
            raise ValueError("宿主不能读取所选视频片段。")
        self.decode_passes += 1
        return selected

    def _stream(self, start):
        # Match ComfyUI's display matrix, crop, HDR and width alignment. The
        # default get_components() path also decodes audio and seeks to a key
        # frame per call, both avoidable for a consecutive RGB-only pass.
        selected = self._window(start, len(self))
        with av.open(str(self.path), mode="r", options={"protocol_whitelist": "file"}) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.codec_context.thread_count = 4
            alphas = []
            for i, pixels in enumerate(selected._decode_frames(container, stream, None, [], alphas), start):
                host.interrupt()
                alphas.clear()
                yield rgb_pixels(pixels, i)

    def _read_window(self, start, stop):
        if not self.streaming:
            images = self._window(start, stop).get_components().images
            if images is None or len(images) != stop - start:
                raise ValueError(f"第 {start} 帧开始的选段帧数异常。请检查解码或转换恒帧率后重试。")
            return RGBFrames(images)
        if self._next != start:
            self._close_reader()
            self._reader = self._stream(start)
        try:
            batch = [next(self._reader) for _ in range(stop - start)]
            self._next = stop
            if stop == len(self):
                if next(self._reader, None) is not None:
                    raise ValueError("视频解码帧数超过时间戳索引。")
                self._close_reader()
            return batch
        except StopIteration as exc:
            raise ValueError(f"第 {start} 帧开始的选段数据不完整，请检查解码。") from exc

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index // self.chunk_size * self.chunk_size
        if self.chunk_start != start:
            self.chunk = self.chunk_start = None
            stop = min(len(self), start + self.chunk_size)
            try:
                host.interrupt()
                self.check_unchanged()
                self.chunk = self._read_window(start, stop)
            except BaseException:
                self.reset()
                raise
            self.chunk_start = start
            self.peak_frames = max(self.peak_frames, len(self.chunk))
        return self.chunk[index - start]


def _timeline(take, last_duration=None):
    rate = Fraction(float(take.fps)).limit_denominator(100000)
    if rate <= 0:
        raise ValueError("视频帧率过低，无法建立时间线。")
    times = np.asarray(take.times, dtype=np.float64) - take.times[0]
    if np.any(np.diff(times) <= 0) or not np.isfinite(times).all():
        raise ValueError("时间戳重复、缺失或倒序，无法编码视频。")
    if last_duration is None:
        # A legacy take may record its final hold without a separate end PTS.
        # An explicit mismatched PTS still identifies a stale hold after slicing.
        last_duration = host.core_module("takes").recorded_last_duration(take, strict=True)
    if last_duration is None:
        last_duration = 1 / float(rate)
    if (isinstance(last_duration, bool) or not isinstance(last_duration, (int, float))
            or not math.isfinite(last_duration) or last_duration <= 0):
        raise ValueError("末帧时长无效，请检查视频时间戳。")
    if (math.isclose(last_duration, 1 / float(rate), abs_tol=1e-6)
            and np.allclose(times, np.arange(len(take)) / float(rate), atol=1e-6, rtol=0)):
        tick = 1 / rate
        pts = np.arange(len(take) + 1)
    else:
        tick = Fraction(1, 90000)
        if times[-1] + last_duration >= np.iinfo(np.int64).max * float(tick):
            raise ValueError("视频时间戳超出可编码范围。")
        pts = np.rint(np.r_[times, times[-1] + last_duration] / float(tick)).astype(np.int64)
        if np.any(np.diff(pts) <= 0):
            raise ValueError("源时间戳间隔太小，请先转换为常规帧率。")
    return rate, tick, pts


AUDIO_RATE = 48000


def _audio_frame(values, layout, offset):
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(values), format="fltp", layout=layout)
    frame.sample_rate = AUDIO_RATE
    frame.time_base = Fraction(1, AUDIO_RATE)
    frame.pts = offset
    return frame


def _audio_source(container, stream, first_time):
    """Seek only when the source clock identifies an individual sample.

    A millisecond packet timestamp cannot recover the phase of a PCM packet
    after a seek. Counting from the first packet also preserves real gaps.
    At 44.1 kHz a fresh resampler must start at an integer 48 kHz boundary
    relative to the original first sample, even with a long decoder pre-roll.
    """
    rate = getattr(stream, "sample_rate", 0)
    origin = getattr(stream, "start_time", None)
    if (first_time <= 2 or not rate or origin is None
            or stream.time_base != Fraction(1, rate)):
        yield from container.decode(stream)
        return
    container.seek(int((first_time - 2) / stream.time_base), stream=stream)
    phase = rate // math.gcd(rate, AUDIO_RATE)
    for frame in container.decode(stream):
        if phase > 1:
            host.interrupt()
            if frame.pts is None or frame.time_base != stream.time_base:
                raise ValueError("音频时间基变化，请关闭 keep_audio 或重新编码素材。")
            skip = (origin - frame.pts) % phase
            if skip >= frame.samples:
                continue
            if skip:
                start = skip if frame.format.is_planar else skip * len(frame.layout.channels)
                data = np.ascontiguousarray(frame.to_ndarray()[:, start:])
                aligned = av.AudioFrame.from_ndarray(data, format=frame.format.name, layout=frame.layout.name)
                aligned.sample_rate = frame.sample_rate
                aligned.time_base = frame.time_base
                aligned.pts = frame.pts + skip
                frame = aligned
            phase = 1
        yield frame


def _audio_chunks(container, frames, duration):
    """Use source presentation timestamps, retaining gaps and clipping at both ends."""
    stream = container.streams.audio[frames.audio_index]
    layout = frames.audio_layout
    silence = np.zeros((len(av.AudioLayout(layout).channels), 4096), np.float32)
    resampler = av.AudioResampler(format="fltp", layout=layout, rate=AUDIO_RATE)
    first = round(frames.first_time * AUDIO_RATE)
    total = round(duration * AUDIO_RATE)
    if not stream.time_base or stream.time_base <= 0:
        raise ValueError("音频时间基无效，请关闭 keep_audio 或重新编码素材。")
    # Matroska often timestamps 1024-sample blocks in whole milliseconds.
    # Anchoring each one to that rounded PTS drops samples and inserts silence
    # repeatedly. Count samples until a discontinuity exceeds the source tick.
    jitter = max(1, math.ceil(stream.time_base * AUDIO_RATE))
    next_sample = None
    cursor = 0
    for raw in chain(_audio_source(container, stream, frames.first_time), (None,)):
        host.interrupt()
        for frame in resampler.resample(raw):
            if frame.pts is None:
                raise ValueError("音频时间戳缺失，可关闭 keep_audio 或重新编码素材。")
            position = round(frame.pts * frame.time_base * AUDIO_RATE) - first
            if next_sample is not None and abs(position - next_sample) <= jitter:
                position = next_sample
            next_sample = position + frame.samples
            if position + frame.samples <= cursor:
                continue
            while cursor < min(position, total):
                host.interrupt()
                length = min(4096, min(position, total) - cursor)
                yield _audio_frame(silence[:, :length], layout, cursor)
                cursor += length
            if cursor >= total:
                return
            offset = cursor - position
            length = min(total - cursor, frame.samples - offset)
            yield _audio_frame(frame.to_ndarray()[:, offset:offset + length], layout, cursor)
            cursor += length
            if cursor >= total:
                return
    while cursor < total:
        host.interrupt()
        length = min(4096, total - cursor)
        yield _audio_frame(silence[:, :length], layout, cursor)
        cursor += length


def _check_alignment(frames, take, *, strict=False):
    expected_start = take.meta.get("source_start_seconds")
    if strict and expected_start is None:
        raise ValueError("镜头修正需要带原视频入点的参数，请连接 Analyze Video 未编辑的分析结果。")
    if expected_start is not None and (type(expected_start) not in (float, int)
                                       or not math.isfinite(expected_start) or expected_start < 0):
        raise ValueError("参数文件中的源视频起始时间无效，请检查原始选段。")
    # For native VIDEO use its actual tick. Half a nominal frame can exceed a
    # complete VFR frame, so it can accept the wrong adjacent section.
    tolerance = max(1.e-7, .5 * float(frames.time_base)) if expected_start is not None else .5 / take.fps
    if strict:
        tolerance = 1e-7
    if (len(frames) != len(take) or not math.isclose(frames.fps, take.fps, rel_tol=1e-9 if strict else 1e-5)
            or not np.allclose(frames.times, take.times - take.times[0], rtol=0, atol=tolerance)):
        raise ValueError("视频长度、帧率或时间戳与参数不一致。请连接分析时的同一选段。")
    if expected_start is not None and abs(frames.first_time - expected_start - take.times[0]) > tolerance:
        raise ValueError("原视频入点与参数不一致。请连接分析时的同一选段。")
    if strict:
        end = take.meta.get("source_last_time_seconds")
        tail = take.meta.get("source_last_duration_seconds")
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (end, tail))
                or tail <= 0 or abs(end - take.times[-1]) > tolerance
                or abs(tail - frames.last_duration) > tolerance):
            raise ValueError("视频的末帧时间或时长与原分析不一致，请为镜头修正连接同一选段。")


def _check_source(frames, take):
    """Keep pre-1.2 takes playable, but never ignore a saved binding."""
    _check_alignment(frames, take)
    complete = "source_content_sha256" in take.meta
    if complete and take.meta["source_content_sha256"] != frames.content:
        raise ValueError("视频内容与已保存的参数不一致，请连接原片。重压缩或更换视频后请重新分析。")
    if complete and take.meta.get("source_last_time_seconds") == take.times[-1]:
        tail = take.meta.get("source_last_duration_seconds")
        if (type(tail) not in (int, float) or not math.isfinite(tail) or tail <= 0
                or abs(frames.last_duration - tail) > max(1.e-7, float(frames.time_base) / 2)):
            raise ValueError("视频末帧时长与分析参数不一致，请连接同一选段。")
    sample = take.meta.get("source_sample_sha256")
    if "source_sample_sha256" in take.meta and frames.source_sample() != sample:
        raise ValueError("视频内容与已保存的参数不一致，请连接原片。重压缩或更换视频后请重新分析。")
    if (complete or sample is not None or "source_crop_xywh" in take.meta) and take.meta.get("source_crop_xywh") != frames.crop:
        raise ValueError("视频裁剪区域与参数不符。请连接分析时的同一选段，或通过 Take Range 关联完整原片。")
    if complete:
        return "content_and_timing"
    return "sample_and_timing" if sample is not None else "timing_only"


def relink_video(video, take, progress):
    """Link native clips or Studio NPZ to a full original, at source PTS precision."""
    host.interrupt()
    source = _source(video)
    origin = take.meta.get("source_start_seconds")
    end = take.meta.get("source_last_time_seconds")
    tail = take.meta.get("source_last_duration_seconds")
    if (take.mode != "video" or not (take.meta.get("source_content_sha256") or take.meta.get("source_sample_sha256"))
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in (origin, end, tail))
            or origin < 0 or tail <= 0 or end != take.times[-1]):
        raise ValueError("缺少原片摘要或起止时间，无法自动关联。旧参数可断开 source 继续使用，或用 Analyze Video 重新分析。")
    if (video.get_active_trim_window() != (0., 0.)
            or (hasattr(video, "get_active_crop_rect") and video.get_active_crop_rect() is not None)):
        raise ValueError("自动关联请从 Load Video 直接连接完整原片，无需预先裁剪或截取。")
    if ("source_sample_sha256" in take.meta
            and host.core().video_sample_hash(source) != take.meta["source_sample_sha256"]):
        raise ValueError("视频内容与参数不一致，请连接分析时的完整原片。")
    crop = take.meta.get("source_crop_xywh")
    if crop is not None:
        if (not isinstance(crop, (tuple, list)) or len(crop) != 4
                or any(type(x) is not int or x < 0 or x > 65535 for x in crop)
                or not min(crop[2:]) or not callable(getattr(video, "as_cropped", None))):
            raise ValueError("原片的裁剪记录无效，或宿主不支持恢复该裁剪。")
        video = video.as_cropped(*crop)
    with av.open(source, mode="r", options={"protocol_whitelist": "file"}) as media:
        if not media.streams.video or not media.streams.video[0].time_base:
            raise ValueError("视频时间基无效，无法自动匹配原片。")
        tick = float(media.streams.video[0].time_base)
    first, last = origin + float(take.times[0]), origin + float(end) + tail
    if not 0 <= first < last < 1.e10 or tick <= 0:
        raise ValueError("原片选段时间无效，请检查参数。")
    a, b = round(first / tick), round(last / tick)
    if b <= a:
        raise ValueError("原片时间戳间隔过短。")
    # Host VIDEO trims floor seconds to source ticks. Stay a quarter tick inside
    # the same sample while preserving the complete duration for audio consumers.
    selected = video.as_trimmed(start_time=(a + .25) * tick, duration=(b - a) * tick, strict_duration=False)
    if selected is None:
        raise ValueError("宿主不能恢复所选视频片段。")
    frames = VideoFrames(selected, 1, progress)
    try:
        checked = _check_source(frames, take)
        if (abs(frames.last_duration - tail) > max(1.e-7, tick / 2)
                or frames[0].shape[:2] != (take.height, take.width)):
            raise ValueError("原片的末帧时长或画幅与参数不一致。")
        frames.source_sample()
        return selected, dict(start_s=frames.first_time, end_s=last, crop=frames.crop,
                              identity_check=checked)
    finally:
        frames.reset()


def render_video(path, engine, take, progress, *, mode="clay", width=0, height=0, near=0., far=0.,
                 source=None, keep_audio=True, chunk_size=8, crf=18, **options):
    """Prepare bounded frames and mux in order. Return a native file-backed VIDEO."""
    if mode == "overlay" and source is None:
        raise ValueError("叠加视频需要在 source 连接同一选段的原始 VIDEO。")
    width, height, limits, ranges = render_limits(take, mode, width, height, near, far,
                                                  options.get("supersample", 1))
    if not 0 <= crf <= 51:
        raise ValueError("H.264 CRF 请填 0～51。")
    use_pixels = source is not None and mode in ("overlay", "points")
    n = len(take)
    frames = None
    matched = "none"
    if source is not None and (use_pixels or keep_audio):
        frames = VideoFrames(source, chunk_size, lambda i, total: progress(i, 2 * total))
        if keep_audio and frames.audio_layout == "":
            raise ValueError("没有可解码的源音轨，请关闭 keep_audio 或重新编码素材。")
        matched = _check_source(frames, take)
    rate, tick, pts = _timeline(take, frames.last_duration if frames is not None else None)
    duration = float(int(pts[-1]) * tick)
    with ExitStack() as stack:
        if frames is not None:
            stack.callback(frames.reset)
            if use_pixels and frames[0].shape[:2] != (take.height, take.width):
                raise ValueError("原视频画幅与参数不一致。")
        output = stack.enter_context(av.open(str(path), "w", format="mp4"))
        video = output.add_stream("libx264", rate=rate)
        codec = video.codec_context
        codec.width, codec.height = width + width % 2, height + height % 2
        codec.pix_fmt = "yuv420p"
        codec.max_b_frames = 0
        codec.time_base = tick
        codec.options = {"crf": str(crf), "preset": "veryfast"}
        encoded = 0

        def write_video(frame):
            nonlocal encoded
            for packet in video.encode(frame):
                # x264 can ignore VideoFrame.duration. Set sample durations
                # on packets, particularly the final sample of a VFR segment.
                step = packet.time_base or tick
                if (encoded >= n or packet.pts is None
                        or round(packet.pts * step / tick) != int(pts[encoded])):
                    raise ValueError("编码时间戳与原时间线不符。")
                interval = int(pts[encoded + 1] - pts[encoded]) * tick
                packet.duration = max(1, round(interval / step))
                output.mux(packet)
                encoded += 1

        audio = None
        next_audio = None
        if keep_audio and frames is not None and frames.audio_layout:
            audio_input = stack.enter_context(av.open(str(frames.path), mode="r",
                                                      options={"protocol_whitelist": "file"}))
            audio = output.add_stream("aac", rate=AUDIO_RATE, layout=frames.audio_layout)
            chunks = _audio_chunks(audio_input, frames, duration)
            next_audio = next(chunks, None)
        base = n if frames is not None else 0
        api = host.core()
        queue = host.core_module("render_queue")
        workers = queue.choose(engine, api, n, mode, width * height, take.width * take.height,
                               options.get("supersample", 1) != 1)

        def prepare(i):
            image = frames[i] if use_pixels else None
            return image, (i, image)

        def render(session, i, image):
            frame_range = ranges.get(int(take.shots[i])) if ranges else limits
            return session.render(take, i, width=width, height=height, mode=mode,
                                  image=image, depth_range=frame_range, **options)

        rendered = queue.ordered(engine, api, workers, range(n), prepare, render,
                                 lambda i, total, msg: progress(base+i, base+total),
                                 thread_name="GNMFrame")
        stack.callback(rendered.close)
        for i, _, pixels, _mask in rendered:
            if height % 2 or width % 2:
                pixels = np.pad(pixels, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge")
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.time_base = tick
            frame.pts = int(pts[i])
            write_video(frame)
            boundary = round(int(pts[i + 1]) * tick * AUDIO_RATE)
            while next_audio is not None and next_audio.pts < boundary:
                output.mux(audio.encode(next_audio))
                next_audio = next(chunks, None)
        write_video(None)
        if audio is not None:
            output.mux(audio.encode(None))
        if frames is not None:
            frames.source_sample()
        progress(base + n, base + n)
    with av.open(str(path), "r") as check:
        stream = check.streams.video[0]
        if (stream.frames != n or bool(check.streams.audio) != (audio is not None)
                or stream.duration is None
                or not math.isclose(float(stream.duration * stream.time_base), duration, abs_tol=.001)):
            raise ValueError("视频编码结果与选段不一致，请检查视频编解码器。")
        return {"frames": n, "fps": float(stream.average_rate), "seconds": float(stream.duration * stream.time_base),
                "width": int(stream.codec_context.width), "height": int(stream.codec_context.height),
                "audio": bool(check.streams.audio), "crf": crf,
                "audio_track": frames.audio_index if audio is not None else None,
                "source_check": matched, "render_workers": workers,
                "index_cached": frames.index_cached if frames is not None else False,
                "decode_passes": frames.decode_passes if frames is not None else 0,
                "max_batch_frames": frames.peak_frames if frames is not None else 0}
