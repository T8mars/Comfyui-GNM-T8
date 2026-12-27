"""Bounded video access, project snapshots, export and worker utilities."""
from __future__ import annotations

import hashlib
from gnmstudio._files import file_digest
import json
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import warnings
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation, Slerp

from gnmstudio.assets import signature as file_signature
from gnmstudio.takes import recorded_last_duration
from gnmstudio.live_profile import LIVE2D, live2d_mapping
from desktop import quality
from desktop import render_queue
from desktop.video_color import input_options, is_relative_clip, validate_crop
from desktop.media_timing import (IndexedDecoder, VideoTiming, display_transform, inspect_video,
                                  mirror_filters, variable_timing)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PICTURES = ("jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff")
MOVIES = ("mp4", "mkv", "mov", "avi", "webm", "m4v")
VIEWS = {"白模": "clay", "叠加": "overlay", "深度": "depth", "法线": "normal",
         "线框": "wire", "轮廓": "contour", "遮罩": "mask", "关键点": "points"}
REGIONS = {"整个头部": "head", "双眼": "eyes", "左眼": "left_eye",
           "右眼": "right_eye", "嘴部": "mouth"}
SIZES = {"原始画幅": (0, 0), "竖屏 · 1080 × 1920": (1080, 1920),
         "横屏 · 1920 × 1080": (1920, 1080), "方形 · 1024 × 1024": (1024, 1024),
         "竖屏 · 720 × 1280": (720, 1280), "横屏 · 1280 × 720": (1280, 720),
         "方形 · 512 × 512": (512, 512)}
FORMATS = ("当前帧 PNG", "透明 PNG", "PNG 序列", "透明 PNG 序列", "视频 MP4", "对照视频 MP4",
           "静态网格 GLB", "静态网格 OBJ", "表演参数 NPZ", "OpenXR JSON", "OpenXR CSV",
           "角色多视角", "三机位九宫格", "Live2D 动作 · 实验", "动画 GLB · 实验")
DEFAULTS = {"model": str(ROOT / "models"), "output": str(DATA / "exports"),
            "project": str(DATA / "projects"), "cache": str(DATA / "cache"),
            "device": "自动", "quality": "小模型 · 快速", "threads": 0,
            "low_memory": False, "portable_crops": False}
DEVICES = {"自动": "auto", "仅 CPU": "cpu", "CUDA · 精确预测": "cuda", "GPU · 实验": "gpu",
           "Tensor Core · 加速": "tensor", "Tensor Core · 核验": "tensor_exact",
           "CUDA · 基础 FP32": "cuda_base"}
QUALITIES = {"小模型 · 快速": "fast", "大模型 · 精细": "quality", "大模型复核": "review"}
ALEMBIC = "Alembic ABC"
SINGLE_FRAME = ("当前帧 PNG", "透明 PNG", "静态网格 GLB", "静态网格 OBJ", "角色多视角", "三机位九宫格")
MAX_RENDER_PIXELS = 64_000_000


class Cancelled(Exception):
    pass


class Worker:
    """Only this thread invokes the model. Never call Tk from it."""

    def __init__(self):
        self.events = queue.SimpleQueue()
        self.jobs = queue.Queue()
        self.cancel = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gnm-worker")
        self._thread.start()

    def _loop(self):
        while True:
            entry = self.jobs.get()
            if entry is None:
                return
            self._run(*entry)
            # Queue.get() may block for hours. Drop closures holding media and models first.
            del entry

    def _run(self, run, callback):
        try:
            result = run(self.progress)
        except Exception as exc:
            self.events.put(("result", (callback, None, exc.with_traceback(None))))
        else:
            self.events.put(("result", (callback, result, None)))

    def progress(self, done, total, message):
        if self.cancel.is_set():
            raise Cancelled("任务已取消")
        self.events.put(("progress", (done, total, message)))

    def submit(self, run, callback):
        self.cancel.clear()
        self.jobs.put((run, callback))

    def close(self):
        self.cancel.set()
        self.jobs.put(None)


def paths_from_settings(path=DATA / "studio.json"):
    cfg = DEFAULTS.copy()
    try:
        saved = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return cfg
    if not isinstance(saved, dict):
        return cfg
    for key in ("model", "output", "project", "cache"):
        value = saved.get(key)
        if isinstance(value, str) and value.strip() and "\x00" not in value:
            try:
                cfg[key] = str((ROOT / value).resolve())
            except (OSError, ValueError, RuntimeError):
                continue
    for key, allowed in (("device", DEVICES), ("quality", QUALITIES)):
        if isinstance(saved.get(key), str) and saved[key] in allowed:
            cfg[key] = saved[key]
    for key in ("low_memory", "portable_crops"):
        if isinstance(saved.get(key), bool):
            cfg[key] = saved[key]
    threads = saved.get("threads")
    if isinstance(threads, str):
        threads = threads.strip()
    if type(threads) in (int, str) and str(threads) in ("0", "1", "2", "4", "8", "16"):
        cfg["threads"] = int(threads)
    return cfg


def relative(path, root):
    try:
        return os.path.relpath(path, root)
    except ValueError:  # Windows: source is on a different volume
        return str(path)


def save_settings(cfg, path=DATA / "studio.json"):
    saved = cfg.copy()
    for key in ("model", "output", "project", "cache"):
        value = Path(cfg[key]).resolve()
        saved[key] = str(value.relative_to(ROOT)) if value.is_relative_to(ROOT) else str(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w",
                                     encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(saved, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_image(path):
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)


class Media:
    """VideoFrame indexing reuses a decoder on sequential reads; no full video batch."""

    def __init__(self, paths, progress=None, *, float_rgb=False, crop=None):
        self.paths = tuple(Path(p).resolve() for p in paths)
        if not self.paths or any(not p.is_file() for p in self.paths):
            raise FileNotFoundError("素材不存在，请重新选择")
        self.video = self.paths[0].suffix.lower().lstrip(".") in MOVIES
        self.float_rgb = bool(float_rgb)
        self.crop = validate_crop(crop)
        if (self.float_rgb or self.crop) and not self.video:
            raise ValueError("请为当前解码方式选择一段视频")
        self.total = len(self.paths)
        self.fps = 30.0
        self._cap = None
        self._pos = -1
        self._cached = None
        self._indexed = None
        self._recent = OrderedDict()
        self._recent_bytes = 0
        self._cache_limit = 24*1024**2
        self._scrub_budget = 0
        self._image_stamp = None
        self.photo_order_hash = None
        self.timing = VideoTiming(self.fps, self.total)
        self.variable_timing = False
        if self.video:
            if self.total > 1:
                raise ValueError("每次只能导入一段视频")
            from gnmstudio.api import video_sample_hash
            self._video_revision = file_signature(self.paths[0])
            self.video_hash = video_sample_hash(self.paths[0])
            self.video_content_hash = self._content_digest(progress)
            if file_signature(self.paths[0]) != self._video_revision:
                raise ValueError("导入期间源视频已改变，请重新载入")
            import cv2
            try:
                if self.float_rgb:
                    # Use the demuxer's own nominal rate and exact PTS, even for CFR.
                    self.timing = inspect_video(self.paths[0], 0., 0, progress=progress, index_all=True)
                else:
                    self._cap = cv2.VideoCapture(str(self.paths[0]))
                    nominal = self._cap.get(cv2.CAP_PROP_FPS)
                    count = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    self.timing = inspect_video(self.paths[0], nominal, round(count) if np.isfinite(count) else 0,
                                                progress=progress)
                self.total, self.fps = self.timing.total, self.timing.fps
                self.variable_timing = self.timing.variable
                if self.timing.pts is not None:
                    if self._cap is not None:
                        self._cap.release()
                        self._cap = None
                    self._indexed = IndexedDecoder(self.paths[0], self.timing, float_rgb=self.float_rgb)
            except BaseException:
                self.close()
                raise
        elif any(p.suffix.lower().lstrip(".") not in PICTURES for p in self.paths):
            raise ValueError("请单独导入视频，或一次选择一组照片")
        else:
            self.photo_order_hash = self.photo_fingerprint(progress)
        try:
            first = self[0]
            self.size = first.shape[1], first.shape[0]
        except Exception:
            self.close()
            raise

    def clear_cache(self):
        self._recent.clear()
        self._recent_bytes = 0
        self._scrub_budget = 0
        self._cached = None
        self._pos = -2

    def low_memory(self, enabled):
        self._cache_limit = 0 if enabled else 24*1024**2
        if enabled:
            self._recent.clear()
            self._recent_bytes = 0
            self._scrub_budget = 0

    def _remember(self, index, rgb):
        if rgb.nbytes <= self._cache_limit and index not in self._recent:
            self._recent[index] = rgb
            self._recent_bytes += rgb.nbytes
            while len(self._recent) > 8 or self._recent_bytes > self._cache_limit:
                self._recent_bytes -= self._recent.popitem(last=False)[1].nbytes

    def close(self):
        if self._indexed is not None:
            self._indexed.close()
            self._indexed = None
        self.clear_cache()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cached = None
        self._pos = -1

    def __len__(self):
        return self.total

    def photo_fingerprint(self, progress=None):
        """Identify an ordered set of original photos, independent of file names."""
        if self.video:
            return None
        order = hashlib.sha256(b"GNM-photos-v1")
        for index, path in enumerate(self.paths):
            if progress and (not index % 16 or index == self.total-1):
                progress(index, self.total, "核对照片内容与顺序")
            with path.open("rb") as source:
                order.update(file_digest(source, "sha256").digest())
        return order.hexdigest()

    def _content_digest(self, progress=None):
        from gnmstudio.api import video_content_hash
        path = self.paths[0]
        if progress is None:
            return video_content_hash(path)
        size = path.stat().st_size
        done = 0
        def check():
            nonlocal done
            progress(min(done, size), max(size, 1), "核对完整原视频")
            done += 4 << 20
        return video_content_hash(path, check=check)

    def verify_video_file(self, *, deep=True, progress=None):
        if not self.video:
            return
        from gnmstudio.api import video_sample_hash
        if video_sample_hash(self.paths[0]) != self.video_hash:
            raise ValueError("已载入的原视频发生变化，请重新关联原文件或重新导入后分析")
        # The complete digest belongs to this import, never to a global cache.
        # Reuse it only while the file identity and independent change clock
        # remain unchanged. Copies or relinks always read all bytes at import.
        if deep:
            revision = file_signature(self.paths[0])
            if revision != self._video_revision:
                if (self._content_digest(progress) != self.video_content_hash
                        or file_signature(self.paths[0]) != revision):
                    raise ValueError("已载入的原视频发生变化，请重新关联原文件或重新导入后分析")
                self._video_revision = revision

    def bind_timing(self, result, first, *, analysis=True):
        """Attach original frame ordinals and presentation timestamps to a selection."""
        stop = first + len(result)
        result.times = self.timing.segment(first, stop)
        if self.video:
            relative = result.times - result.times[0]
            metadata = result.meta if hasattr(result, "meta") else result.source
            if analysis:
                metadata["source_sample_sha256"] = self.video_hash
                metadata["source_content_sha256"] = self.video_content_hash
                metadata["source_display_mirrored"] = self.timing.mirrored
            if self.float_rgb or self.crop:
                metadata["source_decode"] = "float_rgb" if self.float_rgb else "standard"
                metadata["source_display_mirrored"] = self.timing.mirrored
                metadata["source_crop_xywh"] = list(self.crop) if self.crop else None
            metadata.update(source_first_frame=first, source_start_seconds=self.timing.first_pts_s,
                            source_last_time_seconds=float(result.times[-1]),
                            source_last_duration_seconds=self.timing.seconds(stop)-float(result.times[-1]),
                            max_cfr_error_seconds=float(np.max(np.abs(relative - np.arange(len(result))/self.fps))))
        return result

    def specification(self):
        data = {"size": list(self.size), "frames": self.total, "video": self.video, "fps": self.fps}
        if self.video:
            data["source_sample_sha256"] = self.video_hash
            data["source_content_sha256"] = self.video_content_hash
            data["source_display_mirrored"] = self.timing.mirrored
            if self.float_rgb or self.crop:
                data["source_decode"] = "float_rgb" if self.float_rgb else "standard"
                data["source_crop_xywh"] = list(self.crop) if self.crop else None
        else:
            data["photo_order_sha256"] = self.photo_order_hash
        if self.timing.pts is not None:
            digest = hashlib.sha256(self.timing.pts)
            digest.update(np.asarray([self.timing.tick, self.timing.last_duration], dtype="<f8").tobytes())
            data["presentation_clock"] = digest.hexdigest()
        return data

    def verify_specification(self, saved):
        if saved is None:
            return
        if (not isinstance(saved, dict) or saved.get("size") != list(self.size)
                or saved.get("frames") != self.total or saved.get("video") != self.video
                or not abs(self.fps - float(saved.get("fps", 0))) < .01):
            raise ValueError("素材规格与保存时不同，请选择原来尺寸、帧数、类型和帧率的素材")
        if not self.video and saved.get("photo_order_sha256", self.photo_order_hash) != self.photo_order_hash:
            raise ValueError("照片内容或顺序与保存时不同。请按原顺序关联原文件，或重新导入照片并分析")
        if self.video and input_options(saved) != input_options(self.specification()):
            raise ValueError("视频解码方式或裁剪与工程不一致，请按原方式重新导入")
        if self.video and saved.get("source_display_mirrored", False) != self.timing.mirrored:
            raise ValueError("原片的镜像显示方向与工程记录不一致，请重新导入原片并分析")
        if saved.get("presentation_clock") is not None and (
                self.specification().get("presentation_clock") != saved["presentation_clock"]):
            raise ValueError("素材的视频帧时间与保存时不同，请重新关联原始素材")
        if self.video and saved.get("source_sample_sha256", self.video_hash) != self.video_hash:
            raise ValueError("视频内容抽样与保存时不同，请重新关联原视频")
        if self.video and saved.get("source_content_sha256", self.video_content_hash) != self.video_content_hash:
            raise ValueError("视频完整内容与保存时不同，请重新关联原视频")

    def linked_frame(self, item, default):
        """Resolve a file-backed VIDEO clip against the full presentation clock."""
        meta = item.meta if hasattr(item, "meta") else item.source
        if not self.video or not is_relative_clip(meta):
            return default
        origin = meta["source_start_seconds"]
        if type(origin) not in (int, float) or abs(origin) > 1.e10 or not math.isfinite(origin):
            raise ValueError("表演参数的源视频入点无效")
        seconds = origin + float(item.times[0]) - self.timing.first_pts_s
        pts = self.timing.pts
        if pts is None:
            return round(seconds * self.fps)
        target = int(pts[0]) + round(seconds / self.timing.tick)
        return int(np.searchsorted(pts, target))

    def verify_timing(self, item, first):
        """Reject a same-size, same-rate replacement with a different frame schedule."""
        meta = item.meta if hasattr(item, "meta") else item.source
        if self.video and meta.get("source_sample_sha256", self.video_hash) != self.video_hash:
            raise ValueError("视频内容抽样与分析时不同，请重新关联原视频")
        if self.video and meta.get("source_content_sha256", self.video_content_hash) != self.video_content_hash:
            raise ValueError("视频完整内容与分析时不同，请重新关联原视频")
        if (self.video and "studio_track" in meta and
                meta.get("source_display_mirrored", False) != self.timing.mirrored):
            raise ValueError("视频的镜像方向与原分析不同，请重新导入原片并分析")
        if not self.video or "source_first_frame" not in meta:
            return  # Legacy projects often have only the nominal FPS.
        if (input_options(meta) != input_options(self.specification())
                and ("source_decode" in meta or is_relative_clip(meta))):
            raise ValueError("视频解码方式或裁剪与分析结果不一致")
        if is_relative_clip(meta):
            frame = self.linked_frame(item, first)
            times = item.times + (meta["source_start_seconds"] - self.timing.first_pts_s)
        else:
            frame, times = meta["source_first_frame"], item.times
        if (frame != first or first < 0 or first + len(item) > self.total
                or not np.allclose(times, self.timing.segment(first, first+len(item)),
                                   rtol=0., atol=2e-6)):
            raise ValueError("表演参数的帧号或视频帧时间与素材不同，请重新关联完整原视频")

    def verify_repair_source(self, item, first):
        """Repair reads the linked original. Check the whole analyzed range, not just its anchor."""
        if not self.video or self.size != (item.width, item.height) or abs(self.fps - item.fps) >= .01:
            raise ValueError("镜头修正需要与分析时尺寸、帧率一致的原始视频")
        self.verify_timing(item, first)
        stop = first + len(item)
        if (first < 0 or stop > self.total or
                not np.allclose(item.times, self.timing.segment(first, stop), rtol=0., atol=2e-6)):
            raise ValueError("原片与分析结果的视频帧时间不符，无法单独修正镜头")

    def __getitem__(self, i):
        if isinstance(i, slice):
            return Selection(self, range(len(self))[i])
        if i < 0:
            i += self.total
        if i < 0 or i >= self.total:
            raise IndexError(i)
        if not self.video:
            # An image editor may have replaced a still since the last preview.
            stamp = file_signature(self.paths[i])
            if i != self._pos or self._image_stamp != stamp:
                self._cached = read_image(self.paths[i])
                self._pos, self._image_stamp = i, stamp
            return self._cached
        if i == self._pos:
            return self._cached
        # Sequential analysis needs only the current image. Retain neighbors
        # after a jump, then drop them once the decoder resumes a long scan.
        if self._cache_limit and self._cached is not None and i != self._pos+1:
            self._scrub_budget = 8
            self._remember(self._pos, self._cached)
        if i in self._recent:
            # A cache hit must not change the decoder position.
            self._recent.move_to_end(i)
            return self._recent[i]
        if self._indexed is not None:
            frame = self._indexed.read(i)
        else:
            import cv2
            if self._cap is None:
                raise ValueError("视频解码器已关闭，请重新载入素材")
            if i != self._pos + 1:
                if not self._cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                    raise ValueError(f"视频无法定位到第 {i + 1} 帧")
            ok, frame = self._cap.read()
            if not ok:
                self._pos = -2
                raise ValueError(f"第 {i + 1} 帧解码失败，未跳过坏帧")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.crop:
            left, top, width, height = self.crop
            if left+width > frame.shape[1] or top+height > frame.shape[0]:
                raise ValueError("表演参数的裁剪范围超出原片，请重新关联完整原视频")
            frame = frame[top:top+height, left:left+width].copy()
        if self._scrub_budget:
            self._scrub_budget -= 1
            if self._scrub_budget:
                self._remember(i, frame)
            else:
                self._recent.clear()
                self._recent_bytes = 0
        self._cached, self._pos = frame, i
        return frame


class Selection:
    def __init__(self, media, indices):
        self.media, self.indices = media, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return Selection(self.media, self.indices[i])
        frame = self.media[self.indices[i]]
        if frame.shape[:2] != self.media.size[::-1]:
            # Keep camera and landmark coordinates consistent for a multi-image take.
            canvas = ImageOps.pad(Image.fromarray(frame), self.media.size, color=(0, 0, 0))
            return np.asarray(canvas)
        return frame


SNAPSHOT_TITLE_LIMIT = 48


def snapshot_title(value):
    """Preserve printable punctuation for the editor. Never use the title as a path."""
    value = value.strip()
    return "".join(c if c.isprintable() and c not in '/\\:*?"<>|' else "_"
                   for c in value[:SNAPSHOT_TITLE_LIMIT]).strip()


def snapshot_slug(name):
    """The same safe, bounded directory prefix is used for preview and publishing."""
    return "".join(c if c.isalnum() or c in "_- " else "_" for c in name[:SNAPSHOT_TITLE_LIMIT]).strip()


@contextmanager
def publish(directory, name):
    """Keep incomplete files private. Each successful run gets a fresh folder."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = snapshot_slug(name) or "GNM"
    with tempfile.TemporaryDirectory(dir=directory, prefix=".gnm-") as scratch:
        temp = Path(scratch) / "content"
        temp.mkdir()
        prefix = f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
        final = directory / prefix
        counter = 1
        while final.exists():
            final = directory / f"{prefix}_{counter:02d}"
            counter += 1
        yield temp, final
        temp.rename(final)


def _tracking_cache(track, coarse):
    """Reuse unmodified observations without duplicating a second full track on disk."""
    signature = track.source.get("studio_track")
    if not signature or (track.mode, track.fps, track.width, track.height) != (
            coarse.mode, coarse.fps, coarse.width, coarse.height):
        return None
    for name in ("boxes", "points", "sigmas", "shots", "times"):
        if not np.array_equal(getattr(track, name), getattr(coarse, name)):
            return None
    return {"signature": signature, "valid": np.packbits(track.valid).tobytes().hex()}


def _cached_track(data, coarse, api):
    if not isinstance(data, dict) or coarse is None:
        return None
    signature, valid = data.get("signature"), data.get("valid")
    if (not isinstance(signature, str) or len(signature) != 64 or
            not isinstance(valid, str) or len(valid) != 2*((len(coarse)+7)//8)):
        return None
    try:
        bits = np.frombuffer(bytes.fromhex(valid), dtype=np.uint8)
    except ValueError:
        return None
    if len(bits) * 8 < len(coarse):
        return None
    source = {k: coarse.meta[k] for k in ("glr", "landmark_indices", "tracking", "tracking_acceleration", "glr_review", "portable_crops", "cut_frames", "hold_analysis",
              "source_first_frame", "source_start_seconds", "source_last_time_seconds", "source_sample_sha256", "source_content_sha256",
              "source_display_mirrored", "source_decode", "source_crop_xywh",
              "source_last_duration_seconds", "max_cfr_error_seconds") if k in coarse.meta}
    source["studio_track"] = signature
    return api.Track(valid=np.unpackbits(bits, count=len(coarse)).astype(bool), source=source,
                     **{k: getattr(coarse, k) for k in ("boxes", "points", "sigmas", "shots", "fps",
                                                       "width", "height", "mode", "times")})


def _snapshot_digest(path, progress=None):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        total = max(1, os.fstat(stream.fileno()).st_size)
        while True:
            if progress:
                progress(stream.tell(), total, f"核对工程文件 {path.name}")
            block = stream.read(4 << 20)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def save_project(directory, name, media, take, card, state, api, original=None, track=None, offline=None):
    with publish(directory, name) as (temp, final):
        paths = media.paths if media else offline[0] if offline else ()
        scene = {"format": "gnm-studio", "version": 1, "state": state,
                 "sources": [relative(p, final) for p in paths],
                 "contents": []}
        if media:
            scene["media"] = media.specification()
        elif offline and offline[1] is not None:
            scene["media"] = offline[1]
        for key, value in (("take", take), ("card", card), ("original", original)):
            if value is not None:
                api.save_take(temp / (key + ".npz"), value)
                scene["contents"].append(key)
        if track is not None and take is None:
            api.save_track(temp / "track.npz", track)
            scene["contents"].append("track")
        elif track is not None:
            cached = _tracking_cache(track, original if original is not None else take)
            if cached:
                scene["tracking_cache"] = cached
        # Paired files may be individually valid but belong to different runs.
        scene["content_sha256"] = {k: _snapshot_digest(temp/(k+".npz")) for k in scene["contents"]}
        document = json.dumps(scene, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        if len(document) > 64*1024**2:
            raise ValueError("工程清单超过 64 MiB，请将素材分批保存")
        (temp / "scene.json").write_bytes(document)
    return final / "scene.json"


def relink_paths(files, reference):
    """Expand a single selection only when the saved ordered photo digest can verify it."""
    if reference is None or len(files) != 1:
        return files
    paths, saved = reference
    if (len(paths) < 2 or not isinstance(saved, dict) or saved.get("video")
            or not saved.get("photo_order_sha256")):
        return files
    chosen = Path(files[0])
    missing = [i for i, path in enumerate(paths) if not path.is_file()]
    if len(missing) == 1:
        return [chosen if i == missing[0] else p for i, p in enumerate(paths)]
    # Multiple original folders can be gathered in one place. Only infer
    # an order when the original basenames identify the source files.
    originals = {}
    for path in paths:
        key = path.name.casefold()
        if originals.setdefault(key, path) != path:
            raise ValueError(f"原目录中有同名照片，请按原顺序选择全部 {len(paths)} 张照片")
    if chosen.name.casefold() in originals:
        return [chosen.parent / p.name for p in paths]
    raise ValueError(f"请选择原顺序的全部 {len(paths)} 张照片，或在整体迁移后的目录中选择一张原名照片")


def open_project(path, api, progress=None, *, allow_offline=False):
    path = Path(path)
    if path.stat().st_size > 64*1024**2:
        raise ValueError("工程清单异常大")
    scene = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(scene, dict) or scene.get("format") != "gnm-studio"
            or scene.get("version") != 1):
        raise ValueError("请选择 GNM Studio 生成的 scene.json")
    state, sources = scene.get("state"), scene.get("sources")
    if (not isinstance(state, dict) or not isinstance(sources, list)
            or any(k in state for k in ("_track", "_offline", "_source_error"))):
        raise ValueError("工程状态或素材列表损坏")
    if any(not isinstance(p, str) or not p or "\x00" in p or "://" in p
           or p.replace("\\", "/").startswith("//") for p in sources):
        raise ValueError("工程包含无效素材路径，请重新关联到本地文件")
    contents = scene.get("contents")
    if contents is not None and (not isinstance(contents, list) or
            any(k not in ("take", "card", "original", "track") for k in contents)
            or len(set(contents)) != len(contents)):
        raise ValueError("工程文件列表损坏")
    digests = scene.get("content_sha256")
    if "content_sha256" in scene and (contents is None or not isinstance(digests, dict)
            or set(digests) != set(contents)
            or any(not isinstance(v, str) or len(v) != 64 for v in digests.values())):
        raise ValueError("工程文件校验清单损坏，请使用同一快照中的全部文件")
    def load(key):
        file = path.parent / (key + ".npz")
        if contents is None:
            if key == "track" or not file.is_file():
                return None
        elif key not in contents:
            return None
        if not file.is_file():
            raise FileNotFoundError(f"工程缺少 {file.name}，请还原完整快照目录")
        revision = file_signature(file)
        if digests is not None and _snapshot_digest(file, progress) != digests[key]:
            raise ValueError(f"工程中的 {file.name} 与保存时不一致，请还原同一快照中的文件")
        result = api.load_track(file) if key == "track" else api.load_take(file)
        if file_signature(file) != revision:
            raise ValueError(f"读取期间 {file.name} 已改变，请重新打开工程")
        return result
    take, card, original = load("take"), load("card"), load("original")
    track = load("track")
    if track is not None:
        if take is not None:
            raise ValueError("工程包含冲突的跟踪和三维主轨道")
        state["_track"] = track
    elif take is not None:
        track = _cached_track(scene.get("tracking_cache"), original if original is not None else take, api)
        if track is not None:
            state["_track"] = track
    if original is not None and (take is None or len(original) != len(take)
            or (original.width, original.height, original.fps) != (take.width, take.height, take.fps)
            or original.mode != take.mode or not np.array_equal(original.shots, take.shots)
            or not np.array_equal(original.times, take.times)):
        raise ValueError("精修前后的参数与时间线不匹配")
    if card is not None and not card.valid.any():
        raise ValueError("工程角色卡没有有效帧")
    offset = state.get("offset", 0)
    if type(offset) is not int or not 0 <= offset <= 1_000_000_000:
        raise ValueError("工程选段起始位置无效")
    paths = [path.parent / p for p in sources]
    missing = any(not p.is_file() for p in paths)
    recorded = scene.get("media")
    if missing:
        state["_offline"] = (paths, recorded)
    media = None
    if paths and not missing:
        try:
            media = Media(paths, progress=progress, **input_options(recorded))
            media.verify_specification(recorded)
            timeline = take if take is not None else track
            if timeline is not None and (offset + len(timeline) > media.total
                    or media.size != (timeline.width, timeline.height)
                    or media.video and abs(media.fps - timeline.fps) > .01):
                raise ValueError("素材尺寸、帧率或时长与保存的分析参数不匹配")
            for item in (take, original, track):
                if item is not None:
                    media.verify_timing(item, offset)
            if media.timing.pts is not None:
                for item in (take, original, track):
                    if item is not None:
                        media.bind_timing(item, offset, analysis=False)
        except BaseException as error:
            if media is not None:
                media.close()
            if not allow_offline or not isinstance(error, (OSError, ValueError)):
                raise
            state["_offline"] = (paths, recorded)
            state["_source_error"] = str(error)
            media, missing = None, True
    return media, take, card, original, state, missing


def source_offset(take):
    """Recover source ordinals from a trimmed NPZ, including old CFR exports."""
    if take.mode != "video" and "source_first_frame" not in take.meta:
        return 0
    frame = take.first_frame
    if not 0 <= frame <= 1_000_000_000:
        raise ValueError("表演参数的源视频起始帧无效")
    return frame


def frame_seconds(item, i):
    """Time of frame i, allowing an exclusive end at len(item)."""
    if i < len(item):
        return float(item.times[i])
    return float(item.times[-1]) + (recorded_last_duration(item) or 1. / item.fps)


def clock_frame(text, floor, last, seconds_at):
    """Locate the displayed frame on a CFR or VFR clock, without decoding or allocating a timeline."""
    value = text.strip().translate(str.maketrans("：．，,", ":..."))
    if len(value) > 24 or not re.fullmatch(r"(?:\d+:){0,2}\d+(?:\.\d{1,3})?", value):
        raise ValueError("请输入秒数或 分:秒.毫秒，例如 1:23.500")
    fields = value.split(":")
    whole, _, fraction = fields[-1].partition(".")
    if len(fields) > 1 and (int(whole) >= 60 or len(fields) == 3 and int(fields[1]) >= 60):
        raise ValueError("冒号后的分、秒应在 0 到 59 之间")
    seconds = int(whole)
    if len(fields) > 1:
        seconds += int(fields[-2]) * 60
    if len(fields) == 3:
        seconds += int(fields[0]) * 3600
    target_ms = seconds * 1000 + int(fraction.ljust(3, "0"))
    if floor > last or target_ms < round(seconds_at(floor) * 1000) or target_ms >= round(seconds_at(last + 1) * 1000):
        raise ValueError("时间超出当前素材范围，请检查起始时间和片尾")
    # Use the same rounding as the clock, so a time copied from a 29.97 fps
    # or variable-rate frame selects that frame, not the preceding one.
    lo, hi = floor, last + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if round(seconds_at(mid) * 1000) <= target_ms:
            lo = mid
        else:
            hi = mid
    return lo


@lru_cache(maxsize=32)
def _camera_curve(a, b):
    # Reuse the same interpolation for consecutive preview and output frames.
    return Slerp([0., 1.], Rotation.from_euler("yxz", [a, b], degrees=True))


def blend_position(frame, first, last, seconds=None):
    """Use presentation time so transitions don't speed up when video cadence changes."""
    if frame <= first or last <= first:
        return 0.
    if frame >= last:
        return 1.
    linear = (frame - first) / (last - first)
    if seconds is not None:
        start, end = seconds(first), seconds(last)
        if end > start:
            timed = (seconds(frame) - start) / (end - start)
            if abs(linear - timed) > 1e-10:
                return min(1., max(0., float(timed)))
    return linear


def camera_values(state, frame, first, last, *, seconds=None):
    static = {k: state[k] for k in ("yaw", "pitch", "roll", "zoom")}
    start, end = state.get("cam_a"), state.get("cam_b")
    if not (start and end and state.get("motion") and last > first):
        return static
    t = blend_position(frame, first, last, seconds)
    if t == 0.0 or t == 1.0:
        return (start if t == 0.0 else end).copy()
    # Matches raster.orbit's extrinsic Y(-yaw), X(pitch), Z(roll) order.
    sequence = _camera_curve(*[(-key["yaw"], key["pitch"], key["roll"]) for key in (start, end)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
        yaw, pitch, roll = sequence(t).as_euler("yxz", degrees=True)
    return dict(yaw=float(-yaw), pitch=float(pitch), roll=float(roll),
                zoom=start["zoom"] + t * (end["zoom"] - start["zoom"]))


def render(engine, take, i, state, image=None, bounds=None, camera=None, preview=False):
    width, height = SIZES[state["size"]]
    width, height = width or take.width, height or take.height
    scale = min(1., 960 / max(width, height)) if preview and state["fast_preview"] else 1.
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    angle = np.deg2rad(state["light"])
    ss = 2 if state["supersample"] and not preview else 1
    if width * height * ss * ss > MAX_RENDER_PIXELS:
        raise ValueError("渲染画幅过大，请降低输出分辨率或关闭超采样")
    return engine.render(take, index=i, mode=VIEWS[state["view"]], image=image,
                         width=width, height=height, region=REGIONS[state["region"]],
                         dilate=round(state["dilate"] * scale), feather=round(state["feather"] * scale),
                         invert=state["invert"], flip_y=state["flip_y"], depth_range=bounds,
                         supersample=ss, opacity=state["opacity"], line_width=state["line_width"] * scale,
                         light=(.72*np.sin(angle), .72*np.cos(angle), .71),
                         **(camera or camera_values(state, i, 0, len(take) - 1)))


def ffmpeg():
    portable = ROOT / "bin" / "ffmpeg.exe"
    path = str(portable) if portable.is_file() else shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("导出视频需要 bin/ffmpeg.exe 或系统 FFmpeg")
    return path


# Materialise delayed starts and internal gaps as silence. Ignore sub-ms
# timestamp rounding in MKV so continuous samples are never re-cut per packet.
_AUDIO_CLOCK = "aresample=async=1:first_pts=0:min_hard_comp=0.002"


def _run_conversion(args, staging, progress, estimate, action):
    with tempfile.TemporaryFile(dir=staging) as log:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            latest = [0]
            def read_status():
                for line in proc.stdout:
                    if line.startswith(b"frame=") and line[6:].strip().isdigit():
                        latest[0] = int(line[6:])
            reader = threading.Thread(target=read_status, daemon=True)
            reader.start()
            try:
                while proc.poll() is None:
                    progress(min(estimate, latest[0]), estimate, f"{action} · 已处理 {latest[0]} 帧")
                    try:
                        proc.wait(timeout=.15)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                reader.join()
            if proc.returncode:
                log.seek(0)
                raise RuntimeError("恒帧率转换失败\n" + log.read().decode("utf8", errors="replace")[-900:])


def convert_video(source, output, fps, progress):
    """Create a local constant-rate copy. Keep the original and never publish partial output."""
    import av
    source = Path(source).resolve()
    if not source.is_file() or source.suffix.lower().lstrip(".") not in MOVIES:
        raise ValueError("请选择本机视频文件")
    try:
        rate = Fraction(str(fps)).limit_denominator(100000)
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise ValueError("请输入目标帧率，例如 25 或 30000/1001") from error
    if not 1 <= rate <= 240:
        raise ValueError("转换帧率应在 1 到 240 之间")
    progress(0, 1, "检查视频时间基")
    with av.open(str(source), options={"protocol_whitelist": "file"}) as container:
        if not container.streams.video:
            raise ValueError("素材没有可用的视频流")
        stream = container.streams.video[0]
        turns, mirror = display_transform(source, stream)
        duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                    else (container.duration or 0) / av.time_base)
    estimate = max(1, round(duration * float(rate)))
    with publish(output, source.stem + "_CFR") as (staging, folder):
        name = "constant.mp4"
        filters = mirror_filters(turns) if mirror else ""
        stage_video = staging / ("oriented.mp4" if mirror else name)
        args = [ffmpeg(), "-nostdin", "-v", "error", "-n", "-progress", "pipe:1",
                *(["-noautorotate"] if mirror else []),
                "-protocol_whitelist", "file", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
                *(["-metadata:s:v:0", "rotate=0"] if mirror else []),
                "-vf", filters + f"fps={rate.numerator}/{rate.denominator},pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", "-af", _AUDIO_CLOCK, "-c:a", "aac",
                "-b:a", "192k", "-map_metadata", "-1", "-movflags", "+faststart", str(stage_video)]
        _run_conversion(args, staging, progress, estimate, "转为恒帧率")
        if mirror:
            # Some FFmpeg builds keep the source matrix after -noautorotate,
            # even with rotate=0. Strip it on a stream copy, without re-encoding.
            mux = [ffmpeg(), "-nostdin", "-v", "error", "-n", "-progress", "pipe:1",
                   "-protocol_whitelist", "file", "-i", str(stage_video), "-map", "0", "-c", "copy",
                   "-metadata:s:v:0", "rotate=0", "-movflags", "+faststart", str(staging / name)]
            _run_conversion(mux, staging, progress, estimate, "核对镜像方向")
            stage_video.unlink()
        with av.open(str(staging / name)) as check:
            stream = check.streams.video[0]
            if mirror and display_transform(staging / name, stream) != (0, False):
                raise ValueError("无法清除已应用的镜像标记，未发布该副本")
            if not stream.frames or abs(float(stream.average_rate) - float(rate)) > .001:
                raise ValueError("输出帧数或帧率异常，未发布该副本")
            progress(stream.frames, stream.frames, f"转换完成 · {stream.frames} 帧")
    return folder / name


class Encoder:
    def __init__(self, path, width, height, fps, audio=None, offset=0.0, duration=None):
        self.path = path
        rate = Fraction(float(fps)).limit_denominator(100000)
        args = [ffmpeg(), "-nostdin", "-v", "error", "-n", "-f", "rawvideo",
                "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
                "-framerate", f"{rate.numerator}/{rate.denominator}", "-i", "pipe:0"]
        if audio is not None:
            args.extend(["-ss", f"{offset:.9f}", "-protocol_whitelist", "file", "-i", str(audio), "-map", "0:v:0",
                         "-map", "1:a:0?", "-af", _AUDIO_CLOCK + ",apad", "-shortest", "-c:a", "aac", "-b:a", "192k"])
            if duration is not None:
                args.extend(["-t", f"{duration:.9f}"])
        args.extend(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "17",
                     "-pix_fmt", "yuv420p", "-map_metadata", "-1", "-movflags", "+faststart", str(path)])
        self.log = tempfile.TemporaryFile(dir=path.parent)
        try:
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=self.log,
                                            stdout=subprocess.DEVNULL,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            self.log.close()
            raise

    def failure(self):
        self.log.seek(max(0, os.fstat(self.log.fileno()).st_size - 4096))
        detail = self.log.read(4096).decode("utf8", errors="replace").strip()[-900:]
        return RuntimeError("视频编码失败，请检查输出目录可用空间与原片音轨\n" + detail)

    def add(self, image):
        # BufferedWriter accepts contiguous memory. Avoid a full-size bytes copy per frame.
        try:
            self.process.stdin.write(memoryview(np.ascontiguousarray(image, dtype=np.uint8)).cast("B"))
        except OSError as error:
            self.abort()
            self.process.wait()
            raise self.failure() from error

    def abort(self):
        if self.process.poll() is None:
            try:
                self.process.terminate()
            except OSError:
                if self.process.poll() is None:
                    raise

    def finish(self, cancel=False):
        try:
            if cancel:
                self.abort()
            error = None
            try:
                self.process.stdin.close()
            except OSError as exc:
                error = exc
            code = self.process.wait()
            if not cancel and (code or error):
                raise self.failure() from error
        finally:
            self.log.close()


def movie_clock(take, first, last):
    """Relative frame boundaries including the exclusive end. None is exact CFR."""
    times = np.r_[take.times[first:last+1], frame_seconds(take, last+1)].astype(np.float64)
    times -= times[0]
    if np.max(np.abs(times - np.arange(len(times))/take.fps)) < 2e-6:
        return None
    edges = np.rint(times * 1_000_000).astype(np.int64)
    if np.any(np.diff(edges) <= 0):
        raise ValueError("视频输出需要严格递增的时间戳，请先按 Ctrl+T 转为恒帧率副本")
    return edges


class TimedEncoder:
    """Encode one output frame per source PTS, then attach the matching local audio slice."""

    def __init__(self, path, width, height, fps, audio, offset, edges, progress):
        import av
        self.path, self.audio, self.offset = path, audio, offset
        self.edges, self.progress = edges, progress
        self.frame_index = self.packet_index = 0
        self.video = path.with_name(".picture.mp4") if audio else path
        self.tick = Fraction(1, 1_000_000)
        self.container = av.open(str(self.video), mode="w",
                                 options={"movflags": "+faststart", "video_track_timescale": "1000000"})
        try:
            rate = Fraction(float(fps)).limit_denominator(100000)
            self.stream = self.container.add_stream("libx264", rate=rate, options={"crf": "17", "bf": "0"})
            context = self.stream.codec_context
            context.width, context.height = width + width%2, height + height%2
            context.pix_fmt = "yuv420p"
            self.stream.time_base = context.time_base = self.tick
            context.thread_count = 4
        except Exception as error:
            self.container.close()
            raise RuntimeError("无法初始化变帧率视频编码器，可先用 Ctrl+T 制作恒帧率副本") from error

    def _write(self, frame):
        for packet in self.stream.encode(frame):
            i = self.packet_index
            if packet.pts != int(self.edges[i]) or packet.time_base != self.tick:
                raise ValueError("编码器更改了原始帧时间，已停止导出")
            packet.duration = int(self.edges[i+1] - self.edges[i])
            self.container.mux(packet)
            self.packet_index += 1

    def add(self, image):
        import av
        h, w = image.shape[:2]
        if h%2 or w%2:
            image = np.pad(image, ((0, h%2), (0, w%2), (0, 0)))
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts, frame.time_base = int(self.edges[self.frame_index]), self.tick
        self._write(frame)
        self.frame_index += 1

    def finish(self, cancel=False):
        try:
            if not cancel:
                self._write(None)
                if self.packet_index != len(self.edges)-1:
                    raise ValueError("视频编码帧数与选段不一致")
        finally:
            self.container.close()
        if cancel or not self.audio:
            return
        args = [ffmpeg(), "-nostdin", "-v", "error", "-n", "-i", str(self.video),
                "-ss", f"{self.offset:.9f}", "-protocol_whitelist", "file", "-i", str(self.audio),
                "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-af", _AUDIO_CLOCK + ",apad",
                "-c:a", "aac", "-b:a", "192k", "-t", f"{int(self.edges[-1])/1e6:.6f}",
                "-map_metadata", "-1", "-movflags", "+faststart", str(self.path)]
        with tempfile.TemporaryFile(dir=self.path.parent) as log:
            with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
                try:
                    while proc.poll() is None:
                        self.progress(self.frame_index, self.frame_index, "合并选段音轨")
                        try:
                            proc.wait(timeout=.15)
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()
                if proc.returncode:
                    log.seek(0)
                    raise RuntimeError("视频音轨合并失败\n" + log.read().decode("utf8", errors="replace")[-900:])
        self.video.unlink()


@dataclass
class Export:
    engine: object
    api: object
    take: object
    state: dict
    media: Media | None
    offset: int
    first: int
    last: int
    current: int
    fmt: str
    output: str
    name: str
    curves: dict | None = None
    render_workers: int = 1
    quality_result: dict | None = None

    def run(self, progress):
        if self.fmt not in (*FORMATS, ALEMBIC, *quality.MODES):
            raise ValueError("未知的导出格式，请重新选择")
        single = self.fmt == quality.STILL or self.fmt in SINGLE_FRAME
        if single and not 0 <= self.current < len(self.take):
            raise ValueError("当前帧不在已分析范围内")
        if single and not self.take.valid[self.current]:
            raise ValueError("当前帧未检测到有效人脸，请选择其他帧")
        if not single and not (0 <= self.first <= self.last < len(self.take)):
            raise ValueError("请把入点与出点设置在已分析范围内")
        progress(0, 1, "准备导出")
        motion_clock = None
        with publish(self.output, self.name) as (folder, final):
            if self.fmt in quality.MODES:
                self.quality_result = quality.render(self, folder, progress)
            elif self.fmt.startswith("静态网格"):
                vertices, faces = self.engine.mesh(self.take, index=self.current,
                                                  **self.camera(self.current))
                ext = self.fmt.split()[-1].lower()
                self.api.save_mesh(folder / f"head.{ext}", vertices, faces)
            elif self.fmt.startswith(("OpenXR", "Live2D")):
                if self.curves is None:
                    self.curves = self.engine.curves(self.take.slice(self.first, self.last + 1),
                                                     progress=progress)
                if self.fmt.startswith("Live2D"):
                    mapping = live2d_mapping(self.state.get("live2d", {}))
                    self.api.save_live2d(folder / "performance.motion3.json", self.curves,
                                         mapping=mapping, progress=progress, split_long=True)
                    from desktop.live_clock import write_clocks
                    motion_clock = write_clocks(folder, self.curves, self.offset + self.first + 1, progress)
                else:
                    self.api.save_curves(folder / ("curves." + self.fmt.split()[-1].lower()), self.curves)
            elif self.fmt.startswith("动画 GLB"):
                sub = self.take.slice(self.first, self.last + 1)
                if not np.all(sub.valid):
                    raise ValueError("动画 GLB 选段有无效帧。请在表演面板补齐短缺口，或调整入点和出点")
                self.api.save_animation(folder / "performance.glb", self.engine, sub, progress=progress)
            elif self.fmt == ALEMBIC:
                from desktop.alembic_export import save_alembic
                sub = self.take.slice(self.first, self.last + 1)
                if not np.all(sub.valid):
                    raise ValueError("Alembic 选段有无效帧。请补齐短缺口，或调整入点和出点")
                save_alembic(folder, self.engine, sub, progress=progress,
                             first_frame=self.offset + self.first + 1)
            elif self.fmt == "表演参数 NPZ":
                self.api.save_take(folder / "performance.npz", self.take.slice(self.first, self.last + 1))
            elif self.fmt in ("角色多视角", "三机位九宫格"):
                self.views(folder, progress)
            else:
                self.frames(folder, progress, single)
            # Reject a late edit to an overlay or soundtrack before publishing.
            if self.media is not None:
                with_audio = (self.fmt.endswith("MP4") and self.state.get("audio", True))
                uses_image = (self.fmt == "对照视频 MP4" or
                              self.fmt in ("当前帧 PNG", "透明 PNG", "PNG 序列", "透明 PNG 序列", "视频 MP4") and
                              self.state.get("view") in ("叠加", "关键点"))
                if self.media.video and (with_audio or uses_image):
                    self.media.verify_video_file(progress=progress)
                elif uses_image and self.media.photo_fingerprint(progress) != self.media.photo_order_hash:
                    raise ValueError("导出期间照片内容已改变，未发布本次结果")
            self.write_manifest(folder, single, motion_clock)
            progress(1, 1, "导出完成")
        return final

    def write_manifest(self, folder, single, motion_clock=None):
        """Save a reproducible recipe without embedding paths, pictures or private labels."""
        from gnmstudio import __version__
        start, end = ((self.current, self.current) if single else (self.first, self.last))
        ids = slice(start, end + 1)
        meta = self.take.meta
        keys = ("view", "size", "region", "invert", "dilate", "feather", "flip_y", "supersample",
                "yaw", "pitch", "roll", "zoom", "motion", "cam_a", "cam_b", "light", "opacity",
                "line_width", "strength", "smooth", "gap", "neutral", "pose", "eyes", "mirror",
                "use_card", "translation", "eye_link", "eye_strength", "gaze_x", "gaze_y",
                "head_yaw", "head_pitch", "head_roll", "original", "camera",
                "smile", "blink_left", "blink_right", "jaw", "brows", "pucker", "cheeks",
                "face_a", "face_b", "expression_motion", "steps", "fast_video")
        recipe = {
            "schema": 1, "app_version": __version__, "format": self.fmt, "fps": self.take.fps,
            "source_size": [self.take.width, self.take.height],
            "timeline_frames_1based": [int(self.offset + start + 1), int(self.offset + end + 1)],
            "time_s": [float(self.take.times[start]), float(self.take.times[end])],
            "valid": int(self.take.valid[ids].sum()), "interpolated": int(self.take.interpolated[ids].sum()),
            "model": {k: meta[k] for k in ("variant", "version", "glr", "glr_review", "gmr", "signature", "tracking", "tracking_acceleration",
                                             "prediction", "cuda_fused_graph", "tensor_core", "camera_source", "space", "rotation") if k in meta},
            "controls": {k: self.state[k] for k in keys if k in self.state},
            "camera_at_start": self.camera(start), "camera_at_end": self.camera(end),
        }
        if self.quality_result is not None:
            recipe["quality_render"] = self.quality_result
            for key in ("view", "region", "supersample", "dilate", "feather", "invert", "flip_y",
                        "opacity", "line_width"):
                recipe["controls"].pop(key, None)
        if self.fmt.startswith("Live2D"):
            recipe["live2d"] = live2d_mapping(self.state.get("live2d", {}))
            if motion_clock is not None:
                recipe["live2d_clock"] = motion_clock
        if self.take.mode == "video":
            # Report boundaries actually present in the exported result. The next
            # analysis may have a different editor override that has not run yet.
            cuts = np.flatnonzero(np.diff(self.take.shots[ids])) + start + self.offset + 2
            recipe["shot_boundaries"] = {
                "mode": "custom" if meta.get("cut_frames") is not None else "automatic",
                "cut_frames_1based": cuts.tolist(),
            }
        if meta.get("source_decode") == "float_rgb" or is_relative_clip(meta):
            recipe["source_decode"] = "float_rgb"
            recipe["source_crop_xywh"] = meta.get("source_crop_xywh")
        if self.fmt.endswith("MP4"):
            recipe["duration_s"] = frame_seconds(self.take, end+1) - float(self.take.times[start])
            recipe["timing"] = "CFR" if movie_clock(self.take, start, end) is None else "VFR"
            recipe["render_workers"] = self.render_workers
        if "refinement" in meta:
            recipe["refinement"] = {k: meta["refinement"][k] for k in (
                                     "backend", "steps", "executed_steps", "fast_video", "fast_video_requested")
                                     if k in meta["refinement"]}
        if isinstance(meta.get("shot_repairs"), list):
            repairs = []
            for item in meta["shot_repairs"]:
                if not isinstance(item, dict) or not all(type(item.get(k)) is int for k in ("first", "last")):
                    continue
                if item["first"] > end or item["last"] < start:
                    continue
                record = {k: item[k] for k in ("tracking", "prediction", "valid", "refit_steps", "glr_review", "tracking_acceleration", "cuda_fused_graph", "tensor_core")
                          if k in item}
                record["shot_frames_1based"] = [self.offset+1+item[k] for k in ("first", "last")]
                anchor = item.get("anchor")
                record["anchor_frame_1based"] = self.offset+1+anchor if type(anchor) is int else None
                if item.get("partial_source"):
                    record["partial_source"] = True
                repairs.append(record)
            if repairs:
                recipe["shot_repairs"] = repairs
        (folder / "manifest.json").write_text(json.dumps(recipe, ensure_ascii=False, allow_nan=False,
                                                         indent=2), encoding="utf-8")

    def camera(self, i):
        def seconds(frame):
            if self.media is not None:
                return self.media.timing.seconds(frame + self.offset)
            return frame_seconds(self.take, frame)
        return camera_values(self.state, i, self.first, self.last, seconds=seconds)

    def views(self, folder, progress):
        from PIL import Image
        grid = self.fmt == "三机位九宫格"
        angles = (-45, 0, 45) if grid else (-90, -45, 0, 45, 90)
        levels = (0.0, 0.65, 1.3) if grid else (1.0,)
        sheet = None
        for row, level in enumerate(levels):
            sub = self.take.slice(self.current, self.current + 1)
            edited = self.api.edit(sub, strength=level) if level != 1.0 else sub
            for col, yaw in enumerate(angles):
                progress(row * len(angles) + col, len(levels) * len(angles), "生成角色视图")
                rgb, _ = render(self.engine, edited, 0, {**self.state, "view": "白模"},
                                camera={**self.camera(self.current), "yaw": yaw})
                im = Image.fromarray(rgb)
                im.save(folder / f"view_{row:02d}_{yaw:+04d}.png")
                if grid:
                    im.thumbnail((768, 768), Image.Resampling.LANCZOS)
                    if sheet is None:
                        sheet = Image.new("RGB", (im.width * 3, im.height * 3))
                    sheet.paste(im, (im.width * col, im.height * row))
        if sheet is not None:
            sheet.save(folder / "contact_sheet.png")

    def movie_writer(self, folder, width, height, clock, progress):
        source, offset = None, 0.
        if self.media and self.media.video and self.state.get("audio", True):
            source = self.media.paths[0]
            timing = self.media.timing
            offset = max(0., timing.first_pts_s - timing.source_origin_s
                         + timing.seconds(self.offset + self.first))
        args = (folder / "render.mp4", width, height, self.take.fps, source, offset)
        return (Encoder(*args, duration=(self.last-self.first+1)/self.take.fps) if clock is None
                  else TimedEncoder(*args, clock, progress))

    def frames(self, folder, progress, single):
        movie = self.fmt.endswith("MP4")
        compare = self.fmt == "对照视频 MP4"
        alpha = self.fmt.startswith("透明")
        if self.media is not None and self.media.video and (
                compare or self.state["view"] in ("叠加", "关键点") or movie and self.state.get("audio", True)):
            self.media.verify_video_file(progress=progress)
            self.media.verify_timing(self.take, self.offset)
        if (self.media is not None and not self.media.video
                and (compare or self.state["view"] in ("叠加", "关键点"))
                and self.media.photo_fingerprint(progress) != self.media.photo_order_hash):
            raise ValueError("照片内容已改变，请恢复原照片或重新分析后再叠加导出")
        if (compare or self.state["view"] == "叠加") and self.media is None:
            raise ValueError("此输出需要原始素材，请先重新关联")
        indices = [self.current] if single else range(self.first, self.last + 1)
        if self.state["view"] == "原图":
            raise ValueError("先选择白模、叠加、深度等输出图层")
        ranges = self.api.depth_ranges(self.take) if self.state["view"] == "深度" else {}
        clock = movie_clock(self.take, self.first, self.last) if movie else None
        writer = None
        self.render_workers = 1
        if movie and self.take.mode == "video":
            sw, sh = SIZES[self.state["size"]]
            original_pixels = self.take.width * self.take.height
            mw, mh = getattr(self.media, "size", (0, 0))
            self.render_workers = render_queue.choose(
                self.engine, self.api, len(indices), self.state["view"], sw * sh or original_pixels,
                max(mw * mh, original_pixels), self.state["supersample"])

        def prepare(i):
            image = None
            if self.media is not None and (compare or self.state["view"] in ("叠加", "关键点")):
                image = self.media[:][i + self.offset]
            return image, (self.take, i, self.state, image, ranges.get(int(self.take.shots[i])), self.camera(i))

        frames = render_queue.ordered(self.engine, self.api, self.render_workers, indices, prepare, render, progress)
        try:
            for i, image, rgb, mask in frames:
                if movie:
                    height, width = rgb.shape[:2]
                    if compare:
                        if image.shape[:2] != rgb.shape[:2]:
                            image = np.asarray(ImageOps.pad(Image.fromarray(image), (width, height)))
                        rgb = np.concatenate((image, rgb), axis=1)
                        width *= 2
                    if writer is None:
                        writer = self.movie_writer(folder, width, height, clock, progress)
                    writer.add(rgb)
                else:
                    im = Image.fromarray(rgb)
                    if alpha:
                        im.putalpha(Image.fromarray(np.rint(np.clip(mask, 0, 1) * 255).astype(np.uint8)))
                    im.save(folder / f"frame_{i + self.offset + 1:06d}.png")
        except BaseException:
            if writer:
                writer.finish(cancel=True)
            raise
        finally:
            frames.close()
        if writer:
            writer.finish()
