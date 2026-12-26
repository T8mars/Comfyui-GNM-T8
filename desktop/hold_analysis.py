"""Optional exact-run analysis. Keep video timestamps, manual cuts and missing samples.

Only consecutive, bit-identical decoded RGB pictures share a measurement.
The normal analysis command never enters this path. Solvers and exports
receive a dense Take and remain unaware of the smaller inference timeline.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import numpy as np


@dataclass(frozen=True)
class RunPlan:
    starts: np.ndarray
    gather: np.ndarray
    cuts: tuple[int, ...] | None

    @property
    def summary(self):
        sizes = np.diff(np.append(self.starts, len(self.gather)))
        return dict(frames=len(self.gather), analyzed=len(self.starts),
                    reused=len(self.gather)-len(self.starts),
                    groups=int(np.count_nonzero(sizes > 1)), longest=int(sizes.max()))

    @property
    def layout(self):
        return hashlib.sha256(self.starts.astype("<i4", copy=False)).hexdigest()

    @property
    def reduced_cuts(self):
        return None if self.cuts is None else tuple(int(self.gather[i]) for i in self.cuts)


def inspect_frames(images, cuts, progress):
    """Linear scan with one saved RGB frame. A manual cut always starts a new run."""
    from gnmstudio.takes import parse_cuts
    n = len(images)
    if not 1 <= n <= 200_000:
        raise ValueError("定格优化需要 1 至 20 万帧视频")
    cuts = parse_cuts(cuts, n)
    marks = set(cuts or ())
    keep = np.empty(n, bool)
    previous = None
    for i in range(n):
        progress(i, n, "逐像素检查连续重复帧")
        frame = np.asarray(images[i])
        if (frame.ndim != 3 or frame.shape[-1] != 3 or not frame.size or
                frame.dtype != np.uint8 or previous is not None and frame.shape != previous.shape):
            raise ValueError(f"视频第 {i+1} 帧不是相同尺寸的 RGB 画面，请重新载入")
        # Comparing the sparse grid can only reject a match. Every accepted
        # pair must also match every pixel, including the last row and column.
        keep[i] = (previous is None or i in marks
                   or not np.array_equal(frame[::16, ::16], previous[::16, ::16])
                   or not np.array_equal(frame, previous))
        if keep[i]:
            previous = frame.copy()
    progress(n, n, "重复帧检查完成")
    return RunPlan(np.flatnonzero(keep), np.cumsum(keep, dtype=np.int32)-1, cuts)


class _Retained:
    """Sequential decode even for a sparse selection. Do not seek per repeated picture."""

    def __init__(self, images, starts, progress):
        self.images, self.starts, self.progress = images, starts, progress
        self.last = -1

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        target = int(self.starts[i])
        if target > self.last:
            for k in range(self.last+1, target):
                if (k-self.last) % 8 == 0:
                    self.progress(k, len(self.images), "读取定格片段")
                _ = self.images[k]
        self.last = target
        return self.images[target]


def _compact_track(cached, plan, fps):
    """Only use an exact input/model match provided by the caller. Never modify its arrays."""
    from gnmstudio.takes import TRACK_SHAPES
    if cached is None or len(cached) != len(plan.gather) or cached.mode != "video" or cached.fps != fps:
        return None
    info = dict(cached.source)
    marker = info.get("hold_analysis")
    if not isinstance(marker, dict) or marker.get("layout_sha256") != plan.layout:
        return None
    if info.get("cut_frames") != (None if plan.cuts is None else list(plan.cuts)):
        return None
    if plan.cuts is not None:
        info["cut_frames"] = list(plan.reduced_cuts)
    if "glr_review" in info:
        review = info["glr_review"]
        ids = review.get("fallback_frames") if isinstance(review, dict) else None
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < len(cached) for i in ids):
            return None
        indices = sorted(set(int(plan.gather[i]) for i in ids))
        observed = int(np.count_nonzero(np.any(cached.sigmas > 0, axis=(1, 2))[plan.starts]))
        info["glr_review"] = dict(review, fallback_frames=indices, fallback=len(indices),
                                  accepted=max(0, observed-len(indices)))
    info.pop("studio_track", None)
    return replace(cached, source=info, **{name: getattr(cached, name)[plan.starts] for name in TRACK_SHAPES})


def _restore(result, plan, fps, progress, reused):
    from gnmstudio.takes import SHAPES, TRACK_SHAPES
    arrays = SHAPES if hasattr(result, "meta") else TRACK_SHAPES
    if len(result) != len(plan.starts) or result.mode != "video":
        raise ValueError("定格分析的帧号与原片不一致")
    if len(plan.starts) < len(plan.gather):
        for i, name in enumerate(arrays):
            progress(i, len(arrays), "还原视频帧和时间轴")
            if name == "times":
                values = np.arange(len(plan.gather), dtype=np.float64)/fps
            else:
                values = getattr(result, name)[plan.gather]
            setattr(result, name, values)
    # The raw engine sometimes shares the same review dictionary between
    # source and meta. Map from the compact index space exactly once per copy.
    for info in ([result.source, result.meta] if hasattr(result, "meta") else [result.source]):
        if plan.cuts is not None:
            info["cut_frames"] = list(plan.cuts)
        if "glr_review" in info:
            review = info["glr_review"]
            fallback = np.zeros(len(plan.starts), dtype=bool)
            fallback[review["fallback_frames"]] = True
            indices = np.flatnonzero(fallback[plan.gather]).tolist()
            observed = int(np.count_nonzero(np.any(result.sigmas > 0, axis=(1, 2))))
            info["glr_review"] = dict(review, fallback_frames=indices, fallback=len(indices),
                                      accepted=max(0, observed-len(indices)))
        info["hold_analysis"] = dict(plan.summary, layout_sha256=plan.layout, reused_track=reused)


def analyze(engine, images, *, fps, mode, box, manual, camera, progress, cuts=None, cached=None):
    if mode != "video":
        raise ValueError("定格优化只适用于视频")
    plan = inspect_frames(images, cuts, progress)
    retained = _Retained(images, plan.starts, progress) if len(plan.starts) != len(images) else images

    def report(i, n, label):
        progress(i, n, f"定格优化 · {len(plan.starts)} / {len(images)} 帧 · {label}")

    track = _compact_track(cached, plan, fps)
    reused = track is not None
    if reused:
        take = engine.predict(retained, track, progress=report, camera=camera)
    else:
        track, take = engine.analyze(retained, fps=fps, mode="video", box=box, manual=manual,
                                     cuts=plan.reduced_cuts, camera=camera, progress=report)
    for result in (track, take):
        _restore(result, plan, fps, progress, reused)
    progress(len(images), len(images), "已还原定格片段")
    return track, take
