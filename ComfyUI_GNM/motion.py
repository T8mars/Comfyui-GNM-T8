"""Native clip selection and animation deliverables, with no desktop imports."""

from __future__ import annotations

import json
import math

import numpy as np

from . import __version__, host


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _write(folder, obj):
    (folder / "manifest.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                                           encoding="utf-8")


def _intervals(mask, shots=None):
    """Half-open ranges. Missing, interpolated and observed frames stay distinct."""
    flags = np.asarray(mask, dtype=bool)
    edges = flags[1:] != flags[:-1]
    if shots is not None:
        edges |= shots[1:] != shots[:-1]
    boundaries = np.r_[0, np.flatnonzero(edges) + 1, len(flags)].tolist()
    return [(a, b) for a, b in zip(boundaries, boundaries[1:]) if flags[a]]


def _clock(take):
    """Add an end marker without rebasing the project's presentation timestamps."""
    times = np.asarray(take.times, dtype=np.float64)
    last = None
    if take.meta.get("source_last_time_seconds", times[-1]) == times[-1]:
        last = take.meta.get("source_last_duration_seconds")
    if last is None:
        last = 1. / take.fps
    if (type(last) not in (int, float) or not math.isfinite(last) or last <= 0
            or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
        raise ValueError("动画时间戳应递增，末帧时长须为正数。")
    return np.r_[times, times[-1] + last]


def _summarize(take):
    clock = _clock(take)
    return {"frames": len(take), "valid": int(take.valid.sum()), "interpolated": int(take.interpolated.sum()),
            "first_frame": int(take.first_frame), "fps": float(take.fps),
            "first_timestamp_s": float(clock[0]), "end_timestamp_s": float(clock[-1]),
            "duration_s": float(clock[-1] - clock[0]),
            "shot_starts": [0, *(np.flatnonzero(np.diff(take.shots)) + 1).tolist()]}


def take_range(params, mode, index, start, stop, source):
    """Keep absolute project times for both a new slice and any later nested slices."""
    host.interrupt()
    if any(type(x) is not int or x < 0 for x in (index, start, stop)):
        raise ValueError("区间、起始帧和结束帧应为非负整数。")
    if mode == "frames":
        groups = [(0, len(params))]
    elif mode in ("shot", "valid_run"):
        if params.mode != "video":
            raise ValueError("按镜头或连续有效区间选取需要视频参数。照片请用 frames。")
        flags = params.valid if mode == "valid_run" else np.ones(len(params), bool)
        groups = _intervals(flags, params.shots)
    else:
        raise ValueError("请选择 frames、shot 或 valid_run。")
    if not groups:
        raise ValueError("没有连续有效帧，请先检查原始分析和目标人脸。")
    if index >= len(groups):
        raise ValueError(f"区间编号超出范围。当前模式共有 {len(groups)} 个区间，index 从 0 开始。")
    left, right = groups[index]
    stop = stop or right - left
    if not 0 <= start < stop <= right - left:
        raise ValueError(f"该区间有 {right-left} 帧。请确保 start 小于 stop，stop 设为 0 可选到结尾。")
    a, b = left + start, left + stop
    selected = params if a == 0 and b == len(params) else params.slice(a, b)
    report = dict(_summarize(selected), mode=mode, index=index, ranges=len(groups),
                  start=a, stop=b, missing=_intervals(~selected.valid), source_linked=False)
    matched = None
    if source is not None:
        from .video import relink_video
        matched, detail = relink_video(source, selected, host.progress())
        report.update(source_linked=True, source=detail)
    host.interrupt()
    return selected, matched, len(selected), float(selected.fps), _json(report)


def save_glb(assets, params, prefix, part_frames, split_shots, gaps, weights):
    """Split before export. Never drop or compress the duration of a missing sample."""
    host.interrupt()
    if type(part_frames) is not int or not 2 <= part_frames <= 4096:
        raise ValueError("每段最多帧数请填 2～4096。")
    choices = {"auto": None, "dense": False, "sparse": True}
    if gaps not in ("error", "split") or weights not in choices:
        raise ValueError("请检查缺帧处理和权重格式设置。")
    missing = _intervals(~params.valid)
    if missing and gaps == "error":
        raise ValueError(f"第 {missing[0][0]} 帧无有效人脸。请先补帧、选择有效区间，或把 gaps 设为 split 保留缺口。")
    groups = _intervals(params.valid, params.shots if split_shots and params.mode == "video" else None)
    if not groups:
        raise ValueError("没有有效的动画帧。")
    clock = _clock(params)
    chunks = [(s, min(s + part_frames, b)) for a, b in groups for s in range(a, b, part_frames)]
    info = dict(_summarize(params), format="glTF 2.0", files=len(chunks), weights=weights,
                units="metres", axis="Y up", part_frames=part_frames, split_shots=bool(split_shots),
                gaps=gaps, missing=missing, manifest="manifest.json")
    details = dict(schema=1, extension=__version__, **info, times_s=clock[:-1].tolist(),
                   interpolated_ranges=_intervals(params.interpolated), parts=[])
    progress = host.progress()
    api = host.core()
    with host.new_output(prefix, kind="glb") as (folder, name):
        with assets.engine("shape") as engine:
            for i, (a, b) in enumerate(chunks, 1):
                host.interrupt()
                item = params if a == 0 and b == len(params) else params.slice(a, b)
                file = folder / (f"part_{i:04d}.glb" if len(chunks) > 1 else "performance.glb")

                def observe(done, total, msg):
                    progress(a + done, len(params), msg)

                api.save_animation(file, engine, item, observe, sparse_weights=choices[weights])
                details["parts"].append({
                    "file": file.name, "start": a, "stop": b, "frames": b - a, "static": b - a == 1,
                    "start_s": float(clock[a] - clock[0]), "duration_s": float(clock[b] - clock[a]),
                    "sha256": host.digest(file)})
        _write(folder, details)
        progress(len(params), len(params), "动画网格完成")
    return name, _json(info)


def _mapping(text):
    if not isinstance(text, str) or len(text) > 131072:
        raise ValueError("mapping 需要 JSON 字符串，最多 131072 个字符。")

    def unique(pairs):
        result = {}
        for key, val in pairs:
            if key in result:
                raise ValueError("Live2D 映射中的 JSON 键重复。")
            result[key] = val
        return result

    try:
        data = json.loads(text, object_pairs_hook=unique) if text.strip() else {}
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("mapping 需要 JSON 对象，例如 {\"ParamMouthOpenY\":{\"gain\":0.8}}。") from exc
    if isinstance(data, dict) and "live2d" in data:
        data = data["live2d"]
    return host.core_module("live_profile").live2d_mapping(data)


def save_live2d(curves, prefix, split_long, mapping):
    host.interrupt()
    profile = _mapping(mapping)
    frames = curves.get("frames")
    n = len(curves["valid"])
    if (not isinstance(frames, (tuple, list)) or len(frames) != n or n == 0
            or any(type(v) is not int or v < 0 or v != frames[0] + i for i, v in enumerate(frames))):
        raise ValueError("Live2D 需要 Expression Curves 的连续帧编号。")
    progress = host.progress()
    passes = 2 if split_long and n > 450 else 1
    total = n * passes

    def motion_step(done, count, msg):
        progress(round(total * done / count), 2 * total, msg)

    def clock_step(done, count, msg):
        progress(total + round(total * done / count), 2 * total, msg)

    with host.new_output(prefix, kind="live2d") as (folder, name):
        file = folder / "performance.motion3.json"
        host.core().save_live2d(file, curves, mapping=profile, progress=motion_step, split_long=split_long)
        clock = host.core_module("animation_clock").write_clocks(folder, curves, frames[0] + 1, clock_step)
        info = dict(file=file.name, frames=n, fps=float(curves["fps"]), clock=clock,
                    first_frame=frames[0], first_timestamp_s=float(curves["times"][0]),
                    channels=sum(v.get("enabled", True) for v in profile.values()), manifest="manifest.json")
        _write(folder, dict(schema=1, extension=__version__, **info, live2d=profile, sha256=host.digest(file)))
    return name, _json(info)
