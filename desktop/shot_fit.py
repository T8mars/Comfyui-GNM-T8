"""Refit one complete shot, keeping the reference and every other shot untouched."""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace

import numpy as np

from gnmstudio.repair import shot_bounds
from gnmstudio.takes import TRACK_SHAPES, segment_steps, validate

SOLVED = ("identity", "expression", "rotations", "translation", "K")


def _parts(detail, n):
    if detail is None:
        return [], None
    if (not isinstance(detail, dict) or type(detail.get("steps")) is not int
            or not 1 <= detail["steps"] <= 2000 or not isinstance(detail.get("segments"), list)):
        raise ValueError("精修记录不完整，请恢复原始表演")
    steps = detail["steps"]
    parts = []
    end = -1
    for segment in detail["segments"]:
        if (not isinstance(segment, dict) or type(segment.get("first")) is not int or
            type(segment.get("last")) is not int or not end < segment["first"] <= segment["last"] < n):
            raise ValueError("精修记录的范围无效")
        part = dict(segment)
        end = part["last"]
        part.setdefault("steps", steps)
        if type(part["steps"]) is not int or not 1 <= part["steps"] <= 2000:
            raise ValueError("镜头精修预设无效")
        part["executed_steps"] = segment_steps(part, part["steps"])
        parts.append(part)
    unchanged = detail.get("unchanged_frames", [])
    if not isinstance(unchanged, list) or any(type(i) is not int or not 0 <= i < n for i in unchanged):
        raise ValueError("未更新帧索引无效")
    return parts, unchanged


def for_repair(take, first, stop):
    """Pass the actual local preset to the existing repair routine in a shallow view."""
    detail = take.meta.get("refinement")
    if not isinstance(detail, dict) or not detail.get("per_shot"):
        return take
    parts, _ = _parts(detail, len(take))
    selected = [r for r in parts if first <= r["first"] < stop]
    if not selected:
        return take
    view = copy(take)
    view.meta = dict(take.meta)
    view.meta["refinement"] = dict(detail, steps=selected[0]["steps"],
                                  fast_video_requested=any(r.get("solver")=="compact_video" for r in selected))
    return view


def keep_presets(repaired, before):
    prior = before.meta.get("refinement")
    if isinstance(prior, dict) and prior.get("per_shot"):
        detail = repaired.meta.get("refinement")
        if isinstance(detail, dict):
            detail["segments"], _ = _parts(detail, len(repaired))
            detail["per_shot"] = True
    return repaired


def run(engine, take, original, index, steps, accelerated, progress):
    if take.mode != "video" or take.meta.get("edited") or take.meta.get("retargeted"):
        raise ValueError("单镜精修需要原始视频的三维参数及关键点")
    first, stop = shot_bounds(take, index)
    prior, unchanged = _parts(take.meta.get("refinement"), len(take))
    if any(r["first"] < first <= r["last"] or r["first"] < stop <= r["last"] for r in prior):
        raise ValueError("历史精修区间跨越当前切点，请重新核对镜头")
    source = original if original is not None else take
    if original is not None:
        if ((source.mode, source.width, source.height, source.fps) !=
                (take.mode, take.width, take.height, take.fps) or len(source) != len(take)
                or any(not np.array_equal(getattr(source, k)[first:stop], getattr(take, k)[first:stop])
                       for k in TRACK_SHAPES)):
            raise ValueError("初始解与当前镜头的原始观测不一致")
    progress(0, 1, "准备本镜头的定位与预测数据")
    sub = source.slice(first, stop)
    refined = engine.refine(sub, steps=steps, progress=progress, fast_video=bool(accelerated))
    if (len(refined) != len(sub) or any(not np.array_equal(getattr(refined, k),getattr(sub, k))
                                        for k in TRACK_SHAPES)):
        raise ValueError("精修返回了不匹配的观测或时间轴")
    new = refined.meta["refinement"]
    local, skipped = _parts(new, len(sub))
    if not local:
        raise ValueError("当前镜头没有可用的精修结果")
    progress(0, 1, "合并本镜头，保留其他镜头与原始时间轴")
    # Copy only quantities that have been solved. Observations and times on
    # the analyzed track are immutable. No pixels or additional track pass.
    solved = {}
    for name in SOLVED:
        values = getattr(take, name).copy()
        values[first:stop] = getattr(refined, name)
        solved[name] = values
    output = replace(take, **solved, source=deepcopy(take.source), meta=deepcopy(take.meta))
    parts = [p for p in prior if p["last"] < first or p["first"] >= stop]
    parts.extend(dict(p, first=p["first"]+first, last=p["last"]+first) for p in local)
    parts.sort(key=lambda p:p["first"])
    mask = np.zeros(len(take), bool)
    if unchanged is None:
        mask.fill(True)
    elif unchanged:
        mask[unchanged] = True
    mask[first:stop] = False
    if skipped:
        mask[first+np.asarray(skipped)] = True
    output.meta["refinement"] = dict(
        new, segments=parts, per_shot=True, last_operation="refine_shot",
        last_executed_steps=new["executed_steps"], executed_steps=sum(p["executed_steps"] for p in parts),
        fast_video=any(p.get("solver")=="compact_video" for p in parts),
        unchanged_frames=np.flatnonzero(mask).tolist())
    validate(output)
    progress(1, 1, "本镜头精修完成")
    return output, (first, stop, len(sub)-len(skipped))
