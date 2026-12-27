"""Alternate motion3 parts for simple players that accumulate float32 deltas.

Generated only alongside the standard long-playback files. The primary
motion, cut treatment and exact CSV clock remain independent of this option.
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from .animation import _decimal, _motion_header, _motion_labels, _shot_ids

_MAX_WINDOW = 4096
_MAX_GUARD = .001  # seconds per endpoint
_MAX_RATIO = .02   # fraction of a single source frame per endpoint


def _windows(times):
    """Bound each hold by two limits, restarting local time as needed."""
    start, n = 0, len(times) - 1
    if np.any(np.diff(times) < .00005):
        return
    while start < n:
        local = times[start:start+_MAX_WINDOW+1] - times[start]
        spans = np.diff(local)
        # Cover ordinary source-cadence additions. The margin also absorbs
        # float32 conversion and the decimal parser's last rounding step.
        accumulated = np.cumsum(spans.astype("f"), dtype="f")
        drift = np.r_[0., np.abs(accumulated-local[1:])]
        guard = (1.1*np.maximum(drift[1:], drift[:-1]) +
                 6*np.spacing(local[1:].astype("f")) + np.minimum(.002*spans, .000004))
        unsafe = np.flatnonzero(guard > np.minimum(_MAX_RATIO*spans, _MAX_GUARD))
        size = int(unsafe[0]) if len(unsafe) else len(spans)
        if not size:
            return
        yield start, start+size, guard[:size].copy()
        start += size


def _source(folder, parts, times, step):
    """Read bounded standard parts, including any profile already applied.

    Keep only the original source samples. A hard cut has an additional
    auxiliary point in the original, which is excluded by timestamp.
    """
    names, values = None, None
    for part in parts:
        left, right = part["first_frame_1based"] - 1, part["last_frame_1based"]
        step(left, "复核 Live2D 分段参数")
        path = folder/part["file"]
        if path.is_symlink() or path.stat().st_size > (8 << 20):
            raise ValueError("Live2D 分段文件异常")
        channels = json.loads(path.read_text("utf-8"))["Curves"]
        ids = [c["Id"] for c in channels]
        if names is None:
            if not 1 <= len(ids) <= 11 or len(set(ids)) != len(ids):
                raise ValueError("Live2D 通道数量或参数 ID 异常")
            names = ids
            values = np.empty((len(times), len(names)), dtype=float)
        elif names != ids:
            raise ValueError("Live2D 分段的参数 ID 不一致")
        keys = np.array(channels[0]["Segments"][::3])
        local = times[left:right+1] - times[left]
        expected = np.asarray(_motion_labels(local), dtype=float)
        indexes = np.searchsorted(keys, expected)
        if indexes[-1] >= len(keys) or not np.array_equal(keys[indexes], expected):
            raise ValueError("Live2D 分段缺失原始帧")
        for j, c in enumerate(channels):
            segments = c["Segments"]
            if len(segments) != 3*len(keys)-1 or not np.array_equal(segments[::3], keys):
                raise ValueError("Live2D 分段通道时间轴异常")
            data = np.asarray(segments[1::3], dtype=float)[indexes]
            if not np.isfinite(data).all() or left and data[0] != values[left, j]:
                raise ValueError("Live2D 分段边界或参数值异常")
            values[left:right+1, j] = data
    return names, values


def _emit(path, names, values, times, cut, fps, guards, step):
    # A short constant interval at each end of a linear span ensures that
    # mildly early / late playback samples still hit the original value.
    # A cut remains stepped and never interpolates between the two poses.
    schedule = []
    for i, gap in enumerate(guards):
        if not cut[i]:
            schedule.append(("0", _decimal(times[i]+gap), i))
        schedule.append(("2" if cut[i] else "0", _decimal(times[i+1]-gap), i+1))
    schedule.append(("0", _decimal(times[-1]), len(guards)))
    serial = np.array([0] + [t for _, t, _ in schedule], dtype="f")
    if not np.all(np.diff(serial) > 0):
        raise ValueError("Live2D 帧间保持时间过密")
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(_motion_header(times[-1], fps, len(names), len(schedule)))
        for j, name in enumerate(names):
            step(j*len(guards)//len(names))
            if j:
                out.write(",\n")
            out.write('{"Target":"Parameter","Id":' + json.dumps(name, ensure_ascii=False))
            data = [_decimal(x) for x in values[:, j]]
            out.write(',"Segments":[0,' + data[0])
            out.write("".join("," + kind + "," + t + "," + data[k] for kind, t, k in schedule))
            out.write("]}")
        out.write('],"UserData":[]}\n')


def write_sync(folder, parts, times, shots, fps, first_frame, progress=None, *, source_folder=None):
    """Append a JSON-only fallback within an unpublished export transaction."""
    n = len(times)-1
    cuts = np.zeros(n, dtype=bool)
    if shots is not None:
        cuts[:-1] = np.diff(_shot_ids(shots, n)) != 0
    destination = Path(folder)/"performance_sync"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("兼容分段目录已存在，请使用新的导出位置")

    def step(i, message):
        if progress:
            progress(2*n+i//2, 3*n, message)

    windows = list(_windows(times))
    if not windows or windows[-1][1] != n:
        # Unusual sub-50us events or an isolated interval longer than the
        # precision window must not prevent standard export.
        return {"status": "unsupported_timing", "segments": 0}
    source = Path(folder)/"performance_segments" if source_folder is None else Path(source_folder)
    names, values = _source(source, parts, times, step)
    total = 0
    rows = []
    with tempfile.TemporaryDirectory(dir=folder, prefix=".gnm-sync-") as tmp:
        staging = Path(tmp)/"parts"
        staging.mkdir()
        for i, (left, right, guard) in enumerate(windows, 1):
            name = f"part_{i:04d}.motion3.json"
            local = times[left:right+1]-times[left]
            _emit(staging/name, names, values[left:right+1], local, cuts[left:right], fps, guard,
                  lambda done: step(n+left+done, "写入 Live2D 兼容分段"))
            total += (staging/name).stat().st_size
            rows.append(dict(file=name, first_frame_1based=left+1, last_frame_1based=right,
                             start_s=float(times[left]), duration_s=float(local[-1]),
                             max_hold_s=float(guard.max()),
                             max_hold_ratio=float(np.max(guard/np.diff(local)))))
        index = dict(schema=1, mode="float32_source_cadence", fps=fps, frames=n,
                     source_first_frame_1based=first_frame, duration_s=float(times[-1]), segments=rows)
        (staging/"index.json").write_text(json.dumps(index, indent=2, allow_nan=False), encoding="utf-8")
        staging.rename(destination)
    return dict(folder=destination.name, index=destination.name+"/index.json", segments=len(rows),
                motion_bytes=total, max_hold_s=max(r["max_hold_s"] for r in rows),
                max_hold_ratio=max(r["max_hold_ratio"] for r in rows))
