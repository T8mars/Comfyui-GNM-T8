"""Time stepping for Live2D motion3 readers that accumulate binary32 seconds.

MotionClock only needs the Python standard library. Pass the original elapsed
seconds since the beginning of the motion to step(), not a frame interval.
"""
from __future__ import annotations

import csv
from contextlib import ExitStack
import json
import math
from numbers import Integral
from pathlib import Path
import struct
import tempfile

_FLOAT=struct.Struct('<f')


def _f32(value):
    return _FLOAT.unpack(_FLOAT.pack(value))[0]


class MotionClock:
    """Track the rounded additions performed by a single-precision player."""

    def __init__(self):
        self.seconds = 0.
        self._previous = 0.

    def step(self, elapsed_seconds):
        """Return one delta. A new playback clock must also start at zero."""
        target = float(elapsed_seconds)
        if not math.isfinite(target) or target < self._previous or target > 3.4028234663852886e38:
            raise ValueError("动作时间须为非负递增的有限秒数，重新播放时请同时重置播放器时钟")
        delta = _f32(_f32(target) - self.seconds)
        if delta < 0:
            # A very large skip can round the internal clock past this target.
            # Never rewind the external player.
            delta = 0.
        self.seconds = _f32(self.seconds + delta)
        self._previous = target
        return delta


def _write(path, times, first, progress, start, total):
    clock = MotionClock()
    with path.open('x', encoding='utf-8', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(('event','frame_1based','elapsed_s','delta_s_float32','clock_s_float32'))
        for i, timestamp in enumerate(times):
            if i % 2048 == 0 and progress:
                progress(start+i, total, '写入 Live2D 播放时钟')
            elapsed = float(timestamp - times[0])
            delta = clock.step(elapsed)
            frame = i < len(times)-1
            writer.writerow(('frame' if frame else 'end', first+i if frame else '',
                             format(elapsed,'.17g'),format(delta,'.9g'),format(clock.seconds,'.9g')))


def write_clocks(folder, curves, first_frame, progress=None):
    """Write companion files in a still-unpublished Studio or ComfyUI export."""
    from .animation import _timestamps
    if (not isinstance(first_frame, Integral) or isinstance(first_frame, bool) or
            not 1 <= first_frame <= 2**53-len(curves['valid'])):
        raise ValueError('Live2D 校时表起点须为从 1 开始的帧号')
    first_frame = int(first_frame)
    folder = Path(folder)
    n = len(curves['valid'])
    times = _timestamps(curves['times'],float(curves['fps']),n,hold_last=True,
                        last_duration=curves.get('source_last_duration_seconds'))
    chunks = folder/'performance_segments'
    parts = []
    if chunks.is_dir():
        index = json.loads((chunks/'index.json').read_text('utf-8'))
        parts = index['segments']
        if (index['frames'] != n or not isinstance(parts, list) or not parts or
                index.get('fps', float(curves['fps'])) != float(curves['fps'])):
            raise ValueError('分段时钟与动作长度不一致')
    total = n*3 if parts else n
    plans = [(folder/'performance.clock.csv', times, first_frame, 0)]
    prev = 0
    for i, part in enumerate(parts,1):
        left, right = part['first_frame_1based']-1, part['last_frame_1based']
        stem = f'part_{i:04d}'
        if (part['file'] != stem+'.motion3.json' or left != prev or not left < right <= n or
                part['start_s'] != times[left] or part['duration_s'] != times[right]-times[left]):
            raise ValueError('分段动作时码与播放时钟不一致')
        plans.append((chunks/(stem+'.clock.csv'), times[left:right+1], first_frame+left, n+left))
        prev = right
    if parts and prev != n:
        raise ValueError('分段动作没有覆盖全部帧')
    result = dict(schema=1, file='performance.clock.csv', frame_rows=n, segments=len(parts),
                  end_s=float(times[-1]))
    # A caller can retry this step without regenerating the original motion.
    # Keep the CSV set and JSON fallback private until the last cancel check.
    with tempfile.TemporaryDirectory(dir=folder, prefix='.gnm-clocks-') as tmp:
        pending = Path(tmp)
        products = []
        for path, stamps, first, offset in plans:
            if path.exists() or path.is_symlink():
                raise FileExistsError('校时表已存在，请使用新的导出位置')
            staged = pending/path.name
            _write(staged, stamps, first, progress, offset, total)
            products.append((staged, path))
        if parts:
            from .motion_sync import write_sync
            result['sync'] = write_sync(pending, parts, times, curves.get('shots'), float(curves['fps']),
                                        first_frame, progress, source_folder=chunks)
            if result['sync']['segments']:
                products.append((pending/'performance_sync', folder/'performance_sync'))
        if progress:
            progress(total,total,'Live2D 播放时钟已写入')
        with ExitStack() as rollback:
            for staged, path in products:
                if path.exists() or path.is_symlink():
                    raise FileExistsError('校时表或兼容分段已存在，请使用新的导出位置')
                staged.rename(path)
                rollback.callback(path.rename, staged)
            rollback.pop_all()
    return result
