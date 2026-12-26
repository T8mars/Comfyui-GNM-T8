"""Bounded frame rendering for local GNM consumers. Decoding and publication stay in order."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
import os


def _available_mib():
    """Return a conservative physical and commit headroom estimate."""
    if os.name != "nt":
        return 0
    try:
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("physical", ctypes.c_uint64), ("free", ctypes.c_uint64),
                        ("limit", ctypes.c_uint64), ("commit_free", ctypes.c_uint64),
                        ("virtual", ctypes.c_uint64), ("virtual_free", ctypes.c_uint64),
                        ("extended", ctypes.c_uint64)]
        info = Status()
        info.length = ctypes.sizeof(info)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
            return min(info.free, info.commit_free) // 1048576
    except (AttributeError, OSError):
        pass
    return 0


def choose(engine, api, count, view, pixels, source_pixels, supersample, *, memory=None):
    """Restrict automatic concurrency to tested sizes and plain CPU raster passes."""
    if (type(engine) is not getattr(api, "Engine", None) or count < 120
            or view not in ("clay", "overlay") or supersample
            or not 1280*720 <= pixels <= 1920*1080 or source_pixels > 1920*1080
            or engine.low_memory or min(engine.threads, os.cpu_count() or 1) < 4):
        return 1
    free = (memory or _available_mib)()
    if free >= 2048 and min(engine.threads, os.cpu_count() or 1) >= 8:
        return 3
    return 2 if free >= 1280 else 1


def ordered(engine, api, workers, indices, prepare, render, progress, *, thread_name="StudioFrame"):
    """Yield (index, source image, RGB, mask) in presentation order.

    Only the calling thread may read a frame, advance the encoder or update UI
    progress. Reuse the existing engine in one slot. Each additional slot
    owns its own CPU shape cache, which is disposed after this export.
    """
    if workers == 1:
        for n, i in enumerate(indices):
            progress(n, len(indices), "渲染输出")
            image, args = prepare(i)
            yield i, image, *render(engine, *args)
        return
    if workers not in (2, 3):
        raise ValueError("无效的并行渲染任务数")
    message = f"渲染输出 · {workers} 帧并行"
    progress(0, len(indices), message)
    with ExitStack() as cleanup:
        sessions = [engine]
        for _ in range(workers - 1):
            worker = api.Engine(engine.roots, device="cpu", quality=engine.quality,
                                threads=max(1, engine.threads // workers))
            cleanup.callback(worker.close)
            sessions.append(worker)
        pool = ThreadPoolExecutor(workers, thread_name_prefix=thread_name)
        cleanup.callback(pool.shutdown, wait=True, cancel_futures=True)
        pending = deque()

        def receive():
            n, i, image, future = pending.popleft()
            while not future.done():
                wait((future,), timeout=.2)
                if not future.done():
                    progress(n, len(indices), message)
            progress(n, len(indices), message)
            return i, image, *future.result()

        for n, i in enumerate(indices):
            if len(pending) == workers:
                yield receive()
            image, args = prepare(i)
            future = pool.submit(render, sessions[n % workers], *args)
            pending.append((n, i, image, future))
        while pending:
            yield receive()
