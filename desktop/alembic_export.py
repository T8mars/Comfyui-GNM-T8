"""Offline, streamed GNM Head Alembic cache export with exact sample read-back."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import json
from numbers import Integral, Real
import os
from pathlib import Path
import tempfile

import numpy as np

from gnmstudio.animation import _shot_ids, _valid_frames
from gnmstudio.render import _geometry

_DIR = Path(__file__).resolve().with_name("alembic")
_NAME = "gnm_alembic.dll"
_XYZ = np.array([1, -1, -1], np.float32)  # Camera Y down, Z away -> Y up, Z towards


def _load(folder):
    """Resolve only the bundled writer. Neither a project nor PATH chooses it."""
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("内置 Alembic 导出需要 Windows x64")
    file, spec = folder / _NAME, folder / "runtime.json"
    try:
        if folder.is_symlink() or folder.is_junction() or file.is_symlink() or spec.is_symlink():
            raise ValueError("link")
        manifest = json.loads(spec.read_text(encoding="ascii"))
        with file.open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256").hexdigest()
        if manifest["abi"] != 1 or manifest["sha256"] != digest:
            raise ValueError("version")
        lib = ct.CDLL(str(file), winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        ptr, num = ct.c_void_p, ct.c_int
        for name, result, args in (
            ("abi", num, []), ("error", ct.c_char_p, []),
            ("create", ptr, [ct.c_wchar_p, num, num, num, ptr, ct.c_double, ptr]),
            ("write", num, [ptr, ptr]), ("finish", num, [ptr]), ("cancel", None, [ptr]),
            ("reopen", ptr, [ct.c_char_p, num, num, num, ptr]),
            ("read", num, [ptr, num, num, ct.POINTER(ct.c_double), ptr]), ("close", None, [ptr]),
        ):
            fn = getattr(lib, "gnm_abc_" + name)
            fn.argtypes, fn.restype = args, result
        if lib.gnm_abc_abi() != 1:
            raise ValueError("ABI")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError("Alembic 导出组件缺失或校验失败，请重新解压完整桌面发行包") from exc
    return lib


@lru_cache(maxsize=1)
def _library():
    return _load(_DIR)


def _checked(lib, result):
    if not result:
        why = lib.gnm_abc_error().decode("utf-8", "replace")[:512]
        raise RuntimeError(f"Alembic 文件写入或回读失败，请检查可用空间及目录权限。\n{why}")
    return result


def _clock(take, first_frame):
    """Insert one brief hold before cuts without shifting source timestamps.

    Alembic points are linearly interpolated by typical players. Two guard
    samples bound the change to a tiny interval *before* the source cut.
    Even players with binary32 scene clocks see the new head at the cut.
    """
    n, fps = len(take), take.fps
    if (not isinstance(first_frame, Integral) or isinstance(first_frame, (bool, np.bool_)) or
            not 1 <= first_frame <= 2**53-n or not 1 <= n <= 200000 or
            not isinstance(fps, Real) or isinstance(fps, (bool, np.bool_)) or
            not 1.e-10 <= fps <= 10000):
        raise ValueError("请检查 Alembic 的起始帧、帧数和帧率")
    first_frame, fps = int(first_frame), float(fps)
    if not _valid_frames(take.valid, n):
        raise ValueError("Alembic 选段有无效帧。请补齐短缺口，或调整入点和出点")
    if take.mode not in ("video", "manual") and n > 1:
        raise ValueError("Alembic 多帧动画需要一段连续表演，请改用单人视频或只选当前帧")
    shots = _shot_ids(take.shots, n)
    times = np.asarray(take.times)
    if times.shape != (n,) or times.dtype.kind not in "iuf" or not np.isfinite(times).all():
        raise ValueError("Alembic 需要每帧的有效时间")
    with np.errstate(invalid="ignore", over="ignore"):
        times = times.astype(np.float64, copy=False)
        times = times-times[0]
    last = take.meta.get("source_last_duration_seconds", 1/fps)
    if (not isinstance(last, Real) or isinstance(last, (bool, np.bool_)) or not 0 < last <= 1.e10 or
            not np.isfinite(times).all() or np.max(np.abs(times)) > 1.e10 or
            times[-1]+float(last) <= times[-1] or np.any(np.diff(times) <= 0) or
            times[-1]+float(last) > 1.e10):
        raise ValueError("Alembic 时间轴必须严格递增，且末帧时长有效")
    last = float(last)
    cuts = np.flatnonzero(np.diff(shots))+1
    # Explicit sample times retain PTS, even for 29.97 and irregular sections.
    regular = np.arange(n, dtype=np.float64)*(1/fps)
    cfr = bool(np.max(np.abs(regular-times)) < 1.e-10)
    uniform = cfr and not len(cuts)
    if uniform:
        clock, order, lead = regular, np.arange(n), 0.
    else:
        slots = np.arange(n) + 2*np.searchsorted(cuts, np.arange(n), side="right")
        clock = np.empty(n+2*len(cuts), np.float64)
        order = np.empty(len(clock), np.int64)
        clock[slots] = times
        order[slots] = np.arange(n)
        spans = times[cuts]-times[cuts-1]
        guards = np.minimum(.09*spans, np.maximum(1.e-5, 4*np.spacing(times[cuts].astype("f"))))
        before = slots[cuts]
        clock[before-2], clock[before-1] = times[cuts]-2*guards, times[cuts]-guards
        order[before-2], order[before-1] = cuts-1, cuts
        if np.any(np.diff(clock)<=0):
            raise ValueError("Alembic 切镜处的时间戳过密，请缩短片段或转为恒帧率")
        lead = float(2*guards.max(initial=0))
    report = dict(schema=1, file="performance.abc", object="/GNMHead/GNMHeadShape",
                  format="Alembic Ogawa", units="metres", up_axis="Y", frames=n, fps=fps,
                  first_frame_1based=int(first_frame), last_frame_1based=int(first_frame+n-1),
                  elapsed_s=times.tolist(), duration_s=float(times[-1]+last), last_hold_s=float(last),
                  source_timing="CFR" if cfr and abs(last-1/fps)<1.e-10 else "VFR",
                  sample_type="uniform" if uniform else "acyclic", samples=len(clock),
                  cut_frames_1based=(cuts+first_frame).tolist(), max_cut_guard_s=lead,
                  extra_cut_samples=2*len(cuts))
    return report, clock, order


def _sample(engine, take, i):
    raw, faces = engine.mesh(take, i)
    if np.asarray(raw).dtype.kind not in "iuf":
        raise ValueError("Alembic 需要数值顶点坐标")
    verts, triangles = _geometry(raw, faces)
    if not 3 <= len(verts) <= 2000000 or not 1 <= len(triangles) <= 4000000:
        raise ValueError("Alembic 网格为空或超出顶点和三角面数量限制")
    with np.errstate(over="ignore"):
        xyz = np.ascontiguousarray(verts, dtype=np.float32)*_XYZ
    if not np.isfinite(xyz).all():
        raise ValueError("网格坐标超过 Alembic 单精度范围")
    # Alembic uses clockwise winding, opposite to GNM's GLB triangles.
    return xyz, np.ascontiguousarray(triangles[:, ::-1], dtype=np.int32)


def _write(path, engine, take, report, clock, order, step):
    lib = _library()
    xyz, indices = _sample(engine, take, 0)
    nv, nf = len(xyz), len(indices)
    report.update(vertices=nv, triangles=nf)
    ptr = _checked(lib, lib.gnm_abc_create(
        str(path), len(clock), nv, nf, indices.ctypes.data, report["fps"],
        clock.ctypes.data if report["sample_type"] == "acyclic" else None))
    hashes = []
    previous = -1
    try:
        for i, source in enumerate(order):
            step(i, "生成 Alembic 顶点缓存")
            source = int(source)
            if source == previous:
                _checked(lib, lib.gnm_abc_write(ptr, None))
                hashes.append(hashes[-1])
                continue
            if source:
                xyz, faces = _sample(engine, take, source)
                if len(xyz) != nv or not np.array_equal(faces, indices):
                    raise ValueError("Alembic 网格拓扑在片段内发生改变")
            _checked(lib, lib.gnm_abc_write(ptr, xyz.ctypes.data))
            hashes.append(hashlib.sha256(xyz).digest())
            previous = source
    except BaseException:
        lib.gnm_abc_cancel(ptr)
        raise
    _checked(lib, lib.gnm_abc_finish(ptr))
    # Check every stored sample, including both sides of each camera cut.
    ptr = _checked(lib, lib.gnm_abc_reopen(
        str(path).encode("utf8"), len(clock), nv, nf, indices.ctypes.data))
    try:
        got = np.empty((nv, 3), dtype=np.float32)
        timestamp = ct.c_double()
        for i, expected in enumerate(clock):
            step(len(clock)+i, "逐帧核对 Alembic 时间与几何")
            _checked(lib, lib.gnm_abc_read(ptr, i, nv, ct.byref(timestamp), got.ctypes.data))
            if timestamp.value != expected or hashlib.sha256(got).digest() != hashes[i]:
                raise ValueError(f"Alembic 样本 {i+1} 回读与提交的顶点或时刻不符")
    finally:
        lib.gnm_abc_close(ptr)
    report["verified_samples"] = len(clock)


def save_alembic(folder, engine, take, *, progress=None, first_frame=1):
    """Write performance.abc + replay.json inside a private export staging folder."""
    folder = Path(folder).resolve()
    report, clock, order = _clock(take, first_frame)
    total = 2*len(clock)

    def step(i, label):
        if progress:
            progress(i, total, label)

    step(0, "核对 Alembic 时间轴")
    folder.mkdir(parents=True, exist_ok=True)
    abc, metadata = folder / report["file"], folder / "replay.json"
    if abc.exists() or metadata.exists():
        raise FileExistsError("已有 Alembic 文件或时间记录，请另选新目录")
    with tempfile.TemporaryDirectory(dir=folder, prefix=".abc-") as tmp:
        staged = Path(tmp)/abc.name
        sidecar = Path(tmp)/metadata.name
        _write(staged, engine, take, report, clock, order, step)
        sidecar.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        step(total, "Alembic 回读通过")
        # Windows rename is non-replacing. The outer Studio publisher moves
        # the complete directory only after its own manifest is ready.
        staged.rename(abc)
        try:
            sidecar.rename(metadata)
        except BaseException:
            abc.rename(staged)
            raise
    return abc


def self_test(folder):
    """Small actual writer/reader check. No model or third-party process."""
    from types import SimpleNamespace

    class Sample(SimpleNamespace):
        def __len__(self):
            return 4

    class Probe:
        def mesh(self, take, i):
            return np.array([[i*.01, 0., .2], [.2, 0., .2], [.1, .1, .2]], "f"), np.array([[0, 1, 2]])

    take = Sample(fps=30., times=np.array([0., .03, .065, .105]), mode="video",
                  valid=np.ones(4, bool), shots=[0, 0, 1, 1], meta={"source_last_duration_seconds": .05})
    with tempfile.TemporaryDirectory(dir=folder, prefix=".gnm-abc-probe-") as tmp:
        path = save_alembic(tmp, Probe(), take)
        info = json.loads(path.with_name("replay.json").read_text(encoding="utf-8"))
        if info["verified_samples"] != 6 or info["sample_type"] != "acyclic":
            raise RuntimeError("Alembic 导出自检未通过")
        return info["verified_samples"]
