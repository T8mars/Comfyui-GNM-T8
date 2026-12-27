"""Offline GNM Alembic writer and Blender interoperability.

Run in a development or extracted Studio Python. The data samples are from
First-Take. No private input or third-party software is added to the archive.
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import fields
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

DEFAULT = Path(__file__).resolve().parents[1]


def _stream_sha256(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest


def _offline(event, args):
    if event.startswith("socket."):
        raise PermissionError("This validation is local")


def _peak():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                    ("peak", ctypes.c_size_t), ("others", ctypes.c_size_t * 7)]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),
                                                   ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.peak


def _take(api, original, mode, n):
    import numpy as np
    if mode == "single":
        return original.slice(111, 112)
    if mode == "base":
        return original
    if mode == "gap":
        trial = original.slice(26, 51)
        trial.valid[4:7] = False
        fixed = api.edit(trial, gap=3)
        assert fixed.interpolated[4:7].all() and fixed.valid.all()
        return fixed
    if mode == "uniform":
        take = original.slice(0, 99)
    else:
        take = original.slice(0, len(original))
        ix = np.arange(n)
        cycle = ix // len(original)
        for field in fields(original):
            value = getattr(original, field.name)
            if isinstance(value, np.ndarray):
                setattr(take, field.name, value[ix % len(original)])
        take.shots += len(np.unique(original.shots))*cycle
        # Prevent the scheduler from disguising dropped poses or a static cache.
        take.translation[:, 0] += cycle*0.000125
        take.rotations[:, 1, 1] += cycle*0.0019
    if mode == "long":
        take.fps = 10.
    else:
        take.fps = 30000/1001
    if mode == "variable":
        take.times = 1.5 + np.r_[0., np.cumsum(np.resize([.04, .05, .041, .037, .029, .032], n-1))]
        tail = .069
    else:
        take.times = np.arange(len(take))/take.fps
        tail = 1./take.fps
    take.meta.update(source_last_time_seconds=float(take.times[-1]),
                     source_last_duration_seconds=tail, source_first_frame=50)
    return take


def generate(studio, out, long_frames):
    sys.path.insert(0, str(studio))
    import numpy as np
    from gnmstudio import api
    from desktop import workflow as wf, alembic_export as abc
    for module in (api, wf, abc):
        assert Path(module.__file__).resolve().is_relative_to(studio)
    filename = "examples/First-Take/take.npz"
    if not (studio/filename).is_file():
        filename = "data/projects/First-Take/take.npz"
    src = api.load_take(studio/filename)
    assert len(src) == 150 and src.valid.all() and len(np.unique(src.shots)) == 2
    dll = studio/"desktop/alembic/gnm_alembic.dll"
    with dll.open("rb") as fp:
        digest = _stream_sha256(fp).hexdigest()
    info = dict(schema=1, python=sys.version.split()[0], dll_sha256=digest,
                self_test_samples=abc.self_test(out), runs={})
    engine = api.Engine(studio/"models", device="cpu", threads=2)
    try:
        cases = [("single", 1), ("gap", 25), ("base", 150),
                 ("uniform", 99), ("fractional", 540), ("variable", 2050)]
        if long_frames:
            cases.append(("long", long_frames))
        for case, frames in cases:
            folder = out/case
            folder.mkdir()
            take = _take(api, src, case, frames)
            state = dict(yaw=0., pitch=0., roll=0., zoom=1., motion=False)
            record = []
            start = time.perf_counter()
            job = wf.Export(engine, api, take, state, None, 50, 0, len(take)-1, 0,
                            wf.ALEMBIC, folder, "选段 test")
            result = job.run(lambda i, n, _: record.append(i/n))
            elapsed = time.perf_counter()-start
            peak_after_export = _peak()
            assert record[-1] == 1 and record == sorted(record)
            dest = folder/"cache"
            assert (result.resolve().parent == folder.resolve() == dest.resolve().parent and
                    folder.resolve().parent == out and not dest.exists())
            result.rename(dest)
            abc_file = dest/"performance.abc"
            with abc_file.open("rb") as fp:
                assert fp.read(6)==b"Ogawa\xff"
                fp.seek(0)
                sha = _stream_sha256(fp).hexdigest()
            manifest = json.loads((dest/"manifest.json").read_text("utf8"))
            replay = json.loads((dest/"replay.json").read_text("utf8"))
            assert replay["frames"]==len(take)==frames
            assert replay["samples"]==replay["verified_samples"]==frames+2*len(np.flatnonzero(np.diff(take.shots)))
            assert manifest["timeline_frames_1based"]==[51, 50+frames]
            assert abs(replay["duration_s"] - (wf.frame_seconds(take,len(take))-take.times[0])) < 1.e-10
            assert not np.max(np.abs(np.array(replay["elapsed_s"]) - (take.times-take.times[0])))
            if case=="gap":
                assert manifest["interpolated"]==3
            v,f = engine.mesh(take,0)
            # Independent reference, in Blender world coordinates.
            reference = np.lib.format.open_memmap(folder/"truth.npy", mode="w+", dtype="f",
                                                   shape=(frames, len(v), 3))
            for i in range(frames):
                v,triangles = engine.mesh(take,i)
                assert np.array_equal(f, triangles)
                reference[i] = v[:,(0,2,1)]*[1,1,-1]
            del reference
            np.savez(folder/"indices.npz", faces=f, shots=take.shots, clock=take.times-take.times[0])
            item = {k: replay[k] for k in ("frames", "fps", "source_timing", "duration_s", "last_hold_s",
                                            "samples", "extra_cut_samples", "max_cut_guard_s",
                                            "vertices", "triangles", "verified_samples")}
            item.update(writer_seconds=elapsed, bytes=abc_file.stat().st_size, sha256=sha,
                        process_peak_through_export_bytes=peak_after_export,
                        process_peak_bytes=_peak())
            info["runs"][case] = item
            print(case, frames, item["samples"], f"{elapsed:.3f}s", item["bytes"], flush=True)
        with (out/"writer.json").open("x", encoding="utf-8") as fp:
            json.dump(info, fp, allow_nan=False, indent=2)
    finally:
        engine.close()


def blender(out, executable):
    executable = Path(executable)
    if (not executable.is_absolute() or executable.name.lower() != "blender.exe" or
            len(executable.drive) != 2 or len(executable.resolve(strict=True).drive) != 2 or
            executable.resolve().name.lower() != "blender.exe" or not executable.is_file()):
        raise ValueError("Supply the absolute path to a trusted local blender.exe")
    env = os.environ.copy()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for name in ("TEMP", "TMP", "TMPDIR", "BLENDER_USER_RESOURCES"):
            env[name] = tmp
        for name in ("CONFIG", "DATAFILES", "EXTENSIONS", "SCRIPTS"):
            env["BLENDER_USER_" + name] = str(Path(tmp)/name.lower())
        for key in ("PYTHONHOME", "PYTHONPATH", "BLENDER_SYSTEM_PYTHON", "BLENDER_SYSTEM_SCRIPTS",
                    "BLENDER_SYSTEM_DATAFILES", "BLENDER_SYSTEM_EXTENSIONS"):
            env.pop(key, None)
        script = Path(__file__).with_name("validate_alembic_blender.py").resolve()
        subprocess.run([executable, "--background", "--factory-startup", "--offline-mode",
                        "--disable-autoexec", "--threads", "3", "--python-exit-code", "1",
                        "--python", script, "--", out], check=True, env=env, cwd=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", type=Path, default=DEFAULT, help="Source root or extracted GNM-Studio")
    parser.add_argument("--out", type=Path, required=True, help="A new folder for generated references")
    parser.add_argument("--blender", type=Path, help="Trusted local Blender executable")
    parser.add_argument("--long", type=int, default=0, help="Number of frames for an additional pressure run")
    options = parser.parse_args()
    if options.long and not 2 <= options.long <= 200000:
        parser.error("--long must be zero or in the range 2..200000")
    sys.addaudithook(_offline)
    target = options.out.resolve()
    target.mkdir(exist_ok=False, parents=True)
    generate(options.studio.resolve(), target, options.long)
    if options.blender:
        blender(target, options.blender)
