"""Reproducible offline Body capture and export checks. Use a new output directory."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from desktop.body_capture import analyze
from desktop.body_stage import EXAMPLES, MOVIE
from gnmstudio._google.shape.gnm_numpy import GNM
from gnmstudio._files import file_digest
from gnmstudio import body, body_glb
from gnmstudio.body_motion import Motion, _FIELDS, _OPTIONAL, MAX_FRAMES


def repeat(source, target, count):
    """Remux repeats of the bundled closed-GOP exercise, preserving exact frame bytes."""
    with av.open(str(source)) as video, av.open(str(target), "w") as output:
        stream = video.streams.video[0]
        dest = output.add_stream_from_template(stream)
        for i in range(count):
            with av.open(str(source)) as clip:
                for packet in clip.demux(video=0):
                    if packet.dts is not None:
                        packet.pts += i * stream.duration
                        packet.dts += i * stream.duration
                        packet.stream = dest
                        output.mux(packet)


def sha256(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def working_set():
    """Resident process bytes and peak on Windows. No system-wide counters."""
    if os.name != "nt":
        return {}
    import ctypes as ct
    from ctypes import wintypes as win

    class Counters(ct.Structure):
        _fields_ = [("size", win.DWORD), ("faults", win.DWORD), ("peak", ct.c_size_t),
                    ("rss", ct.c_size_t), ("unused", ct.c_size_t * 6)]
    counters = Counters()
    counters.size = ct.sizeof(counters)
    f = ct.windll.psapi.GetProcessMemoryInfo
    f.argtypes = (win.HANDLE, ct.POINTER(Counters), win.DWORD)
    if not f(win.HANDLE(-1), ct.byref(counters), counters.size):
        raise ct.WinError()
    return {"rss_bytes": counters.rss, "peak_rss_bytes": counters.peak}


def fractional(motion):
    """Cross a 512-frame writer boundary and exercise scene cuts and NTSC time."""
    n = 540
    fps = 30000 / 1001
    indices = np.arange(n) % len(motion)
    fields = {k: getattr(motion, k)[indices] for k, spec in {**_FIELDS, **_OPTIONAL}.items()
              if spec[1][0] == -1 and getattr(motion, k) is not None}
    fields["times"] = np.arange(n, dtype=float) / fps
    boundaries = np.r_[False, (indices[1:] < indices[:-1]) | (np.diff(fields["shots"]) != 0)]
    fields["shots"] = np.cumsum(boundaries, dtype="<i4")
    # This timing fixture intentionally retimes positions, including any
    # already applied corrections. Do not retain pins at their old timestamps.
    if motion.depth_keys:
        fields.update(depth_keys={}, depth_base=fields["translation"][:, 2].copy())
    return replace(motion, **fields, fps=fps, last_duration=1/fps).validate()


def reference(path, model, motion):
    """GNM's own posed vertices in metres. No source images in reference files."""
    n = len(motion)
    if n <= 100:
        indices = np.arange(n)
    else:
        cuts = (np.flatnonzero(np.diff(motion.shots)) + 1)[:12]
        indices = np.unique(np.r_[np.linspace(0, n-1, 50, dtype=int), cuts,
                                  [i for i in (510, 511, 512, 513) if i < n]]).astype(int)
    vertices = np.stack([body.geometry(model, motion.pose(i))[0] + motion.translation[i] for i in indices])
    np.savez(path, indices=indices, times=motion.times[indices] - motion.times[0], fps=motion.fps,
             vertices=vertices, faces=model.triangles, uv=body.atlas_uv(model), duration=motion.duration)
    return indices.tolist()


def export(folder, name, model, motion, texture, check=True):
    path = folder / f"{name}.glb"
    start = perf_counter()
    body_glb.export(path, model, motion, texture=texture)
    info = dict(frames=len(motion), fps=motion.fps, duration=motion.duration, shots=1+int(motion.shots[-1]),
                glb_s=perf_counter() - start, glb_bytes=path.stat().st_size, glb_sha256=sha256(path))
    if check:
        info["check_frames_0based"] = reference(path.with_suffix(".ref.npz"), model, motion)
    return info


def check(options):
    folder = options.output
    folder.mkdir(exist_ok=False, parents=True)
    if options.repeat != 1 and (options.source != MOVIE or not 1 < options.repeat <= MAX_FRAMES // 96):
        raise ValueError("Only the bundled exercise can be repeated, up to the capture frame limit.")
    source = options.source
    if options.repeat != 1:
        source = folder / "repeat.mp4"
        repeat(options.source, source, options.repeat)
    summary = dict(source_sha256=sha256(source), cv2=cv2.__version__, av=av.__version__,
                   numpy=np.__version__, python=sys.version.split()[0], opencv_threads=cv2.getNumThreads())
    model = GNM.from_custom_file(str(options.body))
    pose = body.Pose.neutral(model)
    memory = [{"phase": "loaded", **working_set()}]
    previous = -1

    def progress(i, count, label):
        nonlocal previous
        if label == "正在跟踪身体" and i // 500 > previous:
            previous = i // 500
            memory.append({"phase": "capture", "frame": i, **working_set()})
            print(i, "/", count, flush=True)

    start = perf_counter()
    take = analyze(source, model, pose, progress=progress)
    elapsed = perf_counter() - start
    memory.append({"phase": "captured", **working_set()})
    summary.update(frames=len(take), width=take.width, height=take.height, valid=int(take.valid.sum()),
                   locked=int(take.locked.sum()), filled=int(take.filled.sum()), capture_s=elapsed,
                   capture_fps=len(take)/elapsed, memory=memory)
    if options.source == MOVIE and (len(take) != options.repeat * 96 or not take.valid.all()):
        raise AssertionError("Bundled exercise is incomplete.")
    path = folder / "capture.npz"
    start = perf_counter()
    take.save(path)
    summary.update(save_s=perf_counter()-start, npz_bytes=path.stat().st_size, npz_sha256=sha256(path))
    start = perf_counter()
    restored = Motion.load(path)
    summary.update(load_s=perf_counter()-start)
    for key, value in vars(take).items():
        np.testing.assert_array_equal(getattr(restored, key), value)
    summary.update(npz_equal=True)
    atlas = body.ColorAtlas.load(EXAMPLES / "Body-Atlas.png")
    summary["capture"] = export(folder, "capture", model, restored, atlas, not options.skip_reference)
    if options.ntsc:
        summary["ntsc"] = export(folder, "ntsc", model, fractional(restored), atlas, not options.skip_reference)
    memory.append({"phase": "exported", **working_set()})
    text = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    (folder / "capture.json").write_text(text + "\n", "utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--body", type=Path, default=ROOT / "models/v4_0/shape/gnm_body.npz")
    parser.add_argument("--source", type=Path, default=MOVIE)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--ntsc", action="store_true", help="Also test 540 frames at 30000/1001 fps.")
    parser.add_argument("--skip-reference", action="store_true", help="Skip the Blender geometry fixtures.")
    check(parser.parse_args())
