"""Local VIDEO render benchmark, using identical options for serial and automatic workers.

Run in an isolated copy of the host Python with -I -B. This loads the actual
ComfyUI_GNM modules and VIDEO class. It does not change the host or installed
plugin. Only the single-worker control overrides the worker selector.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time
from unittest.mock import patch
from contextlib import nullcontext

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_queue import isolate, ROOT
from comfy_queue_bench import load_reader


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def decode(path):
    """Verify decoded RGB/PCM as well as cadence, not just container metadata."""
    import av

    result = {}
    for kind in ("video", "audio"):
        with av.open(str(path)) as stream:
            if not getattr(stream.streams, kind):
                continue
            content, clock = hashlib.sha256(), hashlib.sha256()
            count = 0
            for frame in stream.decode(**{kind: 0}):
                values = frame.to_ndarray(format="rgb24") if kind == "video" else frame.to_ndarray()
                content.update(values.tobytes())
                clock.update(f"{frame.time_base}:{frame.pts}:{frame.duration}\n".encode("ascii"))
                count += 1 if kind == "video" else frame.samples
            result[kind] = dict(count=count, samples_sha256=content.hexdigest(), timing_sha256=clock.hexdigest())
    return result


def trial(reader, queue, path, session, take, options, serial):
    import psutil

    process = psutil.Process()
    end = threading.Event()
    values = [process.memory_info().rss]

    def sample():
        while not end.wait(.025):
            values.append(process.memory_info().rss)

    monitor = threading.Thread(target=sample, name="rss_sampler")
    monitor.start()
    try:
        with patch.object(queue, "choose", return_value=1) if serial else nullcontext():
            start = time.perf_counter()
            detail = reader.render_video(path, session, take, lambda *args: None, **options)
            elapsed = time.perf_counter() - start
    finally:
        end.set()
        monitor.join()
    if any(thread.name.startswith("GNMFrame") for thread in threading.enumerate()):
        raise RuntimeError("Unreleased render worker")
    if serial and detail["render_workers"] != 1:
        raise RuntimeError("Invalid serial baseline")
    if not serial and detail["render_workers"] < 2:
        raise RuntimeError("Parallel rendering was not engaged. Check free memory, threads and dimensions.")
    return dict(seconds=elapsed, frames_per_s=len(take) / elapsed, rss_peak_mib=max(values) / 2**20,
                baseline_rss_mib=values[0] / 2**20, media=detail, file=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True, help="trusted plugin including its own gnmstudio")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--take", type=Path, default=ROOT / "examples/First-Take/original.npz")
    parser.add_argument("--runs", type=Path, default=ROOT / "work/queue-tests")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--mode", choices=("overlay", "clay"), default="clay")
    args = parser.parse_args()
    if not sys.flags.isolated or args.rounds < 1 or args.threads < 4:
        parser.error("Use -I, at least one round and at least four threads")
    args.runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="render-", dir=args.runs)).resolve()
    print("Run", run, flush=True)
    isolate(run)
    sys.path.insert(0, str(args.host.resolve()))
    sys.argv[:] = ["main.py", "--cpu", "--offline"]
    import comfy.options
    comfy.options.enable_args_parsing()
    from comfy_api.latest import InputImpl
    import torch
    torch.set_num_threads(1)
    reader = load_reader(args.package.resolve(), "gnm_render_bench")
    reader.host.interrupt()
    queue = reader.host.core_module("render_queue")
    api = reader.host.core()
    take = api.load_take(args.take)
    source = InputImpl.VideoFromFile(str(args.video.resolve()))
    options = dict(mode=args.mode, width=args.width, height=args.height, source=source, keep_audio=True,
                   crf=18, chunk_size=8)
    report = dict(rounds=args.rounds, threads=args.threads, mode=args.mode, frames=len(take),
                  video_sha256=digest(args.video), take_sha256=digest(args.take),
                  video_module_sha256=digest(Path(reader.__file__)),
                  workers_module_sha256=digest(Path(queue.__file__)), trials=[])
    session = api.Engine([args.models.resolve()], device="cpu", threads=args.threads)
    try:
        # Warm up the CPU rasterizer and the native asset/PTS caches, not the timed workers.
        session.render(take, 0, mode="clay", width=args.width, height=args.height)
        frames = reader.VideoFrames(source, 8, lambda *args: None)
        frames.reset()
        for run_id in range(args.rounds):
            order = (True, False) if run_id % 2 == 0 else (False, True)
            for serial in order:
                gc.collect()
                path = run / f"{run_id + 1:02d}_{'serial' if serial else 'auto'}.mp4"
                row = trial(reader, queue, path, session, take, options, serial)
                report["trials"].append(row)
                print(path.name, round(row["seconds"], 3), "seconds", row["media"]["render_workers"],
                      "workers", flush=True)
    finally:
        session.close()
    signatures = {}
    for row in report["trials"]:
        path = run / row["file"]
        key = row["mp4_sha256"] = digest(path)
        if key not in signatures:
            signatures[key] = decode(path)
    if any(v != next(iter(signatures.values())) for v in signatures.values()):
        raise RuntimeError("Decoded frames, samples or timestamps differ")
    report["decoded"] = next(iter(signatures.values()))
    if report["decoded"]["video"]["count"] != len(take):
        raise RuntimeError("Wrong frame count")
    for worker, label in ((True, "serial"), (False, "auto")):
        rows = [r for r in report["trials"] if (r["media"]["render_workers"] == 1) == worker]
        report[label] = dict(median_seconds=statistics.median(r["seconds"] for r in rows),
                             rss_peak_mib=max(r["rss_peak_mib"] for r in rows))
    report["ratio"] = report["serial"]["median_seconds"] / report["auto"]["median_seconds"]
    (run / "result.json").write_text(json.dumps(report, indent=2), "utf8")
    print("Verified decoded samples and timestamps, serial/auto:", report["ratio"])


if __name__ == "__main__":
    main()
