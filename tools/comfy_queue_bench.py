"""Compare two ComfyUI_GNM VIDEO readers in an offline host Python.

Only timestamp indexing and RGB decoding are measured. Each trial simulates
tracking and prediction followed by a second reader for render metadata.
The compared plugin directories must be trusted local copies.
"""

import argparse
import gc
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comfy_queue import isolate, ROOT


def load_reader(location, alias):
    specification = importlib.util.spec_from_file_location(alias, location / "__init__.py")
    module = importlib.util.module_from_spec(specification)
    sys.modules[alias] = module
    specification.loader.exec_module(module)
    return importlib.import_module(alias + ".video")


def read_clip(reader, source, chunk):
    def progress(*_):
        pass

    result = {}
    checksums = []
    start = time.perf_counter()
    frames = reader.VideoFrames(source, chunk, progress)
    indexed = time.perf_counter()
    result["index_seconds"] = indexed - start
    result["frames"] = len(frames)
    result["time_hash"] = hashlib.sha256(frames.times.tobytes()).hexdigest()
    result["tail_seconds"] = frames.last_duration
    result["frame_read_seconds"] = []
    try:
        for _ in range(2):
            begin = time.perf_counter()
            fingerprint = hashlib.sha256()
            for index in range(len(frames)):
                fingerprint.update(frames[index])
            checksums.append(fingerprint.hexdigest())
            result["frame_read_seconds"].append(time.perf_counter() - begin)
        result["largest_window"] = frames.peak_frames
        result["decode_passes"] = getattr(frames, "decode_passes", None)
        result["host_iterator"] = getattr(frames, "streaming", False)
        result["shape"] = frames[len(frames) - 1].shape
    finally:
        frames.reset()
    if checksums[0] != checksums[1]:
        raise RuntimeError("RGB changed when rewinding")
    result["rgb_hash"] = checksums[0]
    begin = time.perf_counter()
    metadata = reader.VideoFrames(source, chunk, progress)
    result["render_index_seconds"] = time.perf_counter() - begin
    result["reused_index"] = getattr(metadata, "index_cached", False)
    metadata.reset()
    result["total_seconds"] = time.perf_counter() - start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True, help="clean local ComfyUI checkout")
    parser.add_argument("--baseline", type=Path, required=True, help="previous ComfyUI_GNM folder")
    parser.add_argument("--package", type=Path, default=ROOT / "ComfyUI_GNM")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--runs", type=Path, default=ROOT / "work/queue-tests")
    args = parser.parse_args()
    if args.rounds < 1 or not 1 <= args.chunk <= 128:
        parser.error("Use positive --rounds and --chunk between 1 and 128")
    if not args.video.is_file() or not (args.host / "main.py").is_file():
        parser.error("Specify an existing video and ComfyUI checkout")
    if not all((folder / "video.py").is_file() for folder in (args.baseline, args.package)):
        parser.error("Both plugin directories must include video.py")
    args.runs.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="decode-", dir=args.runs)).resolve()
    isolate(run)
    sys.path.insert(0, str(args.host.resolve()))
    sys.argv[:] = ["main.py", "--cpu", "--offline"]
    import comfy.options
    comfy.options.enable_args_parsing()
    from comfy_api.latest import InputImpl
    import torch
    torch.set_num_threads(1)
    readers = {label: load_reader(path.resolve(), "gnm_bench_" + label)
               for label, path in (("before", args.baseline), ("after", args.package))}
    for reader in readers.values():
        reader.host.interrupt()  # Exclude one-time import of the host's model manager.
    with args.video.open("rb") as file:
        report = dict(chunk=args.chunk, rounds=args.rounds, video_sha256=hashlib.file_digest(file, "sha256").hexdigest(),
                      reader_sha256={k: hashlib.sha256(Path(v.__file__).read_bytes()).hexdigest()
                                     for k, v in readers.items()}, trials=[])
    report["modules_sha256"] = {
        label: {name: hashlib.sha256(Path(reader.__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("video.py", "host.py", "tensors.py")} for label, reader in readers.items()}
    report["environment"] = dict(python=sys.version.split()[0], av=readers["after"].av.__version__,
                                 torch=torch.__version__, torch_threads=torch.get_num_threads())
    reference = None
    print("Run directory", run, flush=True)
    for i in range(args.rounds):
        for key in (tuple(readers) if i % 2 == 0 else tuple(reversed(readers))):
            gc.collect()
            source = InputImpl.VideoFromFile(str(args.video.resolve()))
            values = read_clip(readers[key], source, args.chunk)
            signature = tuple(values[name] for name in ("frames", "shape", "time_hash", "tail_seconds", "rgb_hash"))
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError("Frame count, dimensions, PTS or RGB mismatch")
            print(key, i + 1, values["frames"], round(values["total_seconds"], 4), flush=True)
            report["trials"].append(dict(reader=key, **values))
            (run / "trials.json").write_text(json.dumps(report, indent=2), "utf8")
    report["identical_rgb_and_timeline"] = True
    report["median_seconds"] = {
        key: statistics.median(v["total_seconds"] for v in report["trials"] if v["reader"] == key)
        for key in readers}
    print("Decode and hash only", report["median_seconds"], flush=True)
    (run / "result.json").write_text(json.dumps(report, indent=2), "utf8")


if __name__ == "__main__":
    main()
