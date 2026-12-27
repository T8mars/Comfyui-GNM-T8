"""Measure actual, isolated Mitsuba jobs on the redistributable First-Take scene.

The optional clock fixture must contain a variable-rate video and a single
tone pulse. Retiming a copy of the sample is an audio synchronization test,
not tracking or a measurement of the fixture's face. Writes only to a new
directory. No model or renderer download.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import av
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from desktop import quality as q, workflow as wf
from gnmstudio._files import file_digest
from gnmstudio import api
from tools.validate_portable import offline


def check_video(file, take, expected_tone=None):
    with av.open(str(file)) as src:
        pts = np.array([float(f.pts*f.time_base) for f in src.decode(video=0)])
        audio = len(src.streams.audio)
        stream = src.streams.video[0]
        size = [stream.codec_context.width, stream.codec_context.height]
    assert len(pts) == len(take) and np.all(np.diff(pts) > 0)
    err = float(np.max(np.abs(pts - (take.times-take.times[0]))))
    assert err < 2e-6, err
    result = dict(frames=len(pts), audio_tracks=audio, max_time_error_s=err, size=size)
    if expected_tone is not None:
        assert audio == 1
        with av.open(str(file)) as src:
            for frame in src.decode(audio=0):
                a = frame.to_ndarray()
                idx = np.flatnonzero(np.abs(a[0]) > .05)
                if len(idx):
                    onset = float(frame.pts*frame.time_base + int(idx[0])/frame.sample_rate)
                    break
            else:
                raise ValueError("Expected the reference pulse in the exported selection")
        result.update(onset_s=onset, expected_s=expected_tone, audio_error_ms=abs(onset-expected_tone)*1000)
        assert result["audio_error_ms"] < 1, result
    else:
        assert audio == 0
    return result


def run(args):
    sys.addaudithook(offline)
    sample = ROOT/"examples/First-Take/take.npz"
    original = api.load_take(sample)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    os.environ["GNM_RENDER_CACHE"] = str(root/"cache")
    model = api.Engine(args.models, device="cpu", threads=8)
    results = dict(sample_sha256=hashlib.sha256(sample.read_bytes()).hexdigest(),
                   renderer_sha256=q.LOCK, jobs=[])
    def record():
        (root/"metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False,
                                                     allow_nan=False), "utf8")
    def job(name, take, mode=q.STILL, material="celadon", size="原始画幅", samples=16,
            angle=0, backend=None, audio=None, offset=0, expected=None):
        opts = dict(backend=backend or args.backend, material=material, spp=samples, exr=mode==q.STILL)
        state = dict(view="白模", yaw=angle, pitch=0, roll=0, zoom=1, size=size,
                     light=-42, audio=audio is not None, quality_render=opts)
        client = wf.Export(model, api, take, state, audio, offset, 0, len(take)-1, 0, mode, root, name)
        start = perf_counter()
        folder = client.run(lambda *_: None)
        seconds = perf_counter()-start
        report = json.loads((folder/"manifest.json").read_text("utf8"))["quality_render"]
        row = dict(name=name, seconds=seconds, renderer=report)
        if opts["backend"] != "auto":
            assert report["actual"] == opts["backend"]
        if mode == q.STILL:
            with Image.open(folder/"transparent.png") as img:
                assert img.mode == "RGBA" and list(img.size) == report["size"]
                img = np.array(img)
            w,h = report["size"]
            _,mask = model.render(take, 0, mode="mask", width=w, height=h, yaw=angle)
            hit = img[...,3] >= 128
            mask = mask > .5
            row["iou"] = float((mask & hit).sum()/(mask | hit).sum())
            assert row["iou"] > .99 and img[...,3].max() == 255 and img[...,3].min() == 0
            with (folder/"beauty.exr").open("rb") as f:
                assert f.read(4) == bytes.fromhex("762f3101")
        elif mode == q.MOVIE:
            row["video"] = check_video(folder/"render.mp4", take, expected)
        else:
            frames = sorted(folder.glob("frame_*.png"))
            assert len(frames) == len(take)
            for i,file in enumerate(frames, 1):
                assert file.name == f"frame_{i:06d}.png"
                with Image.open(file) as image:
                    assert image.mode == "RGBA" and list(image.size) == report["size"]
                    image.verify()
            row["frames"] = len(frames)
        results["jobs"].append(row)
        record()
        print(name, report["actual"], round(seconds,3), row.get("video",row.get("iou")),flush=True)
        return folder
    try:
        portrait = original.slice(15,16)
        with Image.open(job("cpu",portrait,backend="llvm")/"transparent.png") as image:
            left = np.asarray(image).astype(float)
        with Image.open(job("candidate",portrait)/"transparent.png") as image:
            right = np.asarray(image).astype(float)
        delta = abs(left-right)
        results["pixel_delta"] = dict(mean=float(delta.mean()), max=int(delta.max()), changed=int((delta>0).sum()))
        assert delta.mean() < .5
        job("hd",portrait,samples=64,size="竖屏 · 1080 × 1920",angle=-22)
        job("fine",portrait,samples=256,size="方形 · 512 × 512",angle=23,material="terracotta")
        job("sequence",original.slice(27,32),q.SEQUENCE,"porcelain")
        job("movie",original.slice(10,50),q.MOVIE,"slate",size="方形 · 512 × 512")
        if args.clock:
            media = wf.Media([args.clock])
            try:
                n = args.stop-args.first
                if not 1 < n <= len(original) or args.first < 0 or args.stop > len(media):
                    raise ValueError("Specify a valid range of 2–150 frames")
                fixture = original.slice(0,n)
                fixture.fps = media.fps
                media.bind_timing(fixture,args.first)
                assert wf.movie_clock(fixture,0,n-1) is not None
                expected = args.tone - media.timing.seconds(args.first)
                with args.clock.open("rb") as f:
                    results["clock"] = dict(frame_offset=args.first, frames=n, tone_s=args.tone,
                                            sha256=file_digest(f, "sha256").hexdigest())
                job("audio",fixture,q.MOVIE,offset=args.first,audio=media,expected=expected)
            finally:
                media.close()
    finally:
        model.close()
    record()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--models",type=Path,default=ROOT/"models")
    ap.add_argument("--backend",choices=tuple(q.DEVICES),default="auto")
    ap.add_argument("--clock",type=Path)
    ap.add_argument("--first",type=int,default=463)
    ap.add_argument("--stop",type=int,default=498)
    ap.add_argument("--tone",type=float,default=20)
    if not __debug__:
        ap.error("Assertions must be enabled")
    run(ap.parse_args())
