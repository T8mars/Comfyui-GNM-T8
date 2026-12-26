"""Small, locally generated media. No external model, network, or display required."""
from __future__ import annotations

import copy
from contextlib import nullcontext
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from desktop import app, media_timing, workflow as wf
from gnmstudio import api


def no_progress(*args):
    pass


class Renderer:
    def render(self, item, index, width, height, **kwargs):
        return (np.full((height, width, 3), 16+3*index, np.uint8),
                np.ones((height, width), np.float32))


class TestPacketTiming(unittest.TestCase):
    """One small fake demuxer exercises the paths unavailable on valid clips."""

    def inspect(self, packets, frames, *, count=3, progress=None):
        stream = SimpleNamespace(time_base=Fraction(1, 30), frames=count, start_time=0,
                                 codec_context=SimpleNamespace(coded_side_data={}), average_rate=30)
        def generate(values):
            if values is None:
                raise AssertionError("Ordinary CFR must not trigger a decode pass")
            for value in values:
                yield SimpleNamespace(pts=value, duration=1, size=1, is_discard=False)
        container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), start_time=0,
                                    demux=lambda s: generate(packets), decode=lambda s: generate(frames))
        with patch.object(media_timing, "_open", return_value=nullcontext(container)):
            return media_timing.inspect_video("test.mp4", 30., count, progress=progress)

    def test_missing_packet_pts_requires_decode_and_invalid_clocks_fail(self):
        timing = self.inspect([0, None, 2], [0, 1, 2])
        np.testing.assert_array_equal(timing.pts, [0, 1, 2])
        for decoded in ([0, 1, 1], [0, 2, 1], [0, None, 2], [], [-2**63, 1, 2]):
            with self.subTest(decoded=decoded), self.assertRaises(ValueError):
                self.inspect([0, 1, 1], decoded)

    def test_track_limit_cfr_no_decoder_or_retained_pts_and_cancellable(self):
        n = 200_000
        timing = self.inspect(range(n), None, count=n)
        self.assertIsNone(timing.pts)
        self.assertEqual(timing.total, n)
        self.assertAlmostEqual(timing.seconds(n), n/30)
        def cancel(i, total, stage):
            if i >= 512:
                raise wf.Cancelled()
        with self.assertRaises(wf.Cancelled):
            self.inspect(range(n), None, count=n, progress=cancel)


class TestStillCache(unittest.TestCase):
    def test_local_edit_does_not_reuse_previous_pixels(self):
        with tempfile.TemporaryDirectory(prefix="GNM 还原 ") as base:
            path = Path(base)/"素材.png"
            Image.new("RGB", (96, 72), (30, 20, 10)).save(path)
            media = wf.Media([path])
            try:
                self.assertEqual(tuple(media[0][0, 0]), (30, 20, 10))
                replacement = Path(base)/"新图.png"
                Image.new("RGB", (96, 72), (20, 10, 30)).save(replacement)
                replacement.replace(path)
                self.assertEqual(tuple(media[0][0, 0]), (20, 10, 30))
            finally:
                media.close()


def movie(path, variable=True, audio_length=2):
    # Gray level encodes the original frame ordinal. The audio beep begins at 1.25 s.
    levels = 16 + 4*np.arange(48, dtype=np.uint8)
    frames = np.broadcast_to(levels[:, None, None, None], (48, 48, 64, 3))
    video_filter = r"select=lt(n\,24)+not(mod(n\,2))" if variable else "null"
    arguments = [
        wf.ffmpeg(), "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", "64x48", "-framerate", "24", "-i", "pipe:0",
        "-f", "lavfi", "-i", f"sine=frequency=500:sample_rate=48000:duration={audio_length}",
        "-af", "volume=0:enable='lt(t,1.25)'", "-vf", video_filter, "-vsync", "vfr",
        "-pix_fmt", "yuv420p", "-filter_threads", "1", "-c:v", "libx264", "-crf", "7",
        "-g", "8", "-threads", "1", "-c:a", "aac", str(path)]
    subprocess.run(arguments, input=frames.tobytes(), check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return path


def balanced_movie(path):
    """A 24 fps file with slower then faster motion between frames 450 and 500.

    The 1,440-frame count, guessed rate and 60-second duration are identical
    to ordinary CFR. Gray levels encode ordinals. The tone begins at 20 s.
    """
    raw = path.with_name("local-clock.mp4")
    with av.open(str(raw), "w") as container:
        stream = container.add_stream("libx264", rate=24)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 48, 32, "yuv420p"
        codec.thread_count = 1
        codec.options = {"preset": "ultrafast", "crf": "14", "g": "16", "bf": "0"}
        for i in range(1441):
            frame = None
            if i < 1440:
                frame = av.VideoFrame.from_ndarray(np.full((32, 48, 3), i % 240, "u1"), format="rgb24")
                frame.pts = i
            for packet in stream.encode(frame):
                index = packet.pts
                delay = max(0, min(index-450, 500-index))
                packet.time_base = Fraction(1, 48)
                packet.pts = packet.dts = index*2 + delay
                packet.duration = 2
                container.mux(packet)
    subprocess.run([wf.ffmpeg(), "-nostdin", "-n", "-v", "error", "-i", str(raw),
                    "-f", "lavfi", "-i", "sine=frequency=760:sample_rate=48000:duration=0.3",
                    "-af", "adelay=20000:all=1", "-c:v", "copy", "-c:a", "aac", str(path)],
                   check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return path


def take_for(media, start=6, stop=34):
    track = api.blank(stop-start, *media.size, media.fps, "video")
    track.valid[:] = True
    track.source["studio_track"] = "4" * 64
    media.bind_timing(track, start)
    item = api.initialize(track, np.eye(3))
    item.translation[:, 2] = .8
    return track, media.bind_timing(item, start)


@unittest.skipUnless(shutil.which("ffmpeg") or (wf.ROOT/"bin/ffmpeg.exe").is_file(), "FFmpeg required")
class TestLocalVideo(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="GNM 片段 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root/"导出"
        self.controls = dict(app.CONTROLS, view="白模")

    def open_media(self, path):
        media = wf.Media([path])
        self.addCleanup(media.close)
        return media

    def check_seeks(self, path):
        with av.open(str(path)) as container:
            decoded = list(container.decode(video=0))
        media = self.open_media(path)
        self.assertEqual(len(media), len(decoded))
        for idx in np.random.default_rng(13).permutation(len(decoded)).tolist():
            np.testing.assert_array_equal(media[idx], decoded[idx].to_ndarray(format="rgb24"))
            self.assertAlmostEqual(media.timing.seconds(idx), decoded[idx].time-decoded[0].time, places=6)
        self.assertLessEqual(len(media._recent), 8)
        self.assertLessEqual(media._recent_bytes, 24*1024**2)
        media.close()
        self.assertEqual(media._recent_bytes, 0)
        return media

    def test_vfr_random_seek_matches_each_presentation_frame(self):
        media = self.check_seeks(movie(self.root/"变帧率.mp4"))
        self.assertTrue(media.variable_timing)
        self.assertEqual(len(media), 36)

    def test_trimmed_npz_rejects_mismatched_frame_times_or_offset(self):
        media = self.open_media(movie(self.root/"原片.mp4"))
        track, take = take_for(media)
        media.verify_timing(take, 6)
        with self.assertRaisesRegex(ValueError, "视频帧时间"):
            media.verify_timing(track, 5)
        take.times[5] += .012
        with self.assertRaisesRegex(ValueError, "视频帧时间"):
            media.verify_timing(take, 6)
        del take.meta["source_first_frame"]
        media.verify_timing(take, 6)

    def test_content_sample_blocks_a_different_clip_with_the_same_timing(self):
        source = movie(self.root/"正确原片.mp4")
        other = movie(self.root/"音轨已变化.mp4", audio_length=3)
        a, b = self.open_media(source), self.open_media(other)
        self.assertEqual((len(a), a.size, a.fps), (len(b), b.size, b.fps))
        np.testing.assert_array_equal(a.timing.pts, b.timing.pts)
        track, take = take_for(a)
        digest = api.video_sample_hash(source)
        self.assertEqual(take.meta["source_sample_sha256"], digest)
        self.assertEqual(track.source["source_sample_sha256"], digest)
        self.assertNotEqual(digest, b.video_hash)
        with self.assertRaisesRegex(ValueError, "抽样"):
            b.verify_specification(a.specification())
        with self.assertRaisesRegex(ValueError, "抽样"):
            b.verify_timing(take, 6)
        scene = wf.save_project(self.out, "原片快照", a, take, None, {"offset": 6}, api, track=track)
        spec = json.loads(scene.read_text("utf-8"))
        spec["sources"] = [str(other)]
        scene.write_text(json.dumps(spec), "utf-8")
        with self.assertRaisesRegex(ValueError, "抽样"):
            wf.open_project(scene, api)
        source_media, restored, _, _, state, missing = wf.open_project(scene, api, allow_offline=True)
        self.assertTrue(missing)
        self.assertIsNone(source_media)
        self.assertIn("抽样", state["_source_error"])
        self.assertEqual(restored.meta["source_sample_sha256"], digest)
        self.assertEqual(state["_track"].source["source_sample_sha256"], digest)
        copy_path = self.root/"仅改名.mp4"
        shutil.copyfile(source, copy_path)
        same = self.open_media(copy_path)
        same.verify_specification(a.specification())
        same.verify_timing(take, 6)

    def test_partial_repair_manifest_does_not_fabricate_an_anchor(self):
        media = self.open_media(movie(self.root/"历史.mp4"))
        track, take = take_for(media)
        take.meta["shot_repairs"] = [dict(first=0, last=4, anchor=None, partial_source=True)]
        job = wf.Export(Renderer(), api, take, self.controls, media, 6, 1, 3, 2,
                        "当前帧 PNG", self.out, "局部")
        folder = job.run(no_progress)
        repair = json.loads((folder/"manifest.json").read_text("utf-8"))["shot_repairs"][0]
        self.assertEqual(repair["shot_frames_1based"], [7, 11])
        self.assertIsNone(repair["anchor_frame_1based"])
        self.assertTrue(repair["partial_source"])

    def test_mkv_longer_audio_does_not_create_phantom_video_frames(self):
        media = self.check_seeks(movie(self.root/"额外音频.mkv", variable=False, audio_length=3))
        self.assertEqual(len(media), 48)

    def test_short_change_between_probes_uses_entire_presentation_clock(self):
        path = self.root/"中间局部变速.mp4"
        subprocess.run([wf.ffmpeg(), "-n", "-v", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=96x64:rate=24:duration=60",
                        "-vf", r"select=not(between(n\,450\,463))+not(mod(n\,2))", "-vsync", "vfr",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "16", "-threads", "1",
                        str(path)], check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with av.open(str(path)) as container:
            stamps = np.array([f.time for f in container.decode(video=0)])
        media = self.open_media(path)
        self.assertTrue(media.variable_timing)
        self.assertEqual(len(media), 1433)
        np.testing.assert_allclose(media.timing.segment(0, len(media)), stamps, rtol=0., atol=1e-9)

    def test_balanced_rate_change_one_scan_exact_seeks_and_trimmed_audio(self):
        path = balanced_movie(self.root/"均衡局部变速.mp4")
        with av.open(str(path)) as source:
            stream = source.streams.video[0]
            self.assertEqual(stream.average_rate, 24)
            stamps = np.array([frame.time for frame in source.decode(video=0)])
        self.assertEqual(len(stamps), 1440)
        self.assertAlmostEqual(stamps[475] - 475/24, 12.5/24)
        self.assertAlmostEqual(stamps[-1], 1439/24)
        self.assertTrue(wf.variable_timing(path, 24))
        with patch.object(media_timing, "_collect", wraps=media_timing._collect) as scan:
            media = self.open_media(path)
            self.assertEqual(scan.call_count, 1)
            self.assertFalse(scan.call_args.kwargs.get("decode", False))
        self.assertTrue(media.variable_timing)
        np.testing.assert_allclose(media.timing.segment(0, len(media)), stamps, atol=1e-9, rtol=0.)
        for i in (475, 500, 461, 498, 1439):
            self.assertLess(abs(float(media[i].mean()) - i % 240), 3)
        _, item = take_for(media, 440, 520)
        job = wf.Export(Renderer(), api, item, dict(self.controls, audio=True), media,
                        440, 23, 57, 23, "视频 MP4", self.out, "局部变速")
        result = job.run(no_progress)/"render.mp4"
        with av.open(str(result)) as output:
            actual = np.array([frame.time for frame in output.decode(video=0)])
            np.testing.assert_allclose(actual, stamps[463:498]-stamps[463], rtol=0., atol=1e-6)
        with av.open(str(result)) as output:
            pcm = np.concatenate([frame.to_ndarray().ravel() for frame in output.decode(audio=0)])
            onset = np.flatnonzero(np.abs(pcm) > .05)[0] / 48000
            self.assertLess(abs(onset - (20.-stamps[463])), .005)

    def test_cfr_decoder_keeps_known_count(self):
        media = self.check_seeks(movie(self.root/"普通.mp4", variable=False))
        self.assertFalse(media.variable_timing)
        self.assertEqual(len(media), 48)

    def test_recent_frames_do_not_move_decoder_and_low_memory_drops_cache(self):
        for variable in (False, True):
            media = self.open_media(movie(self.root/f"邻帧_{variable}.mp4", variable=variable))
            previous = media[4]
            current = media[5]
            self.assertIs(media[4], previous)
            self.assertEqual(media._pos, 5)
            self.assertGreater(int(media[6][0, 0, 0]), int(current[0, 0, 0]))
            self.assertGreater(media._recent_bytes, 0)
            media.low_memory(True)
            np.testing.assert_equal(media[4], previous)
            self.assertFalse(media._recent)
            self.assertEqual(media._recent_bytes, 0)
            media.clear_cache()
            np.testing.assert_equal(media[4], previous)

    def test_cancel_time_index_releases_the_source(self):
        path = movie(self.root/"中止.mp4")
        def stop(*args):
            raise wf.Cancelled()
        with self.assertRaises(wf.Cancelled):
            wf.Media([path], progress=stop)
        path.rename(self.root/"仍可移动.mp4")

    def test_trimmed_export_preserves_pts_frame_count_and_audio_event(self):
        media = self.open_media(movie(self.root/"音画.mp4"))
        track, item = take_for(media)
        np.testing.assert_equal(track.times, item.times)
        start, end = 5, 25
        selected = item.slice(start, end+1)
        self.assertEqual(selected.first_frame, 11)
        self.assertAlmostEqual(selected.meta["source_last_duration_seconds"], item.times[26]-item.times[25])
        expected = item.times[start:end+1] - item.times[start]
        duration = item.times[end+1] - item.times[start]
        for audio, fmt in ((False, "视频 MP4"), (True, "对照视频 MP4")):
            self.controls["audio"] = audio
            job = wf.Export(Renderer(), api, item, self.controls, media, 6, start, end, start,
                            fmt, self.out, "片段")
            folder = job.run(no_progress)
            result = folder/"render.mp4"
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["manifest.json", "render.mp4"])
            manifest = json.loads((folder/"manifest.json").read_text("utf-8"))
            self.assertEqual(manifest["timing"], "VFR")
            self.assertEqual(manifest["timeline_frames_1based"], [12, 32])
            self.assertAlmostEqual(manifest["duration_s"], duration)
            with av.open(str(result)) as saved:
                video = saved.streams.video[0]
                frames = list(saved.decode(video=0))
                np.testing.assert_allclose([f.time for f in frames], expected, rtol=0, atol=1e-6)
                self.assertEqual(frames[0].width, 128 if audio else 64)
                self.assertAlmostEqual(video.duration*float(video.time_base), duration, places=5)
                self.assertEqual(len(saved.streams.audio), int(audio))
            if audio:
                with av.open(str(result)) as saved:
                    stream = saved.streams.audio[0]
                    pcm = np.concatenate([f.to_ndarray().flatten() for f in saved.decode(audio=0)])
                    onset = np.flatnonzero(np.abs(pcm) > .05)[0] / stream.codec_context.sample_rate
                    # The source's volume filter updates once per 1024-sample block.
                    self.assertLess(abs(onset - (1.25-item.times[start])), .028)
                    self.assertLess(abs(stream.duration*float(stream.time_base)-duration), .025)

    def test_late_audio_and_packet_gap_keep_continuous_pcm(self):
        # The audio starts half a second after the picture and has no packets
        # for part of the first second. Both PTS-aware players and readers
        # concatenating decoded samples should hear the same two bursts.
        for variable in (False, True):
            path = self.root/("间断VFR.mkv" if variable else "间断CFR.mkv")
            vf = r"select=lt(n\,20)+not(mod(n\,2))" if variable else "null"
            filt = (r"aselect=not(between(t\,0.48\,1.14)),"
                    r"volume=0:enable='lt(t,0.25)+between(t,0.36,1.25)+gt(t,1.36)',asetpts=PTS+0.5/TB")
            subprocess.run([wf.ffmpeg(), "-v", "error", "-n", "-nostdin", "-f", "lavfi",
                            "-i", "testsrc=size=64x48:rate=20:duration=2",
                            "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=48000:duration=1.5",
                            "-af", filt, "-vf", vf, "-vsync", "vfr", "-pix_fmt", "yuv420p",
                            "-filter_threads", "1", "-c:v", "libx264", "-threads", "1",
                            "-c:a", "pcm_s16le", str(path)], check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            with av.open(str(path)) as c:
                signal = [f.time for f in c.decode(audio=0) if np.abs(f.to_ndarray()).max() > 2048]
                self.assertGreater(len(signal), 4)
                onset = [t for n, t in enumerate(signal) if not n or t-signal[n-1] > .25]
                np.testing.assert_allclose(onset, [.75, 1.75], rtol=0., atol=.025)
            media = self.open_media(path)
            _, take = take_for(media, 0, len(media))
            for start in (0, 5):
                with self.subTest(variable=variable, start=start):
                    job = wf.Export(Renderer(), api, take, dict(self.controls, audio=True), media, 0,
                                    start, len(take)-1, start, "视频 MP4", self.out, "校时")
                    result = job.run(no_progress)/"render.mp4"
                    with av.open(str(result)) as c:
                        frames = list(c.decode(audio=0))
                        self.assertGreater(len(frames), 0)
                        offset = 0
                        for f in frames:
                            self.assertEqual(round(f.time * f.sample_rate), offset)
                            offset += f.samples
                        pcm = np.concatenate([f.to_ndarray().ravel() for f in frames])
                    active = np.flatnonzero(np.abs(pcm) > .05)
                    edges = active[np.r_[True, np.diff(active) > 12000]]
                    np.testing.assert_allclose(edges / 48000, np.array(onset) - start/20,
                                               rtol=0., atol=.002)

    def test_encoder_error_does_not_publish_or_leave_handles_open(self):
        invalid = self.root/"损坏的音轨.mp4"
        invalid.write_bytes(b"invalid local video")
        with self.assertRaisesRegex(RuntimeError, "视频编码失败"):
            with wf.publish(self.out, "输出") as (staging, folder):
                enc = wf.Encoder(staging/"render.mp4", 384, 256, 25, invalid, duration=.24)
                try:
                    for _ in range(6):
                        enc.add(np.zeros((256, 384, 3), np.uint8))
                except BaseException:
                    enc.finish(cancel=True)
                    raise
                enc.finish()
        self.assertFalse(folder.exists())
        self.assertIsNotNone(enc.process.poll())
        self.assertTrue(enc.process.stdin.closed)
        self.assertTrue(enc.log.closed)
        self.assertFalse(list(self.out.iterdir()))

    def test_cancel_vfr_output_is_not_published(self):
        media = self.open_media(movie(self.root/"中止导出.mp4"))
        _, item = take_for(media)
        job = wf.Export(Renderer(), api, item, self.controls, media, 6, 1, 24, 2,
                        "视频 MP4", self.out, "片段")
        def stop(n, total, message):
            if n > 2:
                raise wf.Cancelled()
        with self.assertRaises(wf.Cancelled):
            job.run(stop)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_project_restores_same_clock_for_tracking_coarse_and_refined_data(self):
        path = movie(self.root/"双轨.mp4")
        media = self.open_media(path)
        track, coarse = take_for(media)
        refined = copy.deepcopy(coarse)
        refined.expression += .25
        refined.meta["refinement"] = {"executed_steps": 250}
        scene = wf.save_project(self.out, "精修", media, refined, None, {"offset": 6}, api, coarse, track)
        media.close()
        self.assertFalse((scene.parent/"track.npz").exists())
        moved = path.rename(self.root/"移开.mp4")
        _, predicted, _, before, state, missing = wf.open_project(scene, api)
        self.assertTrue(missing)
        self.assertEqual(state["_track"].source["studio_track"], track.source["studio_track"])
        self.assertEqual(state["_track"].source["source_first_frame"], 6)
        self.assertEqual(wf.frame_seconds(state["_track"], len(track)), wf.frame_seconds(coarse, len(track)))
        np.testing.assert_array_equal(state["_track"].valid, track.valid)
        offline = state.pop("_offline")
        pending = wf.save_project(self.out, "离线编辑", None, predicted, None, {"offset": 6},
                                  api, before, state["_track"], offline=offline)
        moved.rename(path)
        source, predicted, _, original, state, missing = wf.open_project(pending, api)
        self.addCleanup(source.close)
        self.assertFalse(missing)
        for restored in (predicted, original, state["_track"]):
            np.testing.assert_array_equal(restored.times, track.times)
        self.assertEqual(predicted.meta["source_first_frame"], 6)
        self.assertEqual(predicted.meta["source_last_duration_seconds"],
                         coarse.meta["source_last_duration_seconds"])
        self.assertGreater(predicted.meta["max_cfr_error_seconds"], .1)
        bad = json.loads(pending.read_text("utf-8"))
        bad["media"]["presentation_clock"] = "wrong"
        pending.write_text(json.dumps(bad), "utf-8")
        with self.assertRaisesRegex(ValueError, "视频帧时间"):
            wf.open_project(pending, api)
