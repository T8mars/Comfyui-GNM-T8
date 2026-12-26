"""Headless checks for desktop projects, frame selection and actual MP4 + audio."""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from desktop import app, components, workflow as wf
from gnmstudio import api


def synthetic_take(n=6, width=64, height=48, fps=12):
    track = api.blank(n, width, height, fps=fps, mode="video")
    track.valid[:] = True
    take = api.initialize(track, np.eye(3))
    take.translation[:, 2] = 0.75
    take.expression[:, 0] = np.arange(n)
    return take


class SyntheticRenderer:
    def render(self, take, index, **opts):
        image = np.full((take.height, take.width, 3), 10 + index * 20, "uint8")
        return image, np.full(image.shape[:2], .5, np.float32)


def progress(*_args):
    pass


class TestDesktop(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="GNM 角色 ")
        self.base = Path(self.temp.name)
        self.state = {**app.CONTROLS, "view": "白模"}

    def tearDown(self):
        self.temp.cleanup()

    def test_letterbox_drag(self):
        self.assertEqual(components.inside_box((850, 230), (290, 30), (200, 20, 600, 400),
                                               (1200, 800)), (180, 20, 1200, 420))
        self.assertIsNone(components.inside_box((101, 100), (100, 100), (0, 0, 100, 100), (8, 8)))
        self.assertEqual(components.clock(30, 30), "00:01.000")

    def test_camera_short_arc(self):
        a, b = (dict(yaw=yaw, pitch=0, roll=0, zoom=zoom) for yaw, zoom in [(170, .5), (-170, 1.5)])
        state = dict(self.state, motion=True, cam_a=a, cam_b=b)
        mid = wf.camera_values(state, 15, 10, 20)
        self.assertAlmostEqual(abs(mid["yaw"]), 180)
        self.assertAlmostEqual(mid["zoom"], 1.)
        self.assertEqual(wf.camera_values(state, 10, 10, 20), a)
        self.assertEqual(wf.camera_values(state, 20, 10, 20), b)

    def test_settings_round_trip(self):
        cfg = {**wf.DEFAULTS, "model": str(self.base), "threads": 8}
        settings = self.base / "studio.json"
        wf.save_settings(cfg, settings)
        self.assertEqual(wf.paths_from_settings(settings), cfg)

    def test_settings_ignore_only_malformed_fields(self):
        settings = self.base / "损坏的设置.json"
        for threads in ("1e900", "false", "8.1", "null", "[]", "-8", "NaN"):
            values = json.dumps(dict(low_memory=True, device=[], quality=next(iter(wf.QUALITIES)),
                                     output=str(self.base), model="\x00bad", threads="TEST"))
            settings.write_text(values.replace('"TEST"', threads), "utf-8-sig")
            cfg = wf.paths_from_settings(settings)
            self.assertTrue(cfg["low_memory"])
            self.assertEqual(cfg["output"], str(self.base))
            for key in ("model", "threads", "device"):
                self.assertEqual(cfg[key], wf.DEFAULTS[key])
        settings.write_text('{"threads":" 8 "}', "utf-8")
        self.assertEqual(wf.paths_from_settings(settings)["threads"], 8)

    def test_same_size_photos_are_checked_in_order_and_can_move(self):
        files = [self.base / f"{i}.png" for i in range(2)]
        for i, path in enumerate(files):
            Image.new("RGB", (64, 48), (20+i, 0, 0)).save(path)
        media = wf.Media(files)
        self.addCleanup(media.close)
        saved = media.specification()
        self.assertEqual(len(saved["photo_order_sha256"]), 64)
        reverse = wf.Media(files[::-1])
        self.addCleanup(reverse.close)
        with self.assertRaisesRegex(ValueError, "顺序"):
            reverse.verify_specification(saved)
        legacy = dict(saved)
        legacy.pop("photo_order_sha256")
        reverse.verify_specification(legacy)
        moved = self.base / "改名.png"
        shutil.copyfile(files[1], moved)
        same = wf.Media([files[0], moved])
        self.addCleanup(same.close)
        same.verify_specification(saved)
        take = synthetic_take(2, fps=media.fps)
        scene = wf.save_project(self.base, "双图", media, take, None, self.state, api)
        Image.new("RGB", (64, 48), (23, 0, 0)).save(files[1])
        with self.assertRaisesRegex(ValueError, "照片内容"):
            wf.open_project(scene, api)
        opened, restored, _, _, state, missing = wf.open_project(scene, api, allow_offline=True)
        self.assertIsNone(opened)
        self.assertTrue(missing)
        self.assertEqual(state["_offline"][1], saved)
        np.testing.assert_array_equal(restored.expression, take.expression)
        job = wf.Export(SyntheticRenderer(), api, take, dict(self.state, view="叠加"), media, 0,
                        0, 1, 0, "PNG 序列", self.base / "输出", "预览")
        with self.assertRaisesRegex(ValueError, "重新分析"):
            job.run(progress)
        self.assertFalse(list((self.base / "输出").iterdir()))

    def test_live2d_mapping(self):
        mapping = wf.live2d_mapping({"ParamEyeLOpen": {"id": "MyEye", "gain": "-1.0", "offset": "1"}})
        self.assertEqual(len(mapping), 11)
        self.assertEqual(mapping["ParamEyeLOpen"]["gain"], -1.)
        for change in ({"gain": "NaN"}, {"id": "ParamAngleX"}, {"max": 0}):
            with self.assertRaises(ValueError):
                wf.live2d_mapping({"ParamEyeLOpen": change})

    def test_snapshot_and_relink(self):
        paths = [self.base / f"图片_{i}.png" for i in range(2)]
        for i, path in enumerate(paths):
            Image.new("RGB", (64 - 8*i, 48), (80, i*10, 0)).save(path)
        media = wf.Media(paths)
        self.assertEqual(media[:][1].shape, (48, 64, 3))
        self.assertEqual(media[::-1][0].shape, (48, 64, 3))
        track = synthetic_take(2)
        project = wf.save_project(self.base, "测试", media, track, track.slice(0, 1), self.state, api, track)
        self.assertFalse(Path(json.loads(project.read_text("utf-8"))["sources"][0]).is_absolute())
        loaded, take, card, original, state, missing = wf.open_project(project, api)
        self.assertFalse(missing)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(len(card), 1)
        self.assertEqual(state, self.state)
        np.testing.assert_allclose(take.expression, track.expression)
        np.testing.assert_allclose(original.expression, track.expression)
        loaded.close()
        media.close()
        paths[0].unlink()
        self.assertTrue(wf.open_project(project, api)[-1])

    def test_cancelled_sequence_unpublished(self):
        job = wf.Export(SyntheticRenderer(), api, synthetic_take(), self.state, None, 0, 1, 4, 1,
                        "透明 PNG 序列", self.base, "角色")
        def cancel(n, *args):
            if n == 2:
                raise wf.Cancelled()
        with self.assertRaises(wf.Cancelled):
            job.run(cancel)
        self.assertEqual(list(self.base.iterdir()), [])
        folder = job.run(progress)
        self.assertEqual(len(list(folder.glob("*.png"))), 4)
        with Image.open(folder / "frame_000002.png") as frame:
            self.assertEqual(frame.getpixel((0, 0)), (30, 30, 30, 128))
        self.assertNotEqual(job.run(progress), folder)

    def test_worker_cancel(self):
        worker = wf.Worker()
        try:
            def process(p):
                while True:
                    time.sleep(.005)
                    p(0, 1, "test")
            worker.submit(process, None)
            worker.cancel.set()
            while True:
                kind, body = worker.events.get(timeout=2)
                if kind == "result":
                    self.assertIsInstance(body[2], wf.Cancelled)
                    break
        finally:
            worker.close()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_video_trimmed_with_audio_and_silent(self):
        for audio in (True, False):
            source = self.base / ("视频" + str(audio) + ".mp4")
            args = [wf.ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x48:d=2:r=12"]
            if audio:
                args.extend(["-f", "lavfi", "-i", "sine=frequency=880:duration=2", "-c:a", "aac"])
            subprocess.run([*args, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
            media = wf.Media([source])
            try:
                self.assertEqual(media.total, 24)
                self.assertEqual(len(media[5:15]), 10)
                self.assertEqual(media[10].shape, (48, 64, 3))
                job = wf.Export(SyntheticRenderer(), api, synthetic_take(10), self.state, media, 5, 1, 6, 0,
                                "对照视频 MP4", self.base, "对照")
                movie = job.run(progress) / "render.mp4"
                streams = json.loads(subprocess.check_output(
                    ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(movie)]))["streams"]
                video = next(s for s in streams if s["codec_type"] == "video")
                self.assertEqual(int(video["nb_frames"]), 6)
                self.assertEqual(int(video["width"]), 128)
                self.assertEqual(any(s["codec_type"] == "audio" for s in streams), audio)
                if audio:
                    data = subprocess.check_output([wf.ffmpeg(), "-v", "error", "-i", str(movie),
                                                    "-map", "0:a:0", "-f", "f32le", "-"])
                    samples = np.frombuffer(data, "<f4")
                    self.assertGreater(float(np.max(np.abs(samples))), .01)
                    self.assertLess(abs(len(samples) / 44100 - .5), 1. / 12)
            finally:
                media.close()

    def test_withdrawn_ui_project(self):
        try:
            root = app.tk.Tk()
        except app.tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        cfg = dict(wf.DEFAULTS, project=str(self.base))
        def wait():
            until = time.monotonic() + 8.
            while time.monotonic() < until:
                root.update()
                if not any([studio.busy, studio.previewing, studio.preview_job, studio.preview_wanted]):
                    return
                time.sleep(.02)
            self.fail("UI task timed out")
        errors = []
        with patch.object(app.messagebox, "showerror", side_effect=lambda *a, **kw: errors.append(a)):
            studio = app.Studio(root, api=api, cfg=cfg)
            try:
                studio.engine = SyntheticRenderer()
                studio.replace(None, synthetic_take())
                studio.seek(3)
                studio.trim("in")
                studio.vars["strength"].set(1.25)
                wait()
                self.assertEqual(studio.current_image.size, (64, 48))
                studio.save_project()
                wait()
                project = studio.last_output / "scene.json"
                self.assertTrue(project.exists())
                with patch.object(app.filedialog, "askopenfilename", return_value=str(project)), \
                     patch.object(app.messagebox, "askyesno", return_value=True):
                    studio.open_project()
                    wait()
                self.assertEqual(studio.first, 3)
                self.assertEqual(studio.vars["strength"].get(), 1.25)
                self.assertEqual(len(studio.take), 6)
                self.assertFalse(errors)
            finally:
                studio.worker.close()
                root.destroy()


if __name__ == "__main__":
    unittest.main()
