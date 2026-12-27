"""Portable coverage of native animation, clip clocks, guards and cancellation."""
import contextlib
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

if __package__:
    from ._contexts import TestCase
else:
    from _contexts import TestCase
from unittest.mock import patch

import numpy as np

from ComfyUI_GNM import host, nodes
from gnmstudio import api, assets


def sample():
    track = api.blank(10, 64, 32, fps=10., mode="video")
    track.valid[:] = True
    track.valid[3] = False
    track.shots[6:] = 1
    track.times[:] = [.10, .25, .30, .48, .50, .65, .72, .88, .90, 1.]
    params = api.initialize(track, np.eye(3))
    params.interpolated[5] = True
    params.meta.update(source_first_frame=17, source_start_seconds=2., source_last_time_seconds=1.,
                       source_last_duration_seconds=.03, source_sample_sha256="a" * 64,
                       source_crop_xywh=[2, 2, 64, 32], cut_frames=[6])
    return params


def synthetic_curves(n=12):
    names = ["eyes_closed_l", "eyes_closed_r", "jaw_drop"]
    names += [name + "_" + side for side in ("l", "r") for name in (
        "eyes_look_left", "eyes_look_right", "eyes_look_up", "eyes_look_down",
        "lip_corner_puller", "lip_corner_depressor", "outer_brow_raiser", "brow_lowerer")]
    valid = [True] * n
    rot = np.zeros((n, 4, 3))
    rot[:, 0, 0] = np.pi
    values = np.zeros((n, len(names)))
    values[:, 2] = .125
    return dict(valid=valid, fps=30., times=[3 + i / 30. for i in range(n)], rotations=rot.tolist(),
                shots=[int(i >= 6) for i in range(n)], names=names, values=values.tolist(),
                frames=list(range(21, 21 + n)), source_last_duration_seconds=.01)


class AssetFixture:
    @contextlib.contextmanager
    def engine(self, name):
        if name != "shape":
            raise ValueError("unexpected stage")
        yield self

    @staticmethod
    def mesh(params, i=0):
        return np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., params.times[i]]]), np.array([[0, 1, 2]])


class TestNativeMotion(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        if "folder_paths" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "folder_paths", sys.modules["folder_paths"])
        else:
            self.addCleanup(sys.modules.pop, "folder_paths", None)
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_output_directory=lambda: str(self.root / "output"),
            get_input_directory=lambda: str(self.root / "input"))
        self.enterContext(patch.object(host, "interrupt"))
        self.enterContext(patch.object(host, "progress", return_value=lambda *a: None))

    def test_ranges_split_on_shots_and_holes_and_keep_vfr(self):
        take = sample()
        values = [(0, 3), (4, 6), (6, 10)]
        for i, (a, b) in enumerate(values):
            params, video, length, fps, report = nodes.GNMTakeRange.run(take, "valid_run", i)
            self.assertIsNone(video)
            self.assertEqual(len(params), length)
            self.assertEqual(fps, 10.)
            self.assertTrue(params.valid.all())
            np.testing.assert_array_equal(take.times[a:b], params.times)
            details = json.loads(report)
            self.assertEqual(details["ranges"], 3)
            self.assertEqual(details["first_frame"], 17 + a)
            self.assertAlmostEqual(details["duration_s"], (take.times[b] if b < 10 else 1.03) - take.times[a])
        part = nodes.GNMTakeRange.run(take, "shot", 0, start=1, stop=5)
        self.assertEqual(json.loads(part[-1])["missing"], [[2, 3]])
        last = nodes.GNMTakeRange.run(part[0], start=1, stop=3)[0]
        self.assertEqual(last.first_frame, 19)
        self.assertAlmostEqual(last.meta["source_last_duration_seconds"], .02)
        self.assertEqual(take.meta["cut_frames"], [6])
        self.assertEqual(last.meta["cut_frames"], [])

    def test_ranges_reject_nonexistent_or_reversed(self):
        for kwargs in (dict(index=1), dict(start=5, stop=4), dict(start=-1), dict(start=True),
                       dict(mode="shot", index=2), dict(mode="valid_run", index=3),
                       dict(mode="shot", index=1, stop=5), dict(mode="bogus")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                nodes.GNMTakeRange.run(sample(), **kwargs)
        take = sample()
        take.valid.fill(False)
        with self.assertRaisesRegex(ValueError, "有效"):
            nodes.GNMTakeRange.run(take, "valid_run")
        take.mode = "batch"
        with self.assertRaisesRegex(ValueError, "视频"):
            nodes.GNMTakeRange.run(take, "shot")

    def test_animated_glb_skip_missing_never_compacts_time(self):
        take = sample()
        with self.assertRaisesRegex(ValueError, "人脸"):
            nodes.GNMSaveAnimatedGLB.run(AssetFixture(), take)
        for weights in ("sparse", "dense", "auto"):
            folder, info = nodes.GNMSaveAnimatedGLB.run(AssetFixture(), take, prefix="动画片段",
                                                        part_frames=2, gaps="split", weights=weights)
            path = self.root / "output" / folder
            doc = json.loads((path / "manifest.json").read_text("utf8"))
            self.assertEqual(doc["files"], 5)
            self.assertEqual(doc["missing"], [[3, 4]])
            self.assertEqual(doc["interpolated_ranges"], [[5, 6]])
            self.assertEqual(doc["times_s"], take.times.tolist())
            self.assertEqual(json.loads(info)["valid"], 9)
            self.assertEqual([(p["start"], p["stop"]) for p in doc["parts"]],
                             [(0, 2), (2, 3), (4, 6), (6, 8), (8, 10)])
            self.assertTrue(doc["parts"][1]["static"])
            self.assertAlmostEqual(doc["parts"][2]["start_s"], .4)
            self.assertAlmostEqual(doc["parts"][-1]["duration_s"], .13)
            for entry in doc["parts"]:
                data = (path / entry["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
                self.assertEqual(data[:4], b"glTF")
                self.assertEqual(len(data), int.from_bytes(data[8:12], "little"))
                gltf = json.loads(data[20:20+int.from_bytes(data[12:16], "little")])
                self.assertEqual("animations" in gltf, not entry["static"])
                if not entry["static"]:
                    weight = gltf["animations"][0]["samplers"][0]["output"]
                    self.assertEqual("sparse" in gltf["accessors"][weight], weights == "sparse")

    def test_animation_cancellation_never_publishes(self):
        def cancel(done, total, msg):
            if done >= 4:
                raise InterruptedError
        with patch.object(host, "progress", return_value=cancel):
            with self.assertRaises(InterruptedError):
                nodes.GNMSaveAnimatedGLB.run(AssetFixture(), sample(), part_frames=2, gaps="split")
            self.assertFalse(list(host.output_root().iterdir()))
            with self.assertRaises(InterruptedError):
                nodes.GNMSaveLive2D.run(synthetic_curves(451))
            self.assertFalse(list(host.output_root().iterdir()))

    def test_live2d_parameters_disabled_and_corrected_clock(self):
        curves = synthetic_curves(451)
        profile = {"ParamEyeBallX": {"enabled": False}, "ParamMouthOpenY": {"id": "Mouth", "gain": .5}}
        folder, info = nodes.GNMSaveLive2D.run(curves, mapping=json.dumps({"live2d": profile}))
        path = self.root / "output" / folder
        doc = json.loads((path / "manifest.json").read_text("utf8"))
        self.assertEqual(doc["clock"]["segments"], 2)
        sync = doc["clock"]["sync"]
        index = json.loads((path / sync["index"]).read_text("utf8"))
        self.assertEqual(index["source_first_frame_1based"], 22)
        self.assertEqual(index["frames"], 451)
        self.assertEqual(index["segments"][-1]["last_frame_1based"], 451)
        self.assertEqual(sync["segments"], len(index["segments"]))
        for segment in index["segments"]:
            part = json.loads((path / sync["folder"] / segment["file"]).read_text("utf8"))
            self.assertEqual(part["Meta"]["CurveCount"], 10)
            self.assertAlmostEqual(part["Meta"]["Duration"], segment["duration_s"], places=5)
        self.assertEqual(json.loads(info)["channels"], 10)
        outputs = json.loads((path / doc["file"]).read_text("utf8"))
        channels = {row["Id"]: row["Segments"] for row in outputs["Curves"]}
        self.assertEqual(len(channels), 10)
        self.assertNotIn("ParamEyeBallX", channels)
        self.assertAlmostEqual(channels["Mouth"][1], .1)
        with (path / doc["clock"]["file"]).open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(int(rows[0]["frame_1based"]), 22)
        self.assertEqual(int(rows[-2]["frame_1based"]), 472)
        self.assertAlmostEqual(float(rows[-1]["elapsed_s"]), 15.01)
        self.assertEqual(len(list((path / "performance_segments").glob("*.clock.csv"))), 2)

    def test_bad_profiles_and_missing_samples(self):
        curves = synthetic_curves()
        for text in ('[]', '{', '{"ParamAngleX":{},"ParamAngleX":{}}',
                     '{"ParamAngleX":{"gain":NaN}}', '{"ParamAngleY":{"id":"ParamAngleX"}}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                nodes.GNMSaveLive2D.run(curves, mapping=text)
        curves["valid"][3] = False
        with self.assertRaisesRegex(ValueError, "无效"):
            nodes.GNMSaveLive2D.run(curves)
        self.assertFalse(list(host.output_root().iterdir()))

    def test_private_take_alias_and_input_path_checks(self):
        with self.assertRaisesRegex(FileNotFoundError, "示例 07"):
            host.take_file("output/GNM", "@animation")
        path, = nodes.GNMSaveTake.run(prefix="animation_source", params=sample())
        nodes.GNMSaveTake.run(prefix="role", params=sample().slice(0, 1))
        self.assertEqual(host.take_file("output/GNM", "@animation").parent, self.root / "output" / path)
        params, info = nodes.GNMLoadTake.run(file="@animation", start=1, stop=8)
        self.assertEqual(params.first_frame, 18)
        self.assertEqual(json.loads(info)["source_binding"], "sample")
        for source, name in (("other", "sample.npz"), ("input", "/foo.npz"),
                             ("input", "bad. /foo.npz"), ("input", "aux.npz"), ("input", "x\0.npz")):
            with self.subTest(source=source, name=name), self.assertRaises(ValueError):
                host.take_file(source, name)

    def test_same_clock_does_not_make_edited_and_unedited_curves_interchangeable(self):
        import copy
        params = sample()
        data = {key: getattr(params, key).tolist() for key in
                ("valid", "times", "shots", "rotations", "translation", "interpolated")}
        data.update(fps=params.fps, names=["blink"], values=[[0.]] * len(params),
                    source_last_duration_seconds=.03)
        mapper = types.SimpleNamespace(curves=lambda *args, **kwargs: data)
        session = types.SimpleNamespace(engine=lambda scope: contextlib.nullcontext(mapper))
        curves, text, _ = nodes.GNMExpressionCurves.run(session, params)
        self.assertEqual(json.loads(text), curves)
        for key in ("expression", "rotations", "translation"):
            other = copy.deepcopy(params)
            getattr(other, key).flat[0] += .25
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "不一致"):
                nodes.GNMSaveTake.run("wrong", "json", other, curves)
        with self.assertRaisesRegex(ValueError, "末帧"):
            nodes.GNMSaveTake.run("wrong", "json", params, dict(curves, source_last_duration_seconds=.09))
        self.assertFalse(list(host.output_root().glob("wrong_*")))
        folder, = nodes.GNMSaveTake.run("paired", "json", copy.deepcopy(params), curves)
        path = self.root / "output" / folder
        self.assertEqual(json.loads((path / "curves.json").read_text("utf8")), curves)
        self.assertTrue((path / "take.npz").is_file())

    def test_model_digest_cancellation_does_not_cache_partial_result(self):
        path = self.root / "partial"
        path.write_bytes(b"sample" * (1024 * 1024))
        sig = assets.signature(path)
        checked = []
        def cancel():
            checked.append(1)
            if len(checked) == 2:
                raise InterruptedError
        with assets.verify_interrupt(cancel), self.assertRaises(InterruptedError):
            assets.digest(sig)
        checked.clear()
        with assets.verify_interrupt(lambda: checked.append(1)):
            self.assertEqual(assets.digest(sig), hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(len(checked), 3)
        self.assertIsNone(assets._digest_check.get())
