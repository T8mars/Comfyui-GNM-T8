"""Offline Body motion and GLB regression tests. Never fetch any checkpoint."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np
from scipy.spatial.transform import Rotation

from desktop import body_capture
from desktop.body_stage import EXAMPLES, MOVIE, Stage, stamp
from gnmstudio import body, body_glb, body_ik
from gnmstudio.body_motion import Motion, StageCache


ROOT = Path(__file__).resolve().parents[1]
MODEL = Path(os.environ.get("GNM_UI_MODELS", ROOT/"models")) / "v4_0/shape/gnm_body.npz"
ASSETS = MOVIE.is_file() and all((body_capture.BUNDLED / f).exists() for f in body_capture.MODELS)


def mock_motion(n=12):
    return Motion(np.zeros((n, 64, 3), "f"), np.zeros(352, "f"), np.zeros(383, "f"),
                  np.zeros((n, 3), "f"), np.arange(n) / 24., np.zeros(n, "i"),
                  np.ones(n, bool), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool),
                  np.ones(n, "f"), np.zeros((n, 33, 3), "f"), 1280, 720, 0, 2, 24., 1/24)


def read_glb(path):
    raw = path.read_bytes()
    magic, version, size, n, kind = struct.unpack_from("<4sIII4s", raw)
    assert (magic, version, size, kind) == (b"glTF", 2, len(raw), b"JSON")
    data = json.loads(raw[20:20+n])
    length, tag = struct.unpack_from("<I4s", raw, 20+n)
    assert tag == b"BIN\0" and 28 + n + length == len(raw)

    def read(index):
        acc = data["accessors"][index]
        view = data["bufferViews"][acc["bufferView"]]
        offset = 28 + n + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dtype = {5126: "<f4", 5121: "u1", 5125: "<u4"}[acc["componentType"]]
        return np.frombuffer(raw, dtype, view["byteLength"] // np.dtype(dtype).itemsize,
                             offset=offset).reshape(acc["count"], -1)
    return data, read


class FormatTests(unittest.TestCase):
    def test_roundtrip_segment_preserves_source_and_duration(self):
        take = mock_motion()
        take.times[3:] += .01
        take.times[7:] += .1
        take.shots[1:] += 1
        take.shots[4:] += 1
        take.offset = 7
        with tempfile.TemporaryDirectory() as temp:
            file = take.save(Path(temp) / "动作文件.npz")
            with np.load(file, allow_pickle=False) as z:
                self.assertTrue(all(z[key].dtype.kind in "ifb" for key in z.files))
            loaded = Motion.load(file)
            for k, v in vars(take).items():
                np.testing.assert_array_equal(v, getattr(loaded, k))
            clip = loaded.segment(2, 6)
            self.assertEqual(clip.offset, 9)
            np.testing.assert_array_equal(clip.shots, [0, 0, 1, 1, 1])
            self.assertAlmostEqual(clip.duration, take.times[7] - take.times[2])
            copied = clip.pose(0)
            copied.degrees[4, 1] = 5
            self.assertEqual(loaded.degrees[2, 4, 1], 0)

    def test_reject_unreadable_wrong_shape_dtype_version_and_timing(self):
        with tempfile.TemporaryDirectory() as temp:
            path = mock_motion().save(Path(temp) / "take.npz")
            with np.load(path, allow_pickle=False) as z:
                data = dict(z)
            path.write_bytes(path.read_bytes()[:-20])
            with self.assertRaises(ValueError):
                Motion.load(path)
            for key, value in [
                ("body_v4", np.array([2, 12, 1280, 720, 0, 0], "i")),
                ("body_v4", np.array([1, 200001, 1280, 720, 0, 0], "i")),
                ("expression", np.full(383, None, dtype=object)),
                ("degrees", np.zeros((12, 64, 2), "f")),
                ("degrees", np.asfortranarray(data["degrees"])),
                ("points", np.full((12, 33, 3), np.inf, "f")),
                ("shots", np.arange(12, dtype="i") * 2),
                ("times", np.zeros(12)),
                ("clock", np.array([float("nan"), 1.])),
                ("confidence", np.zeros(12, "f")),
                ("filled", np.ones(12, bool)),
                ("extra", np.arange(3)),
            ]:
                with self.subTest(key=key):
                    np.savez_compressed(path, **{**data, key: value})
                    with self.assertRaises(ValueError):
                        Motion.load(path)

    def test_cancel_keeps_previous_and_invalid_selections_rejected(self):
        take = mock_motion()
        take.valid[0] = False
        take.confidence[0] = 0
        for a, b in [(-1, 1), (4, 3), (0, 0), (11, 12)]:
            with self.assertRaises(ValueError):
                take.segment(a, b)
        take.edited[0] = True
        self.assertTrue(take.segment(0, 0).edited[0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "keep.npz"
            path.write_bytes(b"prior")
            def cancel(i, n, label):
                if i > 2:
                    raise InterruptedError
            with self.assertRaises(InterruptedError):
                take.save(path, cancel)
            self.assertEqual(path.read_bytes(), b"prior")
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_missing_and_corrupted_pose_components(self):
        with tempfile.TemporaryDirectory() as temp:
            for name, (size, _) in body_capture.MODELS.items():
                with self.assertRaisesRegex(ValueError, "缺少"):
                    body_capture.weights(temp, name)
                with (Path(temp) / name).open("wb") as f:
                    f.truncate(size)
                with self.assertRaisesRegex(ValueError, "校验"):
                    body_capture.weights(temp, name)

    def test_rotvec_gap_uses_short_arc_and_respects_cuts(self):
        take = mock_motion(22)
        take.valid[:] = False
        take.valid[[1, 3, 6, 19]] = True
        take.degrees[[1, 3], 0, 1] = [170., -170.]
        take.translation[[1, 3, 6, 19], 0] = [0., 4., 7., 12.]
        take.times[2] -= 1 / 48
        for start, end in ((0, 5), (5, 22)):
            body_ik._fill(take.degrees, take.translation, take.valid, take.times, take.filled,
                          start, end, take.fps)
        self.assertAlmostEqual(take.degrees[2, 0, 1], 175., places=4)
        self.assertAlmostEqual(take.translation[2, 0], 1., places=4)
        np.testing.assert_array_equal(np.flatnonzero(take.filled), [2])
        np.testing.assert_array_equal(take.translation[[4, 5, 10, 20], 0], [4, 7, 7, 12])


@unittest.skipUnless(MODEL.is_file(), "Optional Body model unavailable")
class RigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gnmstudio._google.shape.gnm_numpy import GNM
        cls.model = GNM.from_custom_file(str(MODEL))
        cls.base = body.Pose.neutral(cls.model)

    def test_skinning_is_numeric_match_with_shape_and_chunk_boundary(self):
        take = mock_motion(516)
        rig = self.model
        take.times = np.arange(len(take)) * 1001 / 30000
        take.last_duration = 1001 / 30000
        take.fps = 30000 / 1001
        take.shots[375:] = 1
        take.shape[0] = .95
        take.shape[rig.identity_names.index("skel_left_knee")] = 1.6
        take.expression[1] = .05
        take.translation[:, 0] = np.linspace(-.3, .2, len(take))
        rng = np.random.default_rng(74)
        take.degrees[:] = rng.uniform(-25, 25, take.degrees.shape)
        take.degrees[511:513, 0, 1] = [-179, 179]
        with tempfile.TemporaryDirectory() as temp:
            path = body_glb.export(Path(temp) / "骨架.glb", rig, take)
            doc, read = read_glb(path)
            anim, = doc["animations"]
            self.assertEqual(len(anim["channels"]), 93)
            self.assertTrue(all(s["interpolation"] == "STEP" for s in anim["samplers"]))
            ticks = read(anim["samplers"][0]["input"]).ravel()
            self.assertEqual(len(ticks), len(take) + 1)
            self.assertTrue(np.all(np.diff(ticks) > 0))
            self.assertTrue(np.all(ticks[:-1].astype(float) <= take.times))
            self.assertAlmostEqual(ticks[-1], take.duration, places=4)
            skin, = doc["skins"]
            keys = skin["joints"]
            self.assertEqual(len(keys), 88)
            rest = read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).swapaxes(1, 2)
            attrs = doc["meshes"][0]["primitives"][0]["attributes"]
            xyz = read(attrs["POSITION"])
            ids = np.column_stack([read(attrs[f"JOINTS_{i}"]) for i in range(2)])
            weights = np.column_stack([read(attrs[f"WEIGHTS_{i}"]) for i in range(2)])
            np.testing.assert_allclose(weights.sum(1), 1., atol=1e-6)
            self.assertTrue(np.any(weights[:, 4:] > 0))
            parents = {child: k for k in keys for child in doc["nodes"][k].get("children", [])}
            channels = {}
            for channel in anim["channels"]:
                target = channel["target"]
                values = read(anim["samplers"][channel["sampler"]]["output"])
                np.testing.assert_array_equal(values[-1], values[-2])
                if target["path"] == "rotation":
                    self.assertTrue(np.all(np.sum(values[:-1]*values[1:], axis=1) >= -1e-6))
                channels[target["node"], target["path"]] = values
            for frame in [0, 374, 375, 511, 512, 515]:
                world = {}
                for key in keys:
                    local = np.eye(4)
                    local[:3, :3] = Rotation.from_quat(channels[key, "rotation"][frame]).as_matrix()
                    local[:3, 3] = (channels[key, "translation"][frame] if (key, "translation") in channels
                                    else doc["nodes"][key]["translation"])
                    world[key] = world[parents[key]] @ local if key in parents else local
                xform = np.stack([world[k] for k in keys]) @ rest
                skinning = np.einsum("ij,ijab->iab", weights, xform[ids, :3])
                expected = body.geometry(rig, take.pose(frame))[0] + take.translation[frame]
                actual = np.einsum("iab,ib->ia", skinning[:, :, :3], xyz) + skinning[:, :, 3]
                np.testing.assert_allclose(actual, expected, atol=3e-6)

    def test_preview_cache_and_cancel_after_animation_write(self):
        take = mock_motion()
        pose = take.pose(0)
        pose.shape[10] = .3
        pose.degrees[4, 1] = -16
        stage = StageCache(self.model, pose)
        computed = stage.evaluate(self.model, pose)
        self.assertIs(computed, stage.evaluate(self.model, pose))
        for value, expected in zip(computed, body.geometry(self.model, pose)):
            np.testing.assert_allclose(value, expected, atol=1e-6)
        with self.assertRaises(ValueError):
            stage.evaluate(self.model, self.base)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "keep.glb"
            output.write_bytes(b"previous")
            def stop(i, n, label):
                if i == n:
                    raise InterruptedError
            with self.assertRaises(InterruptedError):
                body_glb.export(output, self.model, take, progress=stop)
            self.assertEqual(output.read_bytes(), b"previous")
            self.assertEqual(list(output.parent.iterdir()), [output])

    @unittest.skipUnless(ASSETS, "Optional motion components unavailable")
    def test_solve_rejects_moving_foot_and_preserves_fingers(self):
        from desktop.workflow import Media
        source = Media([MOVIE])
        try:
            observation = body_capture.Tracker()(source[5])[0]
        finally:
            source.close()
        self.assertIsNotNone(observation)
        n = 30
        points = np.repeat(np.column_stack((observation.points, observation.confidence))[None], n, axis=0)
        world = np.repeat(observation.world[None], n, axis=0)
        success = np.full(n, observation.score, dtype="f")
        shots = np.zeros(n, "i")
        base = self.base.copy()
        finger = self.model.joint_names.index("left_hand_index_1")
        base.degrees[finger, 2] = 38
        base.shape[0] = .4
        base.expression[1] = .01

        def solve():
            return body_ik.solve(self.model, base, world, points, success, shots, np.arange(n)/24,
                                 width=576, height=768, fps=24., last_duration=1/24)
        fixed = solve()
        self.assertTrue(fixed.locked.all())
        np.testing.assert_allclose(fixed.degrees[:, finger, 2], 38., atol=1e-5)
        np.testing.assert_array_equal(fixed.shape, base.shape)
        np.testing.assert_array_equal(fixed.expression, base.expression)
        points[:, (27, 29, 31), 0] += np.linspace(0, 140, n)[:, None]
        self.assertFalse(solve().locked.any())
        success[[1, 3, 6]] = 0
        shots[3:] = 1
        shots[4:] = 2
        repaired = solve()
        np.testing.assert_array_equal(np.flatnonzero(repaired.filled), [1, 6])
        np.testing.assert_array_equal(repaired.degrees[3], base.degrees)
        success[:] = 0
        with self.assertRaisesRegex(ValueError, "没有检测到"):
            solve()


    def _stationary(self, n=65):
        from desktop.workflow import Media
        source = Media([MOVIE])
        try:
            ob = body_capture.Tracker()(source[5])[0]
        finally:
            source.close()
        self.assertIsNotNone(ob)
        p = np.column_stack((ob.points, ob.confidence))
        return dict(world=np.repeat(ob.world[None], n, axis=0),
                    points=np.repeat(p[None], n, axis=0),
                    confidence=np.full(n, ob.score, "f"), shots=np.zeros(n, "i"),
                    support=np.ones((n, 33), bool), times=np.arange(n)/5.,
                    width=576, height=768, fps=5., last_duration=.2)

    @unittest.skipUnless(ASSETS, "Optional motion components unavailable")
    def test_stationary_contact_bridges_only_bounded_measured_stance(self):
        data = self._stationary()

        def solve(**overrides):
            return body_ik.solve(self.model, self.base, **(data | overrides))

        clean = solve()
        self.assertTrue(clean.locked.all())
        mask = data["support"]
        mask[22:27, 25:] = False
        bridged = solve()
        self.assertTrue(bridged.locked.all())
        np.testing.assert_array_equal(bridged.joint_source[22:27, 25:], 1)
        np.testing.assert_array_equal(bridged.points, data["points"])
        np.testing.assert_allclose(bridged.translation, clean.translation, atol=.0001)
        self.assertFalse(solve(stabilize=False).locked.any())
        # A VFR hole, a missing hip, a cut and an unbounded gap must
        # never be bridged just because both feet were once still.
        clock = data["times"].copy()
        clock[24:] += .2
        self.assertFalse(solve(times=clock).locked.any())
        mask[24, 23] = False
        self.assertFalse(solve().locked.any())
        mask[24, 23] = True
        self.assertFalse(solve(shots=(np.arange(len(mask)) >= 24).astype(int)).locked.any())
        for region in [slice(0, 2), slice(63, 65), slice(20, 26), slice(30, 37)]:
            mask.fill(True)
            mask[region, 27:] = False
            self.assertFalse(solve().locked.any(), region)
        # Partial loss on one side must not conceal a step on the other.
        mask.fill(True)
        mask[28:31, 27::2] = False
        self.assertTrue(solve().locked.all())
        data["points"][29, 28::2, 0] += 110
        data["points"][29, 28::2, 2] = 1.
        self.assertFalse(solve().locked.any())

    @unittest.skipUnless(ASSETS, "Optional motion components unavailable")
    def test_contact_gap_crosses_ik_block_without_losing_the_anchor(self):
        data = self._stationary(530)
        data["times"][511:] += .03
        data["support"][510:514, 25:] = False
        data["support"][15:18, 31] = False
        m = body_ik.solve(self.model, self.base, **data)
        self.assertTrue(m.locked.all())
        np.testing.assert_allclose(m.translation, np.broadcast_to(m.translation[0], m.translation.shape),
                                   atol=.0001)
        np.testing.assert_array_equal(m.joint_source[510:514, 25:], 1)
        np.testing.assert_array_equal(m.joint_source[15:18, 25:31], 0)
        np.testing.assert_array_equal(m.joint_source[15:18, 31], 1)
        # Retain exactly the same observations, time intervals and halo,
        # then move the gap into the middle of a block. Missing joints can
        # affect the initial scale fit, even for a perfectly still person.
        data["times"] = np.arange(530)/5.
        data["times"][211:] += .03
        data["support"][510:514, 25:] = True
        data["support"][210:214, 25:] = False
        reference = body_ik.solve(self.model, self.base, **data)
        np.testing.assert_allclose(m.degrees[505:519], reference.degrees[205:219], atol=.001)
        np.testing.assert_allclose(m.translation[505:519], reference.translation[205:219], atol=1.e-6)

    @unittest.skipUnless(ASSETS, "Optional motion components unavailable")
    def test_partial_contact_cannot_introduce_distant_knee_jumps(self):
        from desktop.workflow import Media
        source = Media([MOVIE])
        try:
            tracker = body_capture.Tracker(body_capture.BUNDLED)
            n = source.total
            self.assertEqual(n, 96)
            points = np.zeros((n, 33, 3), "f")
            world = np.zeros_like(points)
            confidence = np.zeros(n, "f")
            for i in range(n):
                observed, cut = tracker(source[i])
                self.assertIsNotNone(observed)
                self.assertFalse(i and cut)
                points[i, :, :2] = observed.points
                points[i, :, 2] = observed.confidence
                world[i] = observed.world
                confidence[i] = observed.score
            width, height = source.size
        finally:
            source.close()
        bind = self.model.joint_positions_bind_pose(body.identity_coefficients(self.model, self.base))
        legs = [[self.model.joint_names.index(side+"_"+part) for part in ("leg", "knee", "foot")]
                for side in ("left", "right")]

        def solve(fps, first, count):
            support = np.ones((n, 33), bool)
            support[first:first+count, 25:] = False
            m = body_ik.solve(self.model, self.base, world, points, confidence, np.zeros(n, "i"),
                              np.arange(n)/fps, fps=fps, last_duration=1./fps,
                              width=width, height=height, support=support)
            self.assertTrue(m.locked.all())
            xyz = body_ik._leg_positions(self.model, bind, legs, m.degrees)
            return xyz + m.translation[:, None, None]

        for fps in (5., 24.):
            clean = solve(fps, 0, 0)
            for first in (5, 20, 87):
                recovered = solve(fps, first, 5)
                away = (np.arange(n) < first-8) | (np.arange(n) >= first+13)
                delta = np.linalg.norm(recovered[away]-clean[away], axis=-1)
                self.assertLess(delta.max(), .005)
                stride = np.linalg.norm(np.diff(recovered, axis=0), axis=-1)
                self.assertLess(stride.max(), .020)
                self.assertLess(np.ptp(recovered[:, :, 2], axis=0).max(), 1.e-5)

    @unittest.skipUnless(ASSETS, "Optional motion components unavailable")
    def test_vfr_real_decoder_lost_original_and_cancel(self):
        import shutil
        pts = [0, 1, 3, 4, 7, 8, 10, 11, 13, 16, 17, 18]
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "原片 可变帧率.mp4"
            with av.open(str(MOVIE)) as src, av.open(str(file), "w") as dest:
                stream = dest.add_stream("libx264", rate=24)
                stream.codec_context.width, stream.codec_context.height = 576, 768
                stream.codec_context.pix_fmt = "yuv420p"
                stream.codec_context.options = {"preset": "ultrafast", "crf": "18"}
                for t, rgb in zip(pts, src.decode(video=0)):
                    frame = av.VideoFrame.from_ndarray(rgb.to_ndarray(format="rgb24"), format="rgb24")
                    frame.pts = t
                    for packet in stream.encode(frame):
                        dest.mux(packet)
                for packet in stream.encode():
                    dest.mux(packet)
            with self.assertRaises(ValueError):
                body_capture.analyze(file, self.model, self.base, first=19)
            take = body_capture.analyze(file, self.model, self.base, first=1, last=9)
            self.assertEqual(take.offset, 1)
            self.assertEqual(len(take.source_hint), 64)
            self.assertTrue(take.valid.all())
            np.testing.assert_allclose(take.times, np.array(pts[1:10]) / 24., atol=1e-7)
            self.assertAlmostEqual(take.duration, (pts[10] - pts[1])/24.)
            session = Stage(self.model, self.base, None, take, (file, stamp(file)))
            try:
                self.assertEqual(session.original(4).shape, (768, 576, 3))
                self.assertEqual(session.original(1).shape, (768, 576, 3))
                session.close()
                shutil.copyfile(MOVIE, file)
                rgb, split, label = session.render(4, 640, 320, 0, 0, 1., "material", True, True, False)
                self.assertTrue(session.offline)
                self.assertIn("仅显示观测点", label)
                self.assertGreater(np.count_nonzero(rgb[:, :split-2, 0] > 200), 10)
                self.assertGreater(np.count_nonzero(rgb[:, split+2:, 0] > 100), 100)
                with self.assertRaisesRegex(ValueError, "原片标识不同"):
                    session.relink(file)
            finally:
                session.close()
            def cancel(i, n, label):
                if i == 3 and label == "正在跟踪身体":
                    raise InterruptedError("cancelled")
            with self.assertRaises(InterruptedError):
                body_capture.analyze(file, self.model, self.base, progress=cancel)
            file.rename(file.with_name("released.mp4"))

    @unittest.skipUnless(ASSETS, "Optional motion components unavailable")
    def test_blank_and_cut_restart(self):
        from desktop.workflow import Media
        tracker = body_capture.Tracker()
        with self.assertRaises(ValueError):
            tracker(np.zeros((4, 4), "f"))
        src = Media([MOVIE])
        try:
            first = src[0]
        finally:
            src.close()
        self.assertIsNotNone(tracker(first)[0])
        lost, cut = tracker(np.zeros_like(first))
        self.assertTrue(cut)
        self.assertIsNone(lost)
        self.assertIsNone(tracker.region)
        found, cut = tracker(first)
        self.assertTrue(cut)
        self.assertIsNotNone(found)

    @unittest.skipUnless(ASSETS, "Optional motion components unavailable")
    def test_real_editor_transfer_history_export_cancel_and_recovery(self):
        try:
            import tkinter as tk
        except ImportError as exc:
            self.skipTest(f"Tk unavailable {exc}")
        from desktop import components, body as ui, body_motion as editor
        # Collect the previous Tcl interpreter on this thread before creating a new one.
        import gc
        gc.collect()
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            if "display" in str(exc).lower():
                self.skipTest(f"Display unavailable {exc}")
            raise
        root.withdraw()
        self.addCleanup(root.destroy)
        components.configure(root)
        errors = []
        root.report_callback_exception = lambda *args: errors.append(args[1])
        parent = ui.open_body(root, SimpleNamespace(_get=lambda key: self.model))
        parent.win.withdraw()
        self.addCleanup(parent.close, force=True)
        win = None

        def wait():
            end = time.monotonic() + 45
            while time.monotonic() < end:
                root.update()
                if errors:
                    raise errors[-1]
                if not (parent.busy or parent.dirty or parent.writing or
                        win and (win.operation or win.render_job or win.pending or win.playing)):
                    return
                time.sleep(.01)
            self.fail("Body motion Tk timeout")

        wait()
        parent.motion_button.invoke()
        win = parent.motion_editor
        self.assertIsNotNone(win)
        win.win.withdraw()
        wait()
        with patch.object(editor.filedialog, "askopenfilename", return_value=str(MOVIE)):
            win.choose_button.invoke()
        win.start_at.set("0")
        win.analyze_button.invoke()
        self.assertIn("整数", win.status.get())
        self.assertIsNone(win.operation)
        win.example_button.invoke()
        wait()
        take = win.motion
        self.assertIsNotNone(take, win.status.get())
        self.assertEqual(len(take), 96)
        self.assertTrue(take.valid.all())
        self.assertTrue(win.changed)
        with patch.object(editor.messagebox, "askokcancel", return_value=False):
            self.assertFalse(parent.can_close())
            self.assertFalse(win.close())
        win.trim(17, 24)
        win.speed.set("2×")
        win.play_button.invoke()
        wait()
        self.assertEqual(win.frame, 24)
        initial = take.degrees[24].copy()
        with patch.object(parent.win, "deiconify"), patch.object(parent.win, "lift"):
            win.fetch_button.invoke()
            wait()
        np.testing.assert_array_equal(parent.pose.degrees, initial)
        parent.parameters["X"]._set(52)
        wait()
        with patch.object(editor.messagebox, "askokcancel", return_value=True):
            win.apply_button.invoke()
        self.assertTrue(take.edited[24])
        self.assertFalse(take.locked[24])
        np.testing.assert_array_equal(take.degrees[24], parent.pose.degrees)
        win.undo_button.invoke()
        np.testing.assert_array_equal(take.degrees[24], initial)
        win.redo_button.invoke()
        self.assertTrue(take.edited[24])
        wait()

        with tempfile.TemporaryDirectory() as temp:
            saved = Path(temp) / "动作.npz"
            exported = saved.with_suffix(".glb")
            with patch.object(editor.filedialog, "asksaveasfilename", side_effect=[str(saved), str(exported)]):
                win.save_button.invoke()
                wait()
                self.assertFalse(win.changed)
                win.export_button.invoke()
                wait()
            doc, _ = read_glb(exported)
            anim, = doc["animations"]
            self.assertEqual(anim["extras"]["frames"], 8)
            self.assertEqual(anim["extras"]["offset"], 17)
            self.assertEqual(doc["images"][0]["mimeType"], "image/png")
            self.assertTrue(all(s["interpolation"] == "LINEAR" for s in anim["samplers"]))
            win.analyze_button.invoke()
            self.assertIsNotNone(win.operation)
            win.cancel_button.invoke()
            wait()
            self.assertIn("取消", win.status.get())
            self.assertIs(win.motion, take)
            with patch.object(editor.filedialog, "askopenfilename", side_effect=[str(exported), str(saved)]):
                win.open_button.invoke()
                wait()
                self.assertIs(win.motion, take)
                win.open_button.invoke()
                wait()
            self.assertIsNot(win.motion, take)
            np.testing.assert_array_equal(win.motion.degrees, take.degrees)
            self.assertTrue(win.motion.edited[24])
            self.assertEqual(win.last, 95)
            self.assertFalse(win.changed)
            self.assertIsNone(win.session.source)
            win.trim(11, 18)
            with patch.object(editor.filedialog, "askopenfilename", side_effect=[str(exported), str(MOVIE)]):
                win.relink_button.invoke()
                wait()
                self.assertIn("原片标识不同", win.status.get())
                self.assertIsNone(win.session.source)
                win.relink_button.invoke()
                wait()
            self.assertEqual(win.session.source, (MOVIE, stamp(MOVIE)))
            self.assertEqual((win.first, win.last, win.frame), (11, 18, 18))
            self.assertFalse(win.changed)
        self.assertTrue(win.close())
        self.assertIsNone(parent.motion_editor)

