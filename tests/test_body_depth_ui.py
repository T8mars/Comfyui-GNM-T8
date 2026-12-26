"""Depth and visibility regressions, including a real saved take and animated GLB."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from desktop import body_depth as depth, body_motion as editor, components
from desktop.body_stage import MOVIE, Stage
from gnmstudio import body

if __package__:
    from .test_body_motion import ASSETS, MODEL, mock_motion, read_glb
else:
    from test_body_motion import ASSETS, MODEL, mock_motion, read_glb


def take(n=12):
    m = mock_motion(n)
    m.meta = dict(depth_mode="auto", focal_px=1200., effective_focal_px=1200.)
    m.joint_source = np.zeros((n, 33), "u1")
    m.depth_confidence = np.zeros(n, "f")
    m.points[..., 2] = .9
    m.shots[n//2:] = 1
    m.depth_base = np.zeros(n, "f")
    return m


class DepthLogic(unittest.TestCase):
    def test_lens(self):
        self.assertEqual(depth.lens_value(" 800.32 "), 800.32)
        self.assertIsNone(depth.lens_value("  "))
        for bad in ("-2", "0", "nan", "inf", "1e999", "-inf", "123mm", "1.01e7"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "焦距"):
                depth.lens_value(bad)

    def test_static_and_legacy_do_not_flag_absent_depth(self):
        m = take()
        self.assertFalse(depth.weak_frames(m).any())
        m.depth_confidence[0:5] = .9
        m.joint_source[9, 15] = 1
        m.joint_source[10, 25] = 2
        self.assertEqual(np.flatnonzero(depth.weak_frames(m)).tolist(), [5, 9, 10])
        m.meta = {}
        m.depth_confidence = m.joint_source = None
        self.assertFalse(depth.weak_frames(m).any())

    def test_time_mapping_and_dense_cuts(self):
        t = np.array([.1, .15, .19, .9, 1.1])
        for x, y in ((-.5, 0), (.1, 2), (.6, 3), (1.4, 4)):
            self.assertEqual(depth.closest(t, x), y)
        self.assertEqual(depth.closest(t[:1], .9), 0)
        m = take(20000)
        m.shots = np.arange(len(m), dtype="i")
        m.joint_source[65, 15] = 2
        m.joint_source[68, 28] = 3
        m.translation[33, 2] = -.5
        m.translation[34, 2] = .7
        pixels, status, cuts, first, last, join, low, high = depth.overview(m, 300)
        self.assertEqual(pixels[-1], 299)
        self.assertEqual(status[pixels[68]], 3)
        self.assertLessEqual(len(cuts), 300)
        self.assertEqual(len(first), len(last))
        self.assertFalse(join.any())
        self.assertLess(low, -.5)
        self.assertGreater(high, .7)


@unittest.skipUnless(ASSETS and MODEL.is_file(), "Optional body files unavailable")
class DepthEditor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gnmstudio._google.shape.gnm_numpy import GNM
        cls.model = GNM.from_custom_file(str(MODEL))

    def setUp(self):
        # Previous Tk windows may own cycles of Python callbacks and Tcl variables.
        import gc
        gc.collect()
        try:
            self.root = root = editor.tk.Tk()
        except editor.tk.TclError as exc:
            if "display" in str(exc).lower():
                self.skipTest(str(exc))
            raise
        root.withdraw()
        self.addCleanup(root.destroy)
        components.configure(root)
        self.errors = []
        root.report_callback_exception = lambda *args: self.errors.append(args[1])
        self.parent = SimpleNamespace(win=root, model=self.model, pose=body.Pose.neutral(self.model),
                                      texture=None, commit_input=lambda: None)
        self.win = editor.MotionEditor(self.parent)
        self.win.win.withdraw()
        self.addCleanup(self.win.close, force=True)
        self.wait()

    def wait(self):
        end = time.monotonic() + 45
        w = self.win
        while time.monotonic() < end:
            self.root.update()
            if self.errors:
                raise self.errors[-1]
            if not (w.operation or w.render_job or w.pending or w.playing):
                return
            time.sleep(.01)
        self.fail("Motion editor timeout")

    def test_real_camera_settings_controls_legacy_and_validation(self):
        w = self.win
        w._set_path(MOVIE)
        w.focal.set("NaN")
        w.analyze_button.invoke()
        self.assertIsNone(w.operation)
        self.assertIn("焦距", w.status.get())
        w.focal.set("1400")
        w.end_at.set("12")
        w.analyze_button.invoke()
        self.wait()
        self.assertIsNotNone(w.motion, w.status.get())
        self.assertEqual(w.motion.meta["depth_mode"], "auto")
        self.assertEqual(w.motion.meta["focal_px"], 1400.)
        self.assertGreater(len(w.motion.meta["source_content_sha256"]), 60)
        self.assertEqual(w.motion.joint_source.shape, (12, 33))
        w.depth_button.invoke()
        self.wait()
        self.assertIsNotNone(w.inspector.chart)
        previous = w.inspector
        w.depth_box.current(1)
        w._depth_controls()
        self.assertEqual(w.focal_entry["state"], "disabled")
        w.focal.set("bad")
        with patch.object(editor.messagebox, "askokcancel", return_value=True):
            w.analyze()
            self.assertEqual(previous.put["state"], "disabled")
            self.wait()
        self.assertIsNone(w.inspector)
        self.assertEqual(w.motion.meta["depth_mode"], "fixed")
        self.assertIsNone(w.motion.meta["focal_px"])
        legacy = mock_motion(2)
        w._accept(Stage(self.model, self.parent.pose, None, legacy), saved=True)
        w.show_depth()
        self.wait()
        self.assertIn("未记录", w.inspector.cells[11][0]["text"])
        w.inspector.close()
        self.assertIsNone(w.inspector)
        w.show_depth()
        self.wait()
        w.close(force=True)
        self.assertIsNone(w.inspector)
        self.assertFalse(self.errors)

    def test_exercises_cancel_recovery_and_source_labels(self):
        w = self.win
        w.focal.set("invalid")
        w.exercise.set("变焦与后退")
        w.example_button.invoke()
        self.wait()
        self.assertIsNotNone(w.motion, w.status.get())
        self.assertEqual(len(w.motion), 72)
        self.assertIsNotNone(w.motion.camera_motion)
        self.assertLess(w.motion.translation[-1, 2], -.25)
        self.assertAlmostEqual(w.motion.camera_motion[-1, 0], 1.18, delta=.002)
        self.assertEqual(w.focal.get(), "")
        w.show_depth()
        w.seek(70)
        self.wait()
        self.assertIn("相机已补偿", w.inspector.signal["text"])
        self.assertIn("平移", w.inspector.camera_text())
        old = (w.path, w.clip.get(), w.inspector, w.motion, w.frame)
        w.exercise.set("局部遮挡")
        w.focal.set("1250")
        with patch.object(editor.messagebox, "askokcancel", return_value=False):
            w.example()
        self.assertEqual((w.path, w.clip.get(), w.inspector, w.motion, w.frame), old)
        self.assertEqual(w.focal.get(), "1250")
        with patch.object(editor.messagebox, "askokcancel", return_value=True):
            w.example_button.invoke()
            w.cancel()
            self.wait()
        self.assertEqual((w.path, w.clip.get(), w.inspector, w.motion, w.frame), old)
        with patch.object(editor.messagebox, "askokcancel", return_value=True):
            w.example_button.invoke()
            self.wait()
        self.assertEqual(len(w.motion), 96)
        self.assertIsNone(w.inspector)
        self.assertTrue(w.motion.valid.all())
        w.depth_button.invoke()
        self.wait()
        w.inspector.jump.invoke()
        self.assertEqual(w.frame, 12)
        self.assertIn("补间", w.inspector.cells[25][0]["text"])
        w.seek(52)
        self.assertIn("补间", w.inspector.cells[15][0]["text"])
        w.seek(58)
        self.assertIn("观测", w.inspector.cells[15][0]["text"])
        self.assertFalse(self.errors)

    def test_measured_and_assumed_zoom_have_separate_labels(self):
        w = self.win
        m = take()
        m.meta["focal_px"] = None
        m.stance_zoom = m.shots == 0
        m.camera_motion = np.zeros((len(m), 3), "f")
        m.camera_motion[:, 0] = np.linspace(1., 1.16, len(m))
        w._accept(Stage(self.model, self.parent.pose, None, m.validate()), saved=True)
        w.depth_button.invoke()
        self.wait()
        view = w.inspector
        self.assertIn("原地假设", w.badge.get())
        self.assertIn("稳脚假设", view.signal["text"])
        self.assertIn("纯色背景", view.note["text"])
        self.assertIn("滑行", view.camera_text())
        w.seek(len(m)-1)
        self.wait()
        self.assertNotIn("原地假设", w.badge.get())
        self.assertIn("已按背景校正", view.camera_text())
        self.assertIn("相机已补偿", view.signal["text"])
        self.assertFalse(self.errors)

    def test_multi_shot_undo_and_glb(self):
        w = self.win
        m = take()
        m.times[2] += .023
        m.joint_source[4, 16] = 2
        w._accept(Stage(self.model, self.parent.pose, None, m), saved=True)
        w.depth_button.invoke()
        self.wait()
        view = w.inspector
        view.jump.invoke()
        self.assertEqual(w.frame, 4)
        self.assertIn("保持", view.cells[16][0]["text"])
        self.assertEqual(view.remove["state"], "disabled")
        view.side.invoke()
        self.assertEqual(w.yaw, 90.)
        view.offset.set("nan")
        view.put.invoke()
        self.assertIn("厘米", view.note["text"])
        self.assertFalse(w.history)
        self.assertFalse(w.changed)
        view.offset.set("25")
        view.put.invoke()
        self.assertEqual(m.depth_keys, {4: .25})
        self.assertAlmostEqual(m.translation[2, 2], .25 * m.times[2] / m.times[4], places=6)
        np.testing.assert_array_equal(m.translation[5:, 2], 0)
        self.parent.pose.degrees[3, 1] = 18
        with patch.object(editor.messagebox, "askokcancel", return_value=True):
            w.apply()
        self.assertTrue(m.edited[4])
        w.seek(8)
        view.offset.set("-20")
        view.put.invoke()
        self.assertEqual(len(w.history), 3)
        view.undo.invoke()
        self.assertEqual(m.depth_keys, {4: .25})
        view.undo.invoke()
        self.assertFalse(m.edited[4])
        view.undo.invoke()
        self.assertEqual(m.depth_keys, {})
        np.testing.assert_array_equal(m.translation[:, 2], 0)
        for _ in range(3):
            view.redo.invoke()
        self.assertEqual(m.depth_keys, {4: .25, 8: -.20})
        self.assertTrue(m.edited[4])
        self.assertEqual(w.frame, 8)
        with patch.object(depth.messagebox, "askokcancel", return_value=True):
            view.clear.invoke()
        self.assertEqual(m.depth_keys, {4: .25})
        view.undo.invoke()
        view.remove.invoke()
        self.assertTrue(m.edited[4])
        view.undo.invoke()
        self.wait()
        with TemporaryDirectory() as tmp:
            path, exported = Path(tmp)/"深度.npz", Path(tmp)/"检查.glb"
            w.trim(1, 10)
            with patch.object(editor.filedialog, "asksaveasfilename", side_effect=[str(path), str(exported)]):
                w.save()
                view.remove_pin()
                self.assertEqual(len(m.depth_keys), 2)
                self.wait()
                self.assertFalse(w.changed)
                w.export()
                self.wait()
                self.assertTrue(exported.is_file(), w.status.get())
            doc, read = read_glb(exported)
            a, = doc["animations"]
            target = next(c for c in a["channels"] if c["target"]["path"] == "translation")
            z = read(a["samplers"][target["sampler"]]["output"])[:-1, 2]
            np.testing.assert_allclose(z-z[0], m.translation[1:11, 2]-m.translation[1, 2], atol=1.e-6)
            with patch.object(editor.filedialog, "askopenfilename", return_value=str(path)):
                w.load()
                self.wait()
            self.assertIsNone(w.inspector)
            self.assertFalse(w.history)
            self.assertEqual(float(w.focal.get()), 1200.)
            self.assertEqual(w.motion.depth_keys, m.depth_keys)
            np.testing.assert_array_equal(w.motion.joint_source, m.joint_source)
            np.testing.assert_array_equal(w.motion.translation, m.translation)
