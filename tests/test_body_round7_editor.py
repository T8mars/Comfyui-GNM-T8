"""Real Tk controllers, real JSON/NPZ/PNG, small stand-ins for inference and rasterization."""
from __future__ import annotations

import gc
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest

if __package__:
    from ._contexts import TestCase
else:
    from _contexts import TestCase
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np
from PIL import Image

from desktop import body as ui, body_motion as animation, components
from gnmstudio import body
from gnmstudio.body_motion import Motion

if __package__:
    from .test_body import fake_model
    from .test_body_motion import mock_motion
else:
    from test_body import fake_model
    from test_body_motion import mock_motion


class _Stage:
    def __init__(self, model, base, texture, motion=None):
        self.motion = motion
        self.texture = texture or body.ColorAtlas(None, np.zeros((16, 32, 3), "uint8"))
        self.cache = SimpleNamespace(stage=lambda motion: None)

    def render(self, frame, width, height, *_):
        return np.zeros((height, width, 3), "uint8"), 0, ""

    def close(self):
        pass


class BodyRevisionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        gc.collect()
        try:
            cls.root = ui.tk.Tk()
        except ui.tk.TclError as exc:
            if "display" in str(exc).lower():
                raise unittest.SkipTest(str(exc)) from exc
            raise
        cls.root.withdraw()
        components.configure(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()
        del cls.root
        gc.collect()

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.errors = []
        self.enterContext(patch.object(self.root, "report_callback_exception",
                                       lambda *args: self.errors.append(args[1])))
        self.enterContext(patch.object(animation, "Stage", _Stage))

        def preview(model, pose, width, height, *args, **kwargs):
            return np.zeros((height, width, 3), "uint8"), np.zeros((64, 2))

        self.enterContext(patch.object(body, "preview", preview))
        self.b = ui.open_body(self.root, SimpleNamespace(_get=lambda key: fake_model()))
        self.b.win.withdraw()
        self.addCleanup(self.b.close, force=True)
        self.wait()

    def wait(self, editor=None):
        b = editor or self.b
        deadline = time.monotonic() + 10.
        while time.monotonic() < deadline:
            self.root.update()
            if self.errors:
                raise self.errors[0]
            m = b.motion_editor
            if not (b.busy or b.dirty or b.writing or (m and (m.operation or m.render_job or m.pending))):
                return
            time.sleep(.01)
        self.fail("Body worker timeout")

    def motion(self, *, saved=True):
        self.b.open_motion()
        m = self.b.motion_editor
        m.win.withdraw()
        self.wait()
        take = mock_motion(12)
        take.degrees[:, 2, 0] = np.arange(12)
        take.locked[4] = True
        m._accept(_Stage(None, None, None, take), saved=saved)
        return m

    def fetch(self, m, frame=4):
        m.seek(frame)
        with patch.object(self.b.win, "deiconify"), patch.object(self.b.win, "lift"):
            m.fetch_button.invoke()

    def test_save_before_reload_same_path_does_not_restore_stale_pose(self):
        b = self.b
        path = self.folder / "姿势.json"
        b.pose.save(path)
        b.sliders["X"].set(31)
        with patch.object(ui.filedialog, "askopenfilename", return_value=str(path)), \
                patch.object(ui.filedialog, "asksaveasfilename", return_value=str(path)), \
                patch.object(ui.messagebox, "askyesnocancel", return_value=True):
            b.load()
        np.testing.assert_array_equal(body.Pose.load(path, b.model).degrees, b.pose.degrees)
        self.assertEqual(b.pose.degrees[1, 0], 31.)
        self.assertTrue(b.can_close())
        b.sliders["X"].set(49)
        self.assertEqual(b.saved_pose.degrees[1, 0], 31.)
        other = self.folder / "另存.json"
        with patch.object(ui.filedialog, "askopenfilename", return_value=str(path)), \
                patch.object(ui.filedialog, "asksaveasfilename", side_effect=["", str(other)]), \
                patch.object(ui.messagebox, "askyesnocancel", return_value=True):
            b.load()
            self.assertEqual(b.pose.degrees[1, 0], 49.)
            b.load()
        self.assertEqual(b.pose.degrees[1, 0], 31.)
        self.assertEqual(body.Pose.load(other, b.model).degrees[1, 0], 49.)

    def test_same_atlas_save_before_reload_and_undo(self):
        b = self.b
        atlas, tile = self.folder / "图集.png", self.folder / "替换.png"
        Image.new("RGB", (32, 16), "black").save(atlas)
        Image.new("RGB", (8, 8), "white").save(tile)
        b.use_texture(body.ColorAtlas.load(atlas))
        b.use_texture(*body.replace_tile(b.texture, 0, tile))
        with patch.object(ui.filedialog, "askopenfilename", return_value=str(atlas)), \
                patch.object(ui.filedialog, "asksaveasfilename", return_value=str(atlas)), \
                patch.object(ui.messagebox, "askyesnocancel", return_value=True):
            b.load_texture()
            self.wait()
        np.testing.assert_array_equal(b.texture.pixels, body.ColorAtlas.load(atlas).pixels)
        self.assertEqual(int(b.texture.pixels.max()), 255)
        self.assertTrue(b.can_close())
        b.undo_tile()
        self.wait()
        self.assertEqual(int(b.texture.pixels.max()), 0)
        self.assertIsNone(b.texture.source)
        with patch.object(ui.messagebox, "askyesnocancel", return_value=None):
            self.assertFalse(b.can_close())

    def test_pending_expression_does_not_mutate_new_pose_or_reset(self):
        b = self.b
        loaded = np.ones(383, "f")
        path = self.folder / "切换.json"
        b.pose.save(path)
        with patch.object(body, "read_expression", return_value=(0, loaded)), \
                patch.object(ui.filedialog, "askopenfilename", return_value=str(path)):
            b.expression()
            b.load()
            self.wait()
            self.assertFalse(b.pose.expression.any())
            b.pose.expression[5] = .1
            b.expression()
            b.reset_expression()
            self.wait()
        self.assertFalse(b.pose.expression.any())
        self.assertIn("忽略", b.status.get())

    def test_fetch_seek_cancel_write_original_or_current_and_undo(self):
        m = self.motion()
        b = self.b
        self.fetch(m)
        b.sliders["X"].set(43)
        m.seek(6)
        original = m.motion.degrees.copy()
        self.assertIn("第 5 帧", m.transfer.get())
        with patch.object(ui.messagebox, "askyesnocancel", side_effect=[None, False, True, False]), \
                patch.object(ui.messagebox, "askokcancel", side_effect=[False, True]):
            m.apply()
            m.apply()
            self.assertEqual(m.frame, 6)
            self.assertFalse(m.changed)
            self.assertFalse(m.history)
            m.apply()
            self.assertEqual(m.frame, 4)
            self.assertEqual(np.flatnonzero(m.motion.edited).tolist(), [4])
            self.assertFalse(m.motion.locked[4])
            self.assertEqual(m.motion.degrees[4, 1, 0], 43.)
            m.undo()
            self.assertFalse(m.changed)
            self.assertTrue(m.motion.locked[4])
            np.testing.assert_array_equal(m.motion.degrees, original)
            m.seek(6)
            m.apply()
            self.assertEqual(np.flatnonzero(m.motion.edited).tolist(), [6])
            self.assertFalse(m.future)

    def test_fetch_undo_and_new_shorter_take_keep_origin_safe(self):
        m = self.motion()
        self.fetch(m, 9)
        self.fetch(m, 4)
        self.b.undo()
        self.assertIn("第 10 帧", m.transfer.get())
        self.b.redo()
        self.assertIn("第 5 帧", m.transfer.get())
        m._accept(_Stage(None, None, None, mock_motion(2)), saved=True)
        self.assertIn("另一段动作", m.transfer.get())
        with patch.object(ui.messagebox, "askokcancel", return_value=False) as ask:
            m.apply()
        self.assertIn("另一段动作", ask.call_args.args[1])
        self.assertFalse(m.changed)
        self.b.replace_pose(body.Pose.neutral(self.b.model))
        self.assertIsNone(self.b.pose_origin)

    def test_depth_restore_legacy_savepoint_and_branched_history(self):
        m = self.motion()
        self.assertIsNone(m.motion.depth_base)
        m.change_depth({4: .12})
        m.undo()
        self.assertFalse(m.changed)
        self.assertIsNone(m.motion.depth_base)
        m.redo()
        self.assertTrue(m.changed)
        save = self.folder / "带深度.npz"
        with patch.object(ui.filedialog, "asksaveasfilename", return_value=str(save)):
            m.save_button.invoke()
            self.wait()
        self.assertFalse(m.changed)
        m.undo()
        self.assertTrue(m.changed)
        m.redo()
        self.assertFalse(m.changed)
        np.testing.assert_array_equal(m.motion.translation, Motion.load(save).translation)
        m.undo()
        m.change_depth({5: .1})
        self.assertFalse(m.future)
        self.assertTrue(m.changed)
        m._accept(_Stage(None, None, None, mock_motion()), saved=False)
        m.change_depth({4: .12})
        m.undo()
        self.assertTrue(m.changed)

    def test_reopen_saved_motion_restores_smoothing_including_custom_radius(self):
        m = self.motion()
        path = self.folder / "动作.npz"
        take = mock_motion()
        for radius in (6, 3, 0):
            take.radius = radius
            take.save(path)
            with patch.object(ui.filedialog, "askopenfilename", return_value=str(path)):
                m.open_button.invoke()
                self.wait()
            self.assertEqual(m.radii[m.strength.get()], radius)
            self.assertEqual(3 in m.radii.values(), radius == 3)
            self.assertFalse(m.changed)

    def test_unconfirmed_depth_cannot_disappear_during_navigation_or_close(self):
        m = self.motion()
        m.seek(8)
        m.show_depth()
        depth = m.inspector
        depth.win.withdraw()
        depth.offset.set("18.5")
        self.assertIn("未写入", depth.note["text"])
        m.seek(10)
        m.trim(2, 4)
        m.toggle()
        self.assertFalse(m.playing)
        self.assertEqual((m.frame, m.first, m.last), (8, 0, 11))
        with patch.object(ui.messagebox, "askyesnocancel", return_value=None):
            depth.close()
            self.assertIs(m.inspector, depth)
            self.assertFalse(m.can_close())
        self.assertEqual(depth.offset.get(), "18.5")
        self.assertFalse(m.motion.depth_keys)
        path = self.folder / "偏移.npz"
        with patch.object(ui.messagebox, "askyesnocancel", return_value=True), \
                patch.object(ui.filedialog, "asksaveasfilename", return_value=str(path)):
            m.save()
            self.wait()
        self.assertAlmostEqual(Motion.load(path).depth_keys[8], .185)
        self.assertFalse(m.changed or depth.pending)
        depth.offset.set("47")
        depth._escape(None)
        self.assertFalse(depth.pending)
        self.assertEqual(depth.offset.get(), "18.5")
        self.assertIs(m.inspector, depth)
        m.seek(10)
        self.assertEqual(m.frame, 10)

    def test_invalid_or_discarded_depth_input_never_modifies_take(self):
        m = self.motion()
        m.show_depth()
        depth = m.inspector
        depth.win.withdraw()
        depth.offset.set("nan")
        with patch.object(ui.messagebox, "askyesnocancel", side_effect=[True, None, False]), \
                patch.object(ui.filedialog, "asksaveasfilename", return_value="") as ask:
            m.save()
            self.assertIn("请输入", depth.note["text"])
            m.export()
            ask.assert_not_called()
            self.assertTrue(depth.pending)
            m.export()
            ask.assert_called_once()
        self.assertFalse(depth.pending or m.changed or m.history or m.motion.depth_keys)
        depth.close()
        self.assertFalse(depth.offset.trace_info())
        self.assertIsNone(m.inspector)

    def test_combo_shortcuts_keep_field_navigation(self):
        m = self.motion()
        command = Mock()
        for widget, fn, reserved in ((self.b.joint, self.b.shortcut, "f"), (m.mode_box, m.key, "Left"),
                                     (m.focal_entry, m.key, "Home")):
            self.assertIsNone(fn(SimpleNamespace(widget=widget, keysym=reserved), command))
            self.assertEqual(fn(SimpleNamespace(widget=widget, keysym="s"), command), "break")
        self.assertEqual(command.call_count, 3)

    def test_close_unbinds_private_changes_but_keeps_other_listeners(self):
        value = self.b.sliders["X"]
        external = Mock()
        token = value.trace_add("write", external)
        try:
            self.assertTrue(self.b.close(force=True))
            self.assertEqual([name for mode, name in value.trace_info()], [token])
            value.set(31.)
            external.assert_called_once()
        finally:
            value.trace_remove("write", token)

    def test_closed_editor_tree_releases_variables_without_cyclic_gc(self):
        # Finalizers for Tk variables must run on this thread. A GC cycle
        # triggered by the next background decode would be too late.
        def exercise():
            other = ui.open_body(self.root, SimpleNamespace(_get=lambda key: fake_model()))
            other.win.withdraw()
            try:
                self.wait(other)
                other.open_motion()
                m = other.motion_editor
                m.win.withdraw()
                self.wait(other)
                m._accept(_Stage(None, None, None, mock_motion()), saved=True)
                m.show_depth()
                m.inspector.win.withdraw()
                self.wait(other)
                slider, timeline = other.parameters["X"], m.timeline
                watched = [ref(item) for item in (other, m, m.inspector, slider, timeline, slider.text,
                                                 other.focus, m.exercise, m.inspector.offset)]
            finally:
                other.close(force=True)
            slider.destroy()
            timeline.destroy()
            return watched

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            watched = exercise()
            self.root.update()
            self.assertEqual([type(w()) for w in watched if w() is not None], [])
        finally:
            if was_enabled:
                gc.enable()
