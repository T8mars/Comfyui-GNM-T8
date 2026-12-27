"""Exercise the real Tk inspector, document state, worker and local dialogs."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace as Event
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from desktop import app, components as ui, curves, workflow as wf
from gnmstudio import api


def take(n=8):
    tr = api.blank(n, 96, 72, 12., "video")
    tr.valid[:] = True
    tr.shots[n//2:] = 1
    tr.boxes[:] = (16, 6, 80, 68)
    result = api.initialize(tr, np.eye(3))
    result.translation[:, 2] = .8
    result.expression[:, 0] = np.arange(n)
    result.rotations[:, 2, 0] = np.linspace(.05, .15, n)
    result.meta.update(glr="sample", landmark_indices=[1]*729)
    return result


class TestUiLogic(unittest.TestCase):
    def test_validate_controls_legacy_pose_and_numeric_types(self):
        legacy = app.validate_controls({"pose": False, "yaw": float("nan"), "mode": [], "gap": True,
                                        "neutral": float("inf"), "smooth": 3.75, "camera": 44})
        self.assertFalse(legacy["translation"])
        self.assertFalse(legacy["fast_video"])
        for key in ("yaw", "mode", "gap", "neutral", "smooth", "camera"):
            self.assertEqual(legacy[key], app.CONTROLS[key])

    def test_project_invalid_state_does_not_escape_into_editor(self):
        state = {"first": 0, "last": 7, "offset": 0, "frame": 6}
        for changes in ({"cam_a": {"yaw": 45}}, {"cam_b": "none"}, {"box": [0, 0, 96, 80]},
                        {"neutral": 99}, {"first": 7, "last": 6}, {"live2d": []}, {"camera": "0,1,1,1"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                app.validate_project((None, take(), None, None, dict(state, **changes), False), api)

    def test_uncertainty_is_normalized_and_disregards_missing_frames(self):
        track = take()
        track.valid[2] = False
        track.sigmas[[2, 3]] = 2
        np.testing.assert_equal(np.flatnonzero(ui.uncertain_frames(track)), [3])
        track.boxes *= 4
        self.assertFalse(ui.uncertain_frames(track).any())

    def test_video_solver_requires_neighboring_valid_frames_in_one_shot(self):
        sample = take(4)
        self.assertEqual(app.refinement_modes(sample), (True, True))
        sample.valid[:] = (False, True, True, False)
        self.assertEqual(app.refinement_modes(sample), (True, False))
        sample.valid[:] = True
        for mode in ("batch", "multi", "manual"):
            sample.mode = mode
            self.assertEqual(app.refinement_modes(sample), (True, False))
        sample.mode = "video"
        sample.meta["edited"] = True
        self.assertEqual(app.refinement_modes(sample), (False, False))
        self.assertEqual(app.refinement_modes(take(1)), (True, False))

    def test_curve_envelope_preserves_peaks_without_missing_values(self):
        values = np.zeros(200_000)
        valid = np.ones(200_000, bool)
        values[9000] = .97
        values[9001] = 1.
        valid[9001] = False
        lo, hi = curves.envelope(values, valid, 400)
        self.assertEqual(len(lo), 400)
        self.assertAlmostEqual(hi.max(), .97)
        self.assertEqual(curves.label_for("eyes_closed_l"), "闭眼 · 左")


class LocalEngine:
    """Stub only the numerically expensive model calls in ordinary interaction tests."""

    def __init__(self):
        self.n_track = self.n_predict = 0
        self.logs, self.closed = [], False
        self.last_camera = None

    def track(self, images, fps, box, mode, manual, progress):
        self.n_track += 1
        self.manual = manual
        item = api.blank(len(images), images[0].shape[1], images[0].shape[0], fps, mode)
        item.boxes[:] = box or (10, 10, 78, 67)
        item.valid[:] = True
        if not manual:
            item.source.update(glr="sample", landmark_indices=[1]*729)
        progress(len(item), len(item), "tracked")
        return item

    def predict(self, images, track, progress, camera):
        self.n_predict += 1
        self.last_camera = camera
        return api.initialize(track, np.eye(3) if camera is None else camera)

    def render(self, take, index, width, height, **opts):
        rgb = np.full((height, width, 3), index*10 % 256, np.uint8)
        return rgb, np.ones((height, width), np.float32)

    def curves(self, take, progress):
        return {"values": [[.1, .9]]*len(take), "names": ["jaw_drop", "eyes_closed_l"],
                "valid": take.valid.tolist(), "times": take.times.tolist(), "shots": take.shots.tolist()}

    def refine(self, item, steps, progress):
        result = copy.deepcopy(item)
        result.expression += 1
        result.meta["refinement"] = {"executed_steps": steps, "backend": "test"}
        return result

    def express(self, item, weights):
        result = copy.deepcopy(item)
        result.expression[:, 5] += weights["smile"]
        result.expression[:, 6] += weights["blink_left"]
        return result

    def close(self):
        self.closed = True


def descendants(widget, kind):
    for child in widget.winfo_children():
        if isinstance(child, kind):
            yield child
        yield from descendants(child, kind)


def invoke(parent, name):
    for child in descendants(parent, tk.Button):
        if child.cget("text").strip() == name:
            if str(child.cget("state")) == "disabled":
                raise AssertionError(f"Disabled action: {name}")
            child.invoke()
            return child
    raise AssertionError(f"Unknown action: {name}")


class TkSession(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.clean_up)
        self.base = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="GNM UI 模拟 ")))
        self.stack.enter_context(patch.dict(os.environ, {}))
        self.stack.enter_context(patch.object(tempfile, "tempdir", str(self.base)))
        self.errors, self.callbacks = [], []
        self.stack.enter_context(patch.object(app.messagebox, "showerror",
                                              side_effect=lambda title, msg, **kw: self.errors.append(msg)))
        self.stack.enter_context(patch.object(app.messagebox, "askyesno", return_value=True))
        self.stack.enter_context(patch.object(app.messagebox, "askyesnocancel", return_value=False))
        self.stack.enter_context(patch.object(app, "folder"))
        self.settings = self.base / "studio.json"
        save = wf.save_settings
        self.stack.enter_context(patch.object(wf, "save_settings", side_effect=lambda cfg: save(cfg, self.settings)))
        self.stack.enter_context(patch("urllib.request.urlopen", side_effect=AssertionError("network forbidden")))
        try:
            root = self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        root.withdraw()
        root.overrideredirect(True)
        root.attributes("-alpha", 0)
        root.report_callback_exception = lambda _t, value, _trace: self.callbacks.append(str(value))
        root.tk.call("tk", "scaling", 4/3)
        cfg = dict(wf.DEFAULTS)
        for name in ("model", "output", "project", "cache"):
            cfg[name] = str(self.base / name)
            Path(cfg[name]).mkdir()
        self.s = s = app.Studio(root, api=api, cfg=cfg)
        real_dialog = s.dialog
        def local_dialog(name):
            pop = real_dialog(name)
            pop.attributes("-alpha", 0)
            return pop
        s.dialog = local_dialog
        self.engine = s.engine = LocalEngine()
        root.geometry("1024x640+0+0")
        root.deiconify()
        self.wait()

    def clean_up(self):
        try:
            if hasattr(self, "s"):
                s = self.s
                s.worker.close()
                s.worker._thread.join(3)
                if s.media:
                    s.media.close()
                if s.engine:
                    s.engine.close()
                try:
                    if self.root.winfo_exists():
                        for timer in self.root.tk.call("after", "info"):
                            self.root.after_cancel(timer)
                        self.root.destroy()
                except tk.TclError:
                    pass
                self.assertFalse(self.callbacks, self.callbacks)
                self.assertFalse(self.errors, self.errors)
        finally:
            self.stack.close()
            # Drop the fixture's dialog override and bound callbacks before collecting.
            # Otherwise an inference thread in the next test may finalize this Tcl interpreter.
            if hasattr(self, "s"):
                self.s.__dict__.pop("dialog", None)
                del self.s
                s = None
            if hasattr(self, "root"):
                self.root.__dict__.pop("report_callback_exception", None)
                del self.root
            gc.collect()

    def wait(self, timeout=8):
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            self.root.update()
            s = self.s
            if not (s.busy or s.previewing or s.preview_job or s.preview_wanted):
                self.root.update()
                return
            time.sleep(.009)
        self.fail(f"UI timeout: {s.notice.get()}")

    def photos(self, n=3):
        paths = [self.base / f"演员 {i}.png" for i in range(n)]
        for path in paths:
            Image.new("RGB", (96, 72), (160, 30, 31)).save(path)
        return paths

    def popup(self):
        self.root.update()
        return next(w for w in self.root.winfo_children() if isinstance(w, tk.Toplevel))

    def project(self):
        self.s.save_project()
        self.wait()
        return self.s.doc_path


class TestStudio(TkSession):
    def test_modal_dialog_owns_focus_and_blocks_repeated_root_shortcuts(self):
        s, root = self.s, self.root
        handled = []
        key = Event(widget=root, keysym="F1", state=0)
        s.shortcut(key, s.help)
        root.update()
        pop = root.grab_current()
        self.assertIsInstance(pop, tk.Toplevel)
        self.assertIs(pop.focus_lastfor().winfo_toplevel(), pop)
        self.assertEqual(s.shortcut(key, lambda: handled.append("again")), "break")
        self.assertEqual(handled, [])
        self.assertIs(root.grab_current(), pop)
        pop.destroy()
        root.update()
        self.assertIsNone(root.grab_current())
        self.assertEqual(s.shortcut(key, lambda: handled.append("closed")), "break")
        self.assertEqual(handled, ["closed"])

    def test_update_dialog_tracks_owner_in_either_close_order(self):
        from desktop.update_ui import Updates
        s, root = self.s, self.root
        s.updater = Updates(s, self.base)
        owner = s.dialog("Settings")
        entry = tk.Entry(owner)
        entry.pack()
        root.update()
        entry.focus_set()
        root.update()
        callbacks = owner.bind("<Destroy>")
        for _ in range(2):
            s.updates(owner)
            root.update()
            self.assertIs(root.grab_current(), s.updater.window)
            s.updater.window.destroy()
            root.update()
            self.assertIsNone(s.updater.window)
            self.assertIs(root.grab_current(), owner)
            self.assertEqual(callbacks, owner.bind("<Destroy>"))
        s.updates(owner)
        root.update()
        child = s.updater.window
        owner.destroy()
        root.update()
        self.assertFalse(child.winfo_exists())
        self.assertIsNone(s.updater.window)
        self.assertIsNone(root.grab_current())
        self.assertEqual(self.callbacks, [])

    def test_narrow_window_action_and_inspector_state(self):
        s = self.s
        self.assertEqual(s.buttons["分析"]["state"], "disabled")
        s.replace(wf.Media(self.photos(1)))
        self.wait()
        self.assertEqual(s.buttons["分析"]["state"], "normal")
        self.assertFalse(s.files.winfo_ismapped())
        s.replace(None, take())
        s.show_export()
        self.wait()
        button = s.buttons["导出"]
        self.assertTrue(button.winfo_ismapped())
        self.assertLess(button.winfo_rooty() + button.winfo_height(), self.root.winfo_rooty()+self.root.winfo_height())
        s.toggle_panels()
        self.root.update_idletasks()
        self.assertFalse(s.left.winfo_ismapped())
        s.show_export()
        self.root.update_idletasks()
        self.assertTrue(s.left.winfo_ismapped())
        self.assertTrue(button.winfo_ismapped())
        self.assertEqual(s.export_format.get(), wf.FORMATS[0])
        self.assertFalse(any(Path(s.cfg["output"]).iterdir()))
        for fmt in wf.FORMATS:
            s.export_format.set(fmt)
            s.changed()
            self.assertEqual(str(s.output_view["state"]), "readonly" if "PNG" in fmt or fmt.endswith("MP4") else "disabled")
        self.wait()

    def test_undo_redo_numeric_commit_and_revert(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        slider = s.parameters["strength"]
        slider.text.set("1.34")
        slider.commit(Event(keysym="Return"))
        self.assertEqual(s.vars["strength"].get(), 1.34)
        slider.text.set("NaN")
        slider.commit(Event(keysym="Return"))
        self.assertEqual(s.vars["strength"].get(), 1.34)
        s.checks["mirror"].invoke()
        self.assertTrue(s.vars["mirror"].get())
        s.undo()
        self.assertFalse(s.vars["mirror"].get())
        s.undo()
        self.assertEqual(s.vars["strength"].get(), 1.)
        s.redo()
        self.assertEqual(s.vars["strength"].get(), 1.34)
        slider._press(Event(x=12))
        slider._drag(Event(x=80))
        slider._release(Event(x=170))
        s.undo()
        self.assertEqual(s.vars["strength"].get(), 1.34)
        s.reset()
        self.assertEqual(s.vars["strength"].get(), 1.)
        self.assertFalse(s.future)
        self.wait()

    def test_focusing_a_rounded_field_preserves_loaded_precision(self):
        s = self.s
        slider = s.parameters["strength"]
        s.vars["strength"].set(1.123456789)
        s.reset_history()
        self.assertEqual(slider.text.get(), "1.12")
        slider.commit(Event(keysym="??"))
        slider.commit(Event(keysym="Return"))
        self.assertEqual(s.vars["strength"].get(), 1.123456789)
        self.assertFalse(s.history)
        slider.text.set(" 1.13 ")
        slider.commit(Event(keysym="Return"))
        self.assertEqual(s.vars["strength"].get(), 1.13)
        self.assertEqual(s.parameters["eye_strength"].text.get(), "1.13")
        s.checks["eye_link"].invoke()
        self.assertEqual(s.parameters["eye_strength"].text.get(), "1.00")
        self.wait()

    def test_camera_readout_matches_interpolation_without_editing_static_pose(self):
        s = self.s
        s.replace(None, take(11))
        s.parameters["yaw"]._set(175.)
        s.buttons["记为首帧"].invoke()
        s.parameters["yaw"]._set(-175.)
        s.buttons["记为尾帧"].invoke()
        s.checks["motion"].invoke()
        self.assertFalse(s.parameters["yaw"].enabled)
        s.seek(5)
        self.wait()
        self.assertEqual(abs(float(s.parameters["yaw"].text.get())), 180.)
        s.buttons["记为首帧"].invoke()
        self.assertEqual(s.cam_a["yaw"], 175.)
        s.checks["motion"].invoke()
        self.assertTrue(s.parameters["yaw"].enabled)
        self.assertEqual(s.parameters["yaw"].text.get(), "-175.0")
        self.wait()

    def test_every_numeric_inspector_survives_save_and_restore(self):
        s = self.s
        s.replace(None, take(12))
        self.wait()
        s.checks["eye_link"].invoke()
        self.assertEqual(set(s.parameters), set(app.RANGES))
        for key, slider in s.parameters.items():
            self.assertTrue(slider.enabled, key)
            slider._set(slider.lo + (slider.hi - slider.lo) / 4)
        for key in ("pose", "translation", "mirror", "fast_preview", "flip_y", "invert", "supersample"):
            check = s.checks[key]
            before = s.vars[key].get()
            check.invoke()
            self.assertEqual(s.vars[key].get(), not before, key)
        self.wait()
        expected = {key: s.vars[key].get() for key in s.parameters}
        self.assertFalse(s.preview_error)
        s.buttons["用当前帧"].invoke()
        self.assertEqual(s.vars["neutral"].get(), 0)
        s.buttons["取消校准"].invoke()
        self.assertEqual(s.vars["neutral"].get(), -1)
        saved = self.project()
        invoke(self.root, "还原参数")
        self.wait()
        s.open_project(saved)
        self.wait()
        for key, value in expected.items():
            self.assertEqual(s.vars[key].get(), value, key)
        s.buttons["清除局部表情"].invoke()
        self.assertFalse(any(s.vars[key].get() for key in app.EXPRESSIONS))
        s.undo_btn.invoke()
        self.assertEqual(s.vars["jaw"].get(), expected["jaw"])
        s.redo_btn.invoke()
        self.assertEqual(s.vars["jaw"].get(), 0.)
        self.wait()

    def test_partial_analysis_export_guides_back_to_valid_range(self):
        s = self.s
        s.replace(wf.Media(self.photos(8)), take(4))
        s.offset = 2
        s.describe()
        s.show_export()
        self.wait()
        self.assertIn("超出分析范围", s.summary.get())
        self.assertTrue(s.fit_action.winfo_ismapped())
        self.assertEqual(str(s.buttons["导出"]["state"]), "disabled")
        s.fit_action.invoke()
        self.wait()
        self.assertEqual((s.first, s.last, s.frame), (2, 5, 2))
        self.assertIsNone(s.preview_error)
        self.assertFalse(s.fit_action.winfo_ismapped())
        self.assertEqual(str(s.buttons["导出"]["state"]), "normal")
        s.trim("all")
        s.export_format.set("视频 MP4")
        s.changed()
        self.assertEqual(str(s.buttons["导出"]["state"]), "disabled")
        s.fit_action.invoke()
        self.wait()
        self.assertEqual(str(s.buttons["导出"]["state"]), "normal")
        s.undo()
        self.assertEqual((s.first, s.last), (0, 7))
        self.assertEqual(str(s.buttons["导出"]["state"]), "disabled")
        self.wait()

    def test_offline_manual_is_opt_in_and_failure_can_open_its_folder(self):
        manual = self.base / "中文使用说明.html"
        s = self.s
        with patch.object(app, "ROOT", self.base), patch.object(app.os, "startfile", create=True) as launch:
            s.help()
            pop = self.popup()
            self.assertNotIn("图文手册", [b.cget("text").strip() for b in descendants(pop, tk.Button)])
            invoke(pop, "关闭")
            manual.write_text("<html><body>本地说明</body></html>", "utf8")
            s.help()
            pop = self.popup()
            launch.assert_not_called()
            invoke(pop, "图文手册")
            launch.assert_called_once_with(str(manual))
            launch.side_effect = OSError("未设置关联程序")
            invoke(pop, "图文手册")
            app.folder.assert_called_once_with(manual.parent)
            self.assertIn(str(manual), app.messagebox.askyesno.call_args.args[1])
            invoke(pop, "关闭")

    def test_explicit_toolbar_commands_help_and_canceled_file_selection(self):
        s = self.s
        with patch.object(app.filedialog, "askopenfilename", return_value=""), \
             patch.object(app.filedialog, "askopenfilenames", return_value=()):
            s.buttons["打开工程"].invoke()
            s.buttons["导入素材"].invoke()
            s.buttons["载入参数"].invoke()
            s.import_menu.invoke(0)
            s.import_menu.invoke(1)
        s.import_menu.invoke(3)
        invoke(self.popup(), "取消")
        self.assertFalse(s.busy)
        self.assertIsNone(s.media)
        s.help()
        pop = self.popup()
        invoke(pop, "打开工程目录")
        app.folder.assert_called_once_with(s.cfg["project"])
        invoke(pop, "关闭")
        s.focus_btn.invoke()
        self.assertTrue(s.stage_only)
        invoke(self.root, "导出作品")
        self.assertFalse(s.stage_only)
        self.assertEqual(s.tab.get(), "输出")
        invoke(self.root, "编辑 Live2D 参数映射")
        invoke(self.popup(), "取消")
        self.wait()
        invoke(self.root, "模型与设置")
        invoke(self.popup(), "取消")
        self.assertFalse(self.settings.exists())
        self.wait()

    def test_transport_buttons_and_document_shortcut_while_editing(self):
        s = self.s
        item = take(12)
        item.sigmas[9] = 3.
        s.replace(None, item)
        self.wait()
        s.loop_btn.invoke()
        self.assertTrue(s.loop.get())
        for index, frame in ((3, 1), (1, 0), (4, 6), (0, 0)):
            s.transport[index].invoke()
            self.assertEqual(s.frame, frame)
        s.issue_btn.invoke()
        self.assertEqual(s.frame, 9)
        s.transport[5].invoke()
        s.seek(10)
        s.transport[6].invoke()
        self.assertEqual((s.first, s.last), (9, 10))
        s.transport[7].invoke()
        self.assertEqual((s.first, s.last), (0, 11))
        s.play.invoke()
        self.assertTrue(s.playing)
        s.play.invoke()
        self.assertFalse(s.playing)
        self.wait()
        s.frame_input.set("8")
        s.goto(None)
        self.assertEqual(s.frame, 7)
        field = s.parameters["strength"].entry
        s.shortcut(Event(widget=field, keysym="Left", state=0), lambda: s.seek(1))
        self.assertEqual(s.frame, 7)
        s.shortcut(Event(widget=field, keysym="s", state=4), s.save_project)
        self.wait()
        self.assertTrue(s.doc_path.is_file())

    def test_timeline_ranges_shots_zoom_missing_and_playback(self):
        s = self.s
        data = take(64)
        data.valid[14:16] = False
        data.sigmas[34] = 3.
        s.replace(None, data)
        self.wait()
        self.assertEqual(list(s.issues), [14, 15, 34])
        s.next_issue()
        self.assertEqual(s.frame, 14)
        s.next_shot(1)
        self.assertEqual(s.frame, 32)
        s.next_shot(-1)
        self.assertEqual(s.frame, 0)
        s.trim_range(20, 12, "begin")
        s.trim_range(20, 12, "end")
        self.assertEqual((s.first, s.last, s.frame), (12, 20, 12))
        s.undo()
        self.assertEqual((s.first, s.last), (0, 63))
        s.redo()
        self.assertEqual((s.first, s.last), (12, 20))
        s.timeline._wheel(Event(state=4, delta=120, x=200))
        self.assertIsNotNone(s.timeline.window)
        s.trim("all")
        self.assertIsNone(s.timeline.window)
        s.parameters["gap"]._set(2)
        self.wait()
        self.assertTrue(s.fills[14:16].all())
        self.assertTrue((s.timeline.status[14:16] == 2).all())
        s.toggle_play()
        s.schedule_advance()
        job = s.play_job
        s.pause()
        self.assertFalse(s.playing)
        self.assertIsNone(s.play_job)
        self.assertNotIn(job, self.root.tk.call("after","info"))
        s.frame_input.set("oops")
        s.goto(None)
        self.assertEqual(int(s.frame_input.get()), s.frame+1)
        self.wait()

    def test_fast_video_is_opt_in_persists_and_does_not_rerender_the_viewport(self):
        s = self.s
        s.replace(None, take(8))
        self.wait()
        self.assertTrue(s.can_fast_video)
        self.assertFalse(s.vars["fast_video"].get())
        with patch.object(self.engine, "render", wraps=self.engine.render) as render:
            s.checks["fast_video"].invoke()
            s.export_format.set("OpenXR JSON")
            s.changed()
            self.wait()
            render.assert_not_called()
        saved = self.project()
        s.open_project(saved)
        self.wait()
        self.assertTrue(s.vars["fast_video"].get())
        original = self.engine.refine
        def refine(take, steps, progress, **options):
            refined = original(take, steps, progress)
            refined.meta["refinement"].update(options)
            return refined
        with patch.object(self.engine, "refine", side_effect=refine) as compute:
            s.buttons["精修表演"].invoke()
            self.wait()
            self.assertIs(compute.call_args.kwargs["fast_video"], True)
            self.assertIn("视频精修加速", s.analysis_summary())
            s.buttons["退回初始解"].invoke()
            s.checks["fast_video"].invoke()
            s.buttons["精修表演"].invoke()
            self.wait()
            self.assertNotIn("fast_video", compute.call_args.kwargs)
        s.replace(None, take(1))
        self.wait()
        self.assertEqual(str(s.checks["fast_video"]["state"]), "disabled")
        self.assertFalse(s.vars["fast_video"].get())
        s.buttons["精修表演"].invoke()
        self.wait()
        self.assertEqual(s.take.meta["refinement"]["executed_steps"], 250)

    def test_noise_readout_and_playhead_do_not_rebuild_static_timeline(self):
        s = self.s
        source = take(36)
        source.sigmas[3] = 2.
        source.valid[4] = False
        s.replace(None, source)
        self.wait()
        with patch.object(s.timeline, "_draw_track", wraps=s.timeline._draw_track) as layout:
            for i in range(12):
                s.frame = i
                s.sync_timeline()
            self.assertEqual(layout.call_count, 0)
            s.timeline._wheel(Event(state=4, delta=120, x=120))
            self.assertEqual(layout.call_count, 1)
        s.seek(3)
        self.assertIn("待查", s.noise_label.cget("text"))
        self.assertIn("%", s.noise_label.cget("text"))
        s.seek(4)
        self.assertIn("未找到", s.noise_label.cget("text"))
        s.parameters["gap"]._set(1)
        self.wait()
        self.assertIn("已补帧", s.noise_label.cget("text"))

    def test_import_trimmed_npz_preserves_source_floor_and_timestamps(self):
        s = self.s
        data = take(15)
        data.meta.update(source_first_frame=0, source_start_seconds=.11)
        data.times[4:] += .15
        saved = self.base / "视频截取.npz"
        api.save_take(saved, data.slice(5, 12))
        with patch.object(app.filedialog, "askopenfilename", return_value=str(saved)):
            s.import_take()
        self.wait()
        self.assertEqual((s.frame, s.offset, s.first, s.last), (5, 5, 5, 11))
        self.assertEqual(s.timeline.visible(), (5, 11))
        self.assertEqual(s.clock.get(), ui.clock(data.times[5], 1.))
        s.seek(0)
        self.assertEqual(s.frame, 5)
        s.seek(9)
        self.wait()
        loaded = self.project()
        s.open_project(loaded)
        self.wait()
        self.assertEqual((s.frame, s.first, s.last), (9, 5, 11))
        self.assertEqual(s.timeline.visible(), (5, 11))
        self.assertEqual(s.clock.get(), ui.clock(data.times[9], 1.))
        s.show_export()
        s.export_format.set("当前帧 PNG")
        s.changed()
        s.buttons["导出"].invoke()
        self.wait()
        self.assertTrue((s.last_export/"frame_000010.png").is_file())

    def test_unavailable_sources_keep_full_length_when_resaved_offline(self):
        s = self.s
        photos = self.photos(5)
        s.replace(wf.Media(photos))
        s.trim_range(1, 3, "begin")
        s.trim_range(1, 3, "end")
        s.analyze()
        self.wait()
        project = self.project()
        parked = photos[-1].rename(self.base/"暂时离线.png")
        s.open_project(project)
        self.wait()
        self.assertIsNone(s.media)
        self.assertEqual(s.timeline.visible(), (1, 3))
        s.import_media(relink=True, files=photos[:-1])
        self.wait()
        self.assertIn("规格", self.errors.pop())
        self.assertIsNone(s.media)
        offline = self.project()
        parked.rename(photos[-1])
        s.open_project(offline)
        self.wait()
        self.assertEqual(s.total, 5)
        self.assertEqual((s.first, s.last), (1, 3))
        self.assertEqual(s.timeline.visible(), (0, 4))

    def test_mismatched_source_offline_recovery_requires_a_choice(self):
        s = self.s
        photos = self.photos(1)
        s.replace(wf.Media(photos))
        s.analyze()
        self.wait()
        project = self.project()
        data = take()
        s.replace(None, data)
        self.wait()
        Image.new("RGB", (64, 48)).save(photos[0])
        with patch.object(app.messagebox, "askyesno", return_value=False) as ask:
            s.open_project(project)
            self.wait()
            self.assertIn("规格", ask.call_args.args[1])
        self.assertIs(s.take, data)
        s.open_project(project)
        self.wait()
        self.assertIsNone(s.media)
        self.assertEqual(len(s.take), 1)
        self.assertTrue(s.offline_reference)
        self.assertIsNone(s.preview_error)

    @unittest.skipUnless(shutil.which("ffmpeg") or (wf.ROOT/"bin/ffmpeg.exe").is_file(), "FFmpeg required")
    def test_variable_timing_reuse_after_refinement_and_engine_switch(self):
        from test_workflow_media import movie
        s = self.s
        s.import_media(files=[movie(self.base/"变帧率.mp4")])
        self.wait()
        s.trim_range(8, 31, "begin")
        s.trim_range(8, 31, "end")
        s.analyze()
        self.wait()
        expected = s.media.timing.segment(8, 32)
        np.testing.assert_array_equal(s.take.times, expected)
        self.assertEqual(s.take.meta["source_first_frame"], 8)
        self.assertEqual(s.frame, 8)
        s.seek(26)
        self.assertEqual(s.clock.get(), ui.clock(expected[18], 1.))
        s.refine()
        self.wait()
        project = self.project()
        s.open_project(project)
        self.wait()
        for item in (s.take, s.track, s.original_take):
            np.testing.assert_array_equal(item.times, expected)
        self.assertEqual(s.frame, 26)
        s.cfg["device"] = "CUDA · 精确预测"
        s.analyze()
        self.wait()
        self.assertEqual(self.engine.n_track, 1)
        self.assertEqual(self.engine.n_predict, 2)
        np.testing.assert_array_equal(s.take.times, expected)
        s.release_models()
        self.wait()
        self.assertEqual(s.media._recent_bytes, 0)

    def test_tracking_snapshot_reuses_unchanged_sources(self):
        s = self.s
        paths = self.photos()
        with patch.object(app.filedialog, "askopenfilenames", return_value=paths):
            s.import_media()
        self.wait()
        self.assertTrue(s.files.winfo_ismapped())
        s.vars["mode"].set("同人多图")
        s.box = (6, 2, 80, 69)
        s.vars["fixed"].set(True)
        s.changed()
        s.analyze(True)
        self.wait()
        self.assertTrue(self.engine.manual)
        self.assertEqual(s.track.mode, "multi")
        project = self.project()
        self.assertTrue((project.parent / "track.npz").is_file())
        s.open_project(project)
        self.wait()
        self.assertEqual(len(s.track), 3)
        self.assertEqual(s.box, (6, 2, 80, 69))
        self.assertIsNone(s.take)
        s.vars["camera"].set("90, 90, 48, 36")
        s.analyze()
        self.wait()
        self.assertEqual(self.engine.n_track, 1)
        self.assertEqual(self.engine.n_predict, 1)
        self.assertEqual(s.take.K[0, 0, 0], 90.)
        before = s.take
        s.analyze(True)
        self.wait()
        self.assertIs(s.take, before)
        s.clear_box()
        s.analyze()
        self.wait()
        self.assertFalse(self.engine.manual)
        self.assertEqual(self.engine.n_track, 2)

    def test_role_retarget_refine_and_reopen(self):
        s = self.s
        data = take()
        s.replace(None, data)
        self.wait()
        s.seek(2)
        s.mark_neutral()
        s.parameters["head_yaw"]._set(18.)
        s.parameters["gaze_x"]._set(-4.)
        s.checks["eye_link"].invoke()
        s.parameters["eye_strength"]._set(.7)
        s.checks["translation"].invoke()
        s.keyframe("a")
        s.parameters["yaw"]._set(15.)
        s.keyframe("b")
        s.checks["motion"].invoke()
        self.wait()
        s.refine()
        self.wait()
        self.assertIs(s.original_take, data)
        self.assertFalse(s.vars["original"].get())
        path = self.base / "新角色.npz"
        with patch.object(app.filedialog, "asksaveasfilename", return_value=str(path)):
            s.save_card()
        self.wait()
        self.assertTrue(path.is_file())
        self.assertEqual(len(s.card), 1)
        project = self.project()
        s.clear_card()
        self.assertTrue(s.has_unsaved)
        with patch.object(app.filedialog, "askopenfilename", return_value=str(path)):
            s.load_card()
        self.wait()
        self.assertTrue(s.has_unsaved)
        s.open_project(project)
        self.wait()
        self.assertFalse(s.has_unsaved)
        self.assertEqual(s.vars["head_yaw"].get(), 18.)
        self.assertEqual(s.vars["gaze_x"].get(), -4.)
        self.assertEqual(s.vars["eye_strength"].get(), .7)
        self.assertTrue(s.vars["motion"].get())
        self.assertEqual(s.cam_b["yaw"], 15.)
        self.assertFalse(s.vars["translation"].get())
        self.assertEqual(s.vars["neutral"].get(), 2)
        self.assertTrue(s.card)
        np.testing.assert_equal(s.original_take.expression, data.expression)
        s.revert()
        self.wait()
        self.assertIsNone(s.original_take)
        np.testing.assert_equal(s.take.expression, data.expression)

    def test_invalid_project_and_invalid_relink_preserve_existing_work(self):
        s = self.s
        data = take()
        s.replace(None, data)
        self.wait()
        path = self.project()
        doc = json.loads(path.read_text("utf8"))
        doc["state"]["cam_a"] = {"yaw": 12}
        path.write_text(json.dumps(doc), "utf8")
        s.open_project(path)
        self.wait()
        self.assertIn("机位", self.errors.pop())
        self.assertIs(s.take, data)
        with patch.object(app.filedialog, "askopenfilenames", return_value=self.photos(1)):
            s.import_media(relink=True)
        self.wait()
        self.assertIn("帧数", self.errors.pop())
        self.assertIs(s.take, data)
        self.assertIsNone(s.media)

    def test_new_photo_analysis_uses_replaced_pixels_and_keeps_old_snapshot_offline(self):
        s = self.s
        originals = self.photos(2)
        s.replace(wf.Media(originals))
        s.analyze()
        self.wait()
        first = self.project()
        digest = s.media.photo_order_hash
        replacement = self.base/"另一张.png"
        Image.new("RGB", (96, 72), (25, 37, 14)).save(replacement)
        replacement.replace(originals[1])
        s.analyze()
        self.wait()
        self.assertNotEqual(s.media.photo_order_hash, digest)
        self.assertEqual(self.engine.n_track, 2)
        second = self.project()
        s.open_project(first)
        self.wait()
        self.assertIsNone(s.media)
        self.assertIsNotNone(s.take)
        s.open_project(second)
        self.wait()
        self.assertEqual(tuple(s.media[1][0, 0]), (25, 37, 14))
        self.assertIsNotNone(s.take)

    def test_tracking_missing_source_can_relink(self):
        s = self.s
        photos = self.photos()
        s.replace(wf.Media(photos))
        s.analyze(True)
        self.wait()
        path = self.project()
        alternate = self.base / "重命名.png"
        photos[2].rename(alternate)
        s.open_project(path)
        self.wait()
        self.assertIsNone(s.media)
        self.assertIsNotNone(s.track)
        with patch.object(app.filedialog, "askopenfilenames", return_value=[*photos[:2], alternate]):
            s.import_media(relink=True)
        self.wait()
        self.assertEqual(s.total, 3)
        self.assertIsNone(s.track_key)
        self.assertIsNone(s.preview_error)

    def test_drag_box_and_split_comparison_are_distinct(self):
        s = self.s
        s.replace(wf.Media(self.photos()))
        self.wait()
        x, y, width, height = s.display_rect
        s.start_drag(Event(x=x, y=y))
        s.motion(Event(x=x+width, y=y+height))
        s.end_drag(Event(x=x+width, y=y+height))
        self.wait()
        self.assertEqual(s.box, (0, 0, 96, 72))
        s.analyze()
        self.wait()
        s.toggle_comparison()
        self.wait()
        self.assertTrue(s.comparing)
        x, y, width, height = s.display_rect
        s.start_drag(Event(x=x+width//2, y=y+height//2))
        s.motion(Event(x=x+width//4, y=y+height//2))
        s.end_drag(Event(x=x+width//4, y=y+height//2))
        self.assertAlmostEqual(s.divider, .25, delta=.01)
        self.assertEqual(s.vars["yaw"].get(), 0.)
        s.layer("原图")
        self.wait()
        self.assertFalse(s.comparing)
        s.clear_box()
        self.wait()
        s.undo()
        self.assertEqual(s.box, (0, 0, 96, 72))
        self.wait()


    def test_cancellation_while_blocked_preserves_result_and_allows_retry(self):
        s = self.s
        data = take()
        s.replace(None, data)
        self.wait()
        entered, release = threading.Event(), threading.Event()
        seen = []
        def work(progress):
            entered.set()
            release.wait(2)
            return 42
        def start():
            s.submit("可取消测试", work, seen.append, start)
        start()
        self.assertTrue(entered.wait(1))
        self.assertEqual(s.buttons["保存工程"]["state"], "disabled")
        self.assertFalse(s.parameters["strength"].enabled)
        s.stop_btn.invoke()
        release.set()
        self.wait()
        self.assertIs(s.take, data)
        self.assertFalse(seen)
        self.assertIn("取消", s.notice.get())
        self.assertEqual(s.restart_btn["state"], "normal")
        self.assertTrue(s.parameters["strength"].enabled)
        s.restart_btn.invoke()
        self.wait()
        self.assertEqual(seen, [42])
        self.assertEqual(s.restart_btn["state"], "disabled")

    def test_release_models_keeps_document(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        s.curves()
        self.wait()
        self.assertIsNotNone(s.curve_cache)
        pop = self.popup()
        selector = next(descendants(pop, ttk.Combobox))
        selector.current(1)
        selector.event_generate("<<ComboboxSelected>>")
        self.wait()
        canvas = next(descendants(pop, tk.Canvas))
        self.assertTrue(canvas.find_withtag("cursor"))
        self.assertLess(len(canvas.find_all()), 50)
        canvas.event_generate("<Button-1>", x=canvas.winfo_width()-10, y=60)
        canvas.event_generate("<ButtonRelease-1>", x=canvas.winfo_width()-10, y=60)
        self.wait()
        self.assertEqual(s.frame, len(s.take)-1)
        invoke(pop, "关闭")
        before = s.current_image
        s.release_btn.invoke()
        self.wait()
        self.assertTrue(self.engine.closed)
        self.assertIsNone(s.engine)
        self.assertIsNone(s.curve_cache)
        self.assertIsNone(s.edit_cache)
        self.assertIsNotNone(s.take)
        self.assertIs(s.current_image, before)

    def test_long_timeline_and_curves_have_bounded_draw_calls(self):
        s = self.s
        s.total = 200_000
        s.last = s.total-1
        valid = np.arange(s.total) % 2 == 0
        s.timeline.validity(valid)
        s.sync_timeline()
        self.assertLess(len(s.timeline.find_all()), s.timeline.winfo_width() + 40)
        data = {"values": [[0.5]] * s.total, "times": np.arange(s.total)/30.,
                "valid": valid, "names": ["jaw_drop"]}
        graph = curves.CurveInspector(s.dialog("长片"), data, 0, 0, s.seek)
        self.root.update()
        self.assertLess(len(graph.graph.find_all()), 2*graph.graph.winfo_width() + 40)
        invoke(self.popup(), "关闭")

    def test_portable_crops_rebuild_engine_and_survive_settings_reload(self):
        self.assertFalse(self.s.cfg["portable_crops"])
        self.s.settings()
        pop = self.popup()
        toggle = next(w for w in descendants(pop, ttk.Checkbutton) if w.cget("text") == "跨平台裁剪")
        toggle.invoke()
        invoke(pop, "保存设置")
        self.wait()
        self.assertTrue(self.engine.closed)
        self.assertIs(wf.paths_from_settings(self.settings)["portable_crops"], True)
        self.assertTrue(self.s.get_engine().portable_crops)

    def test_settings_failed_validation_does_not_persist(self):
        s = self.s
        original = s.cfg.copy()
        s.settings()
        pop = self.popup()
        entries = list(descendants(pop, tk.Entry))
        entries[0].delete(0, "end")
        entries[0].insert(0, str(self.base/"不存在"))
        invoke(pop, "保存设置")
        self.assertIn("模型目录", self.errors.pop())
        self.assertEqual(s.cfg, original)
        self.assertFalse(self.settings.exists())
        self.assertFalse(self.engine.closed)
        other = self.base / "模型 文件"
        other.mkdir()
        with patch.object(app.filedialog, "askdirectory", return_value=str(other)):
            invoke(pop, "浏览")
        next(descendants(pop, ttk.Checkbutton)).invoke()
        selectors = list(descendants(pop, ttk.Combobox))
        selectors[0].current(1)
        selectors[1].current(1)
        selectors[2].current(3)
        invoke(pop, "保存设置")
        self.wait()
        self.assertTrue(self.engine.closed)
        self.assertTrue(self.settings.exists())
        result = wf.paths_from_settings(self.settings)
        self.assertTrue(result["low_memory"])
        self.assertEqual(result["model"], str(other))
        self.assertEqual(result["threads"], 4)
        self.assertEqual(result, s.cfg)

    def test_download_only_after_explicit_click_and_settings_actions(self):
        s = self.s
        s.engine = None
        with patch.object(api.Engine, "download", autospec=True, return_value=None) as download:
            for command in ("保存并扫描", "保存并校验", "保存并下载"):
                s.settings()
                pop = self.popup()
                if command.endswith("下载"):
                    list(descendants(pop, ttk.Combobox))[-1].current(2)
                invoke(pop, command)
                self.wait()
                self.assertEqual(download.call_count, int(command.endswith("下载")))
                text = next(descendants(self.popup(), tk.Text)).get("1.0", "end")
                self.assertIn("GNM v4", text)
                invoke(self.popup(), "关闭")
            self.assertEqual(download.call_args.kwargs["pack"], "large")

    def test_review_cache_uses_both_model_fingerprints_and_matching_backend(self):
        s = self.s
        s.replace(wf.Media(self.photos(2)))
        self.wait()
        def key(device, fixed=False):
            s.cfg["device"] = next(k for k, v in wf.DEVICES.items() if v == device)
            return s.tracking_token(0, 2, None, "batch", fixed)
        hashes = {"small": "a", "large": "b"}
        with patch.object(api, "fingerprint", side_effect=lambda _, item: hashes[item]) as fp:
            baseline = key("cpu")
            manual = key("cpu", True)
            s.cfg["portable_crops"] = True
            self.assertNotEqual(key("cpu"), baseline)
            self.assertEqual(key("cpu", True), manual)
            s.cfg["portable_crops"] = False
            self.assertEqual(key("cpu"), baseline)
            s.cfg["quality"] = "大模型复核"
            checked = key("cpu")
            self.assertNotEqual(baseline, checked)
            self.assertEqual(key("auto"), checked)
            self.assertEqual(key("gpu"), checked)
            self.assertNotEqual(key("cuda"), checked)
            hashes["large"] = "new-large"
            self.assertNotEqual(key("cpu"), checked)
            hashes.update(large="b", small="new-small")
            self.assertNotEqual(key("cpu"), checked)
            fp.reset_mock()
            self.assertEqual(key("cpu", True), key("cuda", True))
            fp.assert_not_called()

    def test_review_project_uses_saved_locator_without_changing_global_settings(self):
        s = self.s
        report = dict(accepted=7, fallback=1, backend="LiteRT CPU", glr="large")
        item = take()
        item.meta["glr_review"] = report
        with patch.object(api, "Engine", side_effect=lambda *a, **kw: LocalEngine()) as factory:
            s.replace(None, item, locator="review")
            self.wait()
            self.assertEqual(factory.call_args.kwargs["quality"], "review")
            path = self.project()
            self.assertEqual(json.loads(path.read_text("utf8"))["state"]["locator"], "review")
            s.replace(None, take())
            self.wait()
            self.assertEqual(s.quality, "fast")
            s.open_project(path)
            self.wait()
            self.assertEqual(s.quality, "review")
            self.assertIn("复核", s.report_label.get())
            self.assertIn("采用 7 帧", s.analysis_summary())
            self.assertIn("保留初始定位 1 帧", s.analysis_summary())
            self.assertEqual(s.cfg["quality"], wf.DEFAULTS["quality"])
            self.assertFalse(self.settings.exists())
            s.settings()
            pop = self.popup()
            menus = list(descendants(pop, ttk.Combobox))
            self.assertEqual(menus[1].get(), "大模型复核")
            menus[1].current(0)
            menus[1].event_generate("<<ComboboxSelected>>")
            invoke(pop, "保存设置")
            self.wait()
            self.assertEqual(s.quality, "fast")
            self.assertTrue(s.has_unsaved)
            self.assertEqual(s.take.meta["glr_review"], report)
            self.assertEqual(factory.call_args.kwargs["quality"], "fast")

    def test_explicit_review_download_requests_both_glr_groups(self):
        s = self.s
        s.engine = None
        with patch.object(api.Engine, "download", autospec=True, return_value=None) as download:
            s.settings()
            pop = self.popup()
            choices = list(descendants(pop, ttk.Combobox))
            choices[1].set("大模型复核")
            choices[1].event_generate("<<ComboboxSelected>>")
            choices[-1].set("大模型复核 · 大小 GLR")
            download.assert_not_called()
            invoke(pop, "保存并下载")
            self.wait()
            self.assertEqual(s.quality, "review")
            self.assertEqual([call.kwargs["pack"] for call in download.call_args_list], ["small", "large"])
            invoke(self.popup(), "关闭")

    def test_custom_mapping_validation_restore_and_persistence(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        s.live2d_dialog()
        pop = self.popup()
        fields = list(descendants(pop, tk.Entry))
        self.assertEqual(len(fields), len(wf.LIVE2D)*5)
        fields[0].delete(0, "end")
        invoke(pop, "应用到工程")
        self.assertIn("ID", self.errors.pop())
        invoke(pop, "恢复默认")
        fields[0].delete(0, "end")
        fields[0].insert(0, "CustomAngle")
        invoke(pop, "应用到工程")
        self.wait()
        self.assertTrue(s.has_unsaved)
        self.assertEqual(s.live2d["ParamAngleX"]["id"], "CustomAngle")
        project = self.project()
        s.undo()
        self.assertEqual(s.live2d["ParamAngleX"]["id"], "ParamAngleX")
        s.open_project(project)
        self.wait()
        self.assertEqual(s.live2d["ParamAngleX"]["id"], "CustomAngle")

    def test_convert_dialog_cancel_and_optional_open(self):
        s = self.s
        data = take()
        s.replace(None, data)
        self.wait()
        s.convert_dialog()
        invoke(self.popup(), "取消")
        self.assertIs(s.take, data)
        s.convert_dialog()
        pop = self.popup()
        invoke(pop, "开始转换")
        self.assertIn("源视频", self.errors.pop())
        original = self.base / "源视频.mp4"
        target = self.base / "导出" / "constant.mp4"
        with patch.object(app.filedialog, "askopenfilename", return_value=str(original)):
            invoke(pop, "选择")
        with patch.object(wf, "convert_video", return_value=target) as convert, \
             patch.object(app.messagebox, "askyesno", return_value=False):
            invoke(pop, "开始转换")
            self.wait()
            self.assertEqual(convert.call_args.args[:3], (str(original), s.cfg["output"], "30"))
            self.assertIs(s.take, data)
            self.assertEqual(s.last_export, target.parent)
        with patch.object(wf, "convert_video", return_value=target), patch.object(s, "import_media") as load:
            s.convert(original, "30000/1001")
            self.wait()
            load.assert_called_once_with(files=[target])

    def test_delayed_preview_cannot_lose_engine_to_settings(self):
        started, finish = threading.Event(), threading.Event()

        class Slow(LocalEngine):
            def render(self, *args, **kwargs):
                started.set()
                finish.wait(7)
                return super().render(*args, **kwargs)

        s = self.s
        old = s.engine = Slow()
        original = s.cfg["device"]
        s.replace(None, take())
        s.request_preview(80)
        s.settings()
        pop = self.popup()
        chooser = list(descendants(pop, ttk.Combobox))[0]
        chooser.current((chooser.current()+1) % len(wf.DEVICES))
        try:
            end = time.monotonic()+4
            while not started.is_set() and time.monotonic()<end:
                self.root.update()
                time.sleep(.009)
            self.assertTrue(started.is_set())
            invoke(pop, "保存设置")
            self.assertTrue(pop.winfo_exists())
            self.assertEqual(s.cfg["device"],original)
            self.assertIs(s.engine,old)
            self.assertFalse(old.closed)
            with patch("desktop.benchmark_ui.start") as benchmark:
                invoke(pop,"本机测速…")
                benchmark.assert_not_called()
        finally:
            finish.set()
        self.wait()
        invoke(pop,"保存设置")
        self.assertFalse(pop.winfo_exists())
        self.assertNotEqual(s.cfg["device"],original)
        self.assertTrue(old.closed)
        s.engine = self.engine
        self.wait()

    def test_quality_dialog_uses_filled_frames_and_target_size(self):
        s = self.s
        item = take()
        item.valid[1] = False
        s.replace(None,item)
        s.vars["gap"].set(2)
        s.changed()
        s.show_export()
        s.seek(1)
        self.wait()
        self.assertTrue(s.edited(s.controls()).interpolated[1])
        s.quality_dialog()
        self.root.update()
        form = s.quality_panel
        for mode in form.formats:
            form.mode.set(mode)
            form.sync()
            self.assertEqual(form.start["state"],"normal")
        form.pop.destroy()
        s.card = take()
        s.card.width,s.card.height = 5100,2050
        s.vars["use_card"].set(True)
        s.vars["translation"].set(False)
        s.changed()
        self.wait()
        s.quality_dialog()
        self.root.update()
        form = s.quality_panel
        self.assertIn("5100 × 2050",form.caption["text"])
        self.assertEqual(form.start["state"],"disabled")
        form.size.set("方形 · 512 × 512")
        form.sync()
        self.assertEqual(form.start["state"],"normal")
        form.pop.destroy()

    def test_quality_dialog_state_saved_undo_and_invalid_selection(self):
        s = self.s
        self.assertEqual(s.quality_button["state"], "disabled")
        s.replace(None, take())
        self.wait()
        s.show_export()
        s.quality_button.invoke()
        self.root.update()
        form = s.quality_panel
        form.tiles["celadon"].invoke()
        form.spp.set(wf.quality.SAMPLES[16])
        form.mode.set("选段  ·  视频 MP4")
        form.sync()
        self.assertTrue(form.linear.instate(["disabled"]))
        with patch.object(s,"export") as output:
            form.start.invoke()
            output.assert_called_once_with(quality_format=wf.quality.MOVIE)
        self.wait()
        state = s.project_state()
        self.assertEqual(state["quality_render"]["material"], "celadon")
        self.assertEqual(state["quality_render"]["spp"],16)
        s.undo()
        self.wait()
        self.assertEqual(s.quality_render, wf.quality.DEFAULT)
        s.fill_controls(state)
        self.assertEqual(s.quality_render["material"],"celadon")
        s.take.valid[s.frame - s.offset] = False
        s.quality_button.invoke()
        self.root.update()
        self.assertEqual(s.quality_panel.start["state"], "disabled")
        s.quality_panel.pop.destroy()

    def test_export_and_open_folder_only_after_success(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        other = self.base / "成品 目录"
        with patch.object(app.filedialog, "askdirectory", return_value=str(other)):
            s.choose_output()
        self.assertTrue(other.is_dir())
        s.show_export()
        s.show_export()
        self.assertFalse(any(other.iterdir()))
        s.export_format.set("透明 PNG 序列")
        s.changed()
        s.buttons["导出"].invoke()
        self.wait()
        self.assertEqual(len(list(s.last_export.glob("*.png"))), len(s.take))
        before = s.last_export
        s.save_project()
        self.wait()
        s.show_output()
        app.folder.assert_called_once_with(before)
        s.export_format.set("表演参数 NPZ")
        s.changed()
        s.export()
        self.wait()
        path = s.last_export/"performance.npz"
        self.assertTrue(path.exists())
        self.assertNotEqual(before, s.last_export)
        with patch.object(app.filedialog, "askopenfilename", return_value=str(path)):
            s.import_take()
        self.wait()
        self.assertEqual(len(s.take), 8)

    def test_popup_destroyed_before_layout_has_no_stale_tcl_timer(self):
        # Closing a transient before Tk dispatches the timer must not leave
        # a Tcl command whose name can be reused by a different binding.
        commands = []
        for _ in range(12):
            transient = self.s.dialog("快速切换窗口")
            commands.extend(transient._tclCommands or ())
            transient.destroy()
        pending = [str(self.root.tk.call("after", "info", timer)[0])
                   for timer in self.root.tk.call("after", "info")]
        self.assertFalse(set(pending).intersection(commands))
        self.s.help()
        self.root.update()
        panel = self.popup()
        self.assertTrue(panel.winfo_exists())
        invoke(panel, "关闭")
        self.root.update()
        self.assertFalse(self.callbacks)

    def test_abort_close_while_dirty_and_protect_body_window(self):
        s = self.s
        s.replace(None, take())
        s.checks["mirror"].invoke()
        self.wait()
        with patch.object(app.messagebox, "askyesnocancel", return_value=None) as confirm:
            s.close()
        confirm.assert_called_once()
        self.assertFalse(s.closing)
        pop = s.dialog("body stub")
        s.body_editor = Event(win=pop, close=lambda: False)
        s.release_models()
        self.assertIs(s.engine, self.engine)
        s.close()
        self.assertFalse(s.closing)
        pop.destroy()
        s.body_editor = None
        s.help()
        invoke(self.popup(), "关闭")

    def test_save_failure_while_closing_keeps_unsaved_document_and_previous_snapshot(self):
        s = self.s
        s.replace(None, take())
        previous = self.project()
        contents = {p.name: p.read_bytes() for p in previous.parent.iterdir() if p.is_file()}
        s.checks["mirror"].invoke()
        self.wait()
        started, proceed = threading.Event(), threading.Event()
        def fail(*args, **kwargs):
            started.set()
            proceed.wait(4)
            raise OSError("工程磁盘写入失败")
        with patch.object(api, "save_take", side_effect=fail):
            s.save_project()
            self.assertTrue(started.wait(3))
            s.close()
            proceed.set()
            self.wait()
        self.assertFalse(s.closing)
        self.assertTrue(s.has_unsaved)
        self.assertTrue(s.vars["mirror"].get())
        self.assertIn("工程磁盘写入失败", self.errors.pop())
        self.assertEqual(s.doc_path, previous)
        self.assertEqual(contents, {p.name: p.read_bytes() for p in previous.parent.iterdir() if p.is_file()})
        self.assertEqual(list(previous.parent.parent.iterdir()), [previous.parent])
        s.restart_btn.invoke()
        self.wait()
        self.assertNotEqual(s.doc_path, previous)
        self.assertTrue(s.doc_path.is_file())
        self.assertFalse(s.has_unsaved)
        self.assertFalse(s.closing)
        self.assertEqual(contents, {p.name: p.read_bytes() for p in previous.parent.iterdir() if p.is_file()})

    def test_close_during_successful_save_waits_for_complete_snapshot(self):
        s = self.s
        s.replace(None, take())
        s.checks["mirror"].invoke()
        self.wait()
        started, proceed = threading.Event(), threading.Event()
        save = api.save_take
        def block(*args, **kwargs):
            started.set()
            proceed.wait(4)
            return save(*args, **kwargs)
        with patch.object(api, "save_take", side_effect=block):
            s.save_project()
            self.assertTrue(started.wait(3))
            s.close()
            self.assertFalse(s.closing)
            self.assertTrue(s.pending_save.exit_requested)
            self.assertIsNone(s.doc_path)
            proceed.set()
            self.wait()
        self.assertTrue(s.closing)
        self.assertTrue(s.doc_path.is_file())
        self.assertTrue(json.loads(s.doc_path.read_text("utf8"))["state"]["mirror"])
        self.assertEqual(len(api.load_take(s.doc_path.parent/"take.npz")), 8)

    def test_close_during_reentrant_prompt_respects_save_failure(self):
        s = self.s
        s.replace(None, take())
        s.checks["mirror"].invoke()
        self.wait()
        def prompt(*args, **kwargs):
            self.wait()
            return True
        with patch.object(api, "save_take", side_effect=OSError("工程目录不可写")), \
                patch.object(app.messagebox, "askyesno", side_effect=prompt):
            s.save_project()
            s.close()
        self.assertIsNone(s.pending_save)
        self.assertTrue(s.has_unsaved)
        self.assertFalse(s.closing)
        self.assertIn("不可写", self.errors.pop())

    def test_vfr_expression_readouts_camera_and_export_share_elapsed_time(self):
        s = self.s
        item = take(4)
        item.times[:] = (1., 1.1, 1.5, 2.)
        item.meta["source_first_frame"] = 12
        s.replace(None, item, offset=12)
        self.wait()
        s.expression_key("a")
        s.parameters["smile"]._set(.8)
        s.expression_key("b")
        s.checks["expression_motion"].invoke()
        s.keyframe("a")
        s.parameters["zoom"]._set(2.)
        s.keyframe("b")
        s.checks["motion"].invoke()
        s.seek(13)
        self.wait()
        self.assertEqual(s.parameters["smile"].text.get(), "0.08")
        self.assertEqual(s.parameters["zoom"].text.get(), "1.10")
        result = s.edited(s.controls())
        np.testing.assert_allclose(result.expression[:, 5], [0., .08, .4, .8])
        exporter = wf.Export(s.engine, api, result, s.controls(), None, 12, 0, 3, 1,
                             "当前帧 PNG", self.base, "变帧率")
        self.assertAlmostEqual(exporter.camera(1)["zoom"], 1.1)
        self.assertAlmostEqual(exporter.camera(2)["zoom"], 1.5)

    def test_expression_keyframes_preserved_and_independent_of_camera(self):
        s = self.s
        s.replace(None, take(1))
        self.wait()
        s.face_group.toggle()
        s.buttons["扩展为动画"].invoke()
        dialog = self.popup()
        def repeat(source, n, fps):
            item = take(n)
            item.fps = fps
            item.expression[:] = source.expression[0]
            return item
        with patch.object(api, "repeat_template", side_effect=repeat, create=True):
            invoke(dialog, "创建动画")
            self.wait()
        self.assertEqual((len(s.take), s.fps), (30, 30.))
        s.trim_range(3, 19, "begin")
        s.trim_range(3, 19, "end")
        s.buttons["记录首帧表情"].invoke()
        s.parameters["smile"]._set(.8)
        s.parameters["blink_left"]._set(.6)
        s.buttons["记录尾帧表情"].invoke()
        s.checks["expression_motion"].invoke()
        self.wait()
        edited = s.edited(s.controls())
        np.testing.assert_allclose(edited.expression[[0, 3, 11, 19, 29], 5], [0, 0, .4, .8, .8])
        np.testing.assert_allclose(edited.expression[[3, 11, 19], 6], [0, .3, .6])
        self.assertFalse(s.take.expression[:, 5].any())
        s.seek(11)
        self.assertEqual(s.parameters["smile"].text.get(), "0.40")
        self.assertFalse(s.parameters["smile"].enabled)
        s.buttons["记录首帧表情"].invoke()
        self.assertEqual(s.face_a["smile"], 0.)
        self.assertEqual(s.vars["smile"].get(), .8)
        s.parameters["yaw"]._set(18.)
        self.wait()
        self.assertIs(s.edited(s.controls()), edited)
        project = self.project()
        s.reset_expression()
        self.assertFalse(s.vars["expression_motion"].get())
        s.undo()
        self.assertTrue(s.vars["expression_motion"].get())
        s.open_project(project)
        self.wait()
        self.assertEqual((s.first, s.last), (3, 19))
        self.assertTrue(s.vars["expression_motion"].get())
        self.assertEqual(s.face_b["smile"], .8)
        s.checks["original"].invoke()
        self.assertIs(s.edited(s.controls()), s.take)
        self.wait()


if __name__ == "__main__":
    unittest.main()

