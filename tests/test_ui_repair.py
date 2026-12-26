"""Exercise the real repair prompt with a small VFR video and a deterministic solver."""
from __future__ import annotations

import copy
import json
import shutil
import threading
from types import SimpleNamespace as Event
import unittest
from unittest.mock import patch

import numpy as np
from tkinter import ttk
from desktop import app, workflow as wf
from gnmstudio import api
from test_ui import TkSession, descendants, invoke
from test_workflow_media import movie, take_for


@unittest.skipUnless(shutil.which("ffmpeg") or (wf.ROOT/"bin/ffmpeg.exe").is_file(), "FFmpeg required")
class TestShotRepair(TkSession):
    def setUp(self):
        super().setUp()
        s = self.s
        self.source = movie(self.base/"选段.mp4")
        media = wf.Media([self.source])
        track, item = take_for(media, 6, 22)
        for current in (track, item):
            current.shots[8:] = 1
            current.boxes[:] = (9, 5, 53, 42)
            current.sigmas[:] = .25
        item.meta.update(glr="small", landmark_indices=[1]*729)
        track.source.update(glr="small", landmark_indices=[1]*729)
        s.replace(media, item, track, offset=6)
        s.track_key = track.source["studio_track"]
        s.first, s.last = 16, 18
        s.seek(17)
        s.parameters["strength"]._set(1.2)
        s.parameters["yaw"]._set(12.)
        self.wait()
        self.assertTrue(s.can_repair())

    def select_face(self):
        s = self.s
        if s.vars["view"].get() != "原图":
            s.buttons["修正本镜头"].invoke()
            self.wait()
        self.assertEqual(s.vars["view"].get(), "原图")
        x, y, w, h = s.display_rect
        s.start_drag(Event(x=x+w*.125, y=y+h*.125))
        s.motion(Event(x=x+w*.875, y=y+h*.875))
        s.end_drag(Event(x=x+w*.875, y=y+h*.875))
        self.wait()
        self.assertEqual(s.box, (8, 6, 56, 42))
        self.assertEqual(s.box_frame, 17)

    def solve(self, images, take, index, box, *, original=None, progress):
        self.assertEqual(index, 11)
        self.assertEqual(box, (8, 6, 56, 42))
        self.assertEqual(list(images.indices), list(range(6, 22)))
        self.assertEqual(images[index].shape, (48, 64, 3))
        self.assertIs(original, self.s.original_take)
        progress(1, 2, "局部定位")
        result = copy.deepcopy(take)
        result.expression[8:, 0] = .4
        result.meta["shot_repairs"] = [dict(first=8, last=15, anchor=11, valid=8,
                                             tracking="cpu", prediction="cpu", refit_steps=0)]
        progress(2, 2, "合并")
        return result, copy.deepcopy(original)

    def test_anchor_range_and_cancel_preserve_current_document(self):
        s = self.s
        self.select_face()
        s.seek(18)
        self.wait()
        s.repair_shot()
        self.assertIn("重新拖框", s.notice.get())
        s.seek(2)
        self.wait()
        s.repair_shot()
        self.assertIn("已分析", s.notice.get())
        s.seek(17)
        self.wait()
        old, document = s.take, s.snapshot()
        s.repair_shot()
        dialog = self.popup()
        text = " ".join(w.cget("text") for w in descendants(dialog, app.tk.Label))
        self.assertIn("第 15–22 帧", text)
        self.assertIn("第 18 帧", text)
        invoke(dialog, "取消")
        self.wait()
        self.assertIs(s.take, old)
        self.assertEqual(s.snapshot(), document)
        self.assertIsNone(s.repair_backup)
        for flag in ("edited", "retargeted", "generated_timeline"):
            s.take.meta[flag] = True
            s.refresh()
            self.assertFalse(s.can_repair())
            self.assertFalse(s.buttons["修正本镜头"].winfo_ismapped())
            del s.take.meta[flag]

    def test_replaced_source_or_changed_time_is_rejected_before_work(self):
        s = self.s
        self.select_face()
        s.take.meta["source_sample_sha256"] = "0"*64
        s.repair_shot()
        self.assertIn("抽样", self.errors.pop())
        del s.take.meta["source_sample_sha256"]
        del s.take.meta["source_first_frame"]
        s.take.times[0] += .001
        s.repair_shot()
        self.assertIn("视频帧时间", self.errors.pop())
        self.assertIsNone(s.repair_backup)
        self.assertFalse(s.busy)

    def test_backup_corrected_interval_manifest_and_restore(self):
        s = self.s
        self.select_face()
        old = s.take
        s.original_take = copy.deepcopy(old)
        old.meta["refinement"] = dict(steps=250, segments=[])
        s.vars["fixed"].set(True)
        s.curve_cache = (old, 0, 1, {})
        with patch.object(s.engine, "repair_shot", create=True, side_effect=self.solve) as compute:
            s.buttons["修正本镜头"].invoke()
            dialog = self.popup()
            self.assertIn("250 步", " ".join(w.cget("text") for w in descendants(dialog, app.tk.Label)))
            invoke(dialog, "开始修正")
            self.wait()
            compute.assert_called_once()
        self.assertIsNot(s.take, old)
        self.assertFalse(s.vars["fixed"].get())
        self.assertIsNone(s.box)
        self.assertIsNone(s.track)
        self.assertIsNone(s.track_key)
        self.assertIsNone(s.curve_cache)
        self.assertFalse(s.history)
        self.assertTrue(s.has_unsaved)
        self.assertEqual((s.frame, s.first, s.last, s.offset), (17, 16, 18, 6))
        self.assertEqual(s.vars["view"].get(), "叠加")
        self.assertEqual(s.vars["strength"].get(), 1.2)
        self.assertEqual(s.vars["yaw"].get(), 12.)
        self.assertIn("框选帧 18", s.analysis_summary())
        self.assertIsNotNone(s.original_take)
        np.testing.assert_array_equal(s.take.expression[:8], old.expression[:8])
        np.testing.assert_allclose(s.take.expression[8:, 0], .4)
        np.testing.assert_array_equal(s.take.times, old.times)
        backup = s.repair_backup
        self.assertTrue(backup.is_file())
        s.show_export()
        s.export_format.set("当前帧 PNG")
        s.export()
        self.wait()
        recipe = json.loads((s.last_export/"manifest.json").read_text("utf-8"))
        self.assertEqual(recipe["shot_repairs"][0]["shot_frames_1based"], [15, 22])
        self.assertEqual(recipe["shot_repairs"][0]["anchor_frame_1based"], 18)
        s.import_menu.invoke("end")
        self.wait()
        self.assertEqual(s.doc_path, backup)
        self.assertEqual(s.box_frame, 17)
        self.assertEqual(s.box, (8, 6, 56, 42))
        np.testing.assert_array_equal(s.take.expression, old.expression)
        self.assertIsNotNone(s.track)
        self.assertIsNone(s.repair_backup)

    def test_interrupt_retry_and_failed_solver_do_not_replace_source(self):
        s = self.s
        self.select_face()
        old, previous = s.take, s.track
        entered = threading.Event()
        def blocked(*args, progress, **kwargs):
            entered.set()
            if not s.worker.cancel.wait(3):
                raise RuntimeError("操作未取消")
            progress(0, 1, "停止")
        def start():
            dialog = self.popup()
            next(descendants(dialog, ttk.Checkbutton)).invoke()
            invoke(dialog, "开始修正")
        with patch.object(s.engine, "repair_shot", side_effect=blocked, create=True):
            s.repair_shot()
            start()
            self.assertTrue(entered.wait(2))
            s.stop_btn.invoke()
            self.wait()
        self.assertIs(s.take, old)
        self.assertIs(s.track, previous)
        self.assertIn("已取消", s.notice.get())
        with patch.object(s.engine, "repair_shot", create=True, side_effect=ValueError("目标无效")):
            s.restart_btn.invoke()
            start()
            self.wait()
        self.assertIn("目标无效", self.errors.pop())
        self.assertIs(s.take, old)
        self.assertIs(s.track, previous)
        with patch.object(s.engine, "repair_shot", create=True, side_effect=self.solve):
            s.restart_btn.invoke()
            start()
            self.wait()
        self.assertIsNot(s.take, old)
        self.assertIsNone(s.repair_backup)

    def test_mixed_manual_video_reports_unobserved_frames(self):
        s = self.s
        s.take.meta.pop("glr")
        s.take.meta["shot_repairs"] = [dict(first=8, last=15, anchor=11)]
        s.take.sigmas[:8] = 0.
        s.quality_source = None
        s.describe()
        s.seek(7)
        self.assertIn("无定位观测", s.noise_label.cget("text"))
        s.seek(17)
        self.assertIn("%", s.noise_label.cget("text"))
        self.assertTrue(s.can_fast_video)
        self.wait()
