"""Shot overrides in the live Tk editor, including canceled, partial and offline projects."""
from __future__ import annotations

import json
import shutil
import time
import unittest
from unittest.mock import patch

import numpy as np

from desktop import app, shot_editor as shots, workflow as wf
from gnmstudio import api
from test_ui import TkSession, invoke, take
from test_workflow_media import movie, take_for


class TestCuts(unittest.TestCase):
    def test_strict_input_and_half_open_slices(self):
        self.assertIsNone(shots.validate_cuts(None, 1))
        self.assertEqual(shots.validate_cuts([], 1), ())
        self.assertEqual(shots.validate_cuts([1, 3], 4), (1, 3))
        self.assertIsNone(shots.for_range(None, 0, 8))
        self.assertEqual(shots.for_range((1, 3, 4, 6), 1, 6), (2, 3))
        self.assertEqual(shots.for_range((1, 3, 4, 6), 3, 4), ())
        for value in ([0], [-1], [8], [True], [1.], [4, 4], [4, 3], "3,4", {}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "镜头|切点"):
                app.validate_project((None, take(), None, None, {"shot_cuts": value}, False), api)


@unittest.skipUnless(shutil.which("ffmpeg") or (wf.ROOT/"bin/ffmpeg.exe").is_file(), "FFmpeg required")
class TestBoundaryEditor(TkSession):
    def setUp(self):
        super().setUp()
        self.source = movie(self.base/"双镜.mp4")
        media = wf.Media([self.source])
        track, initial = take_for(media, 6, 22)
        track.shots[8:] = initial.shots[8:] = 1
        self.s.replace(media, initial, track, offset=6)
        self.s.track_key = track.source["studio_track"]
        self.s.trim_range(6, 21, "begin")
        self.s.trim_range(6, 21, "end")
        self.s.seek(14)
        self.wait()
        self.calls = []
        normal = self.engine.track
        def track_selected(images, *, cuts=None, **kwargs):
            self.calls.append(cuts)
            item = normal(images, **kwargs)
            if cuts is not None:
                item.source["cut_frames"] = list(cuts)
                item.shots[:] = np.searchsorted(cuts, np.arange(len(item)), side="right")
            return item
        self.engine.track = track_selected

    def panel(self, wait=False):
        self.s.import_menu.invoke(4)
        panel = self.popup().shot_editor
        if wait:
            until = time.monotonic()+4
            while panel.loading is not None and time.monotonic() < until:
                self.root.update()
                time.sleep(.01)
            self.assertEqual(panel.frame, panel.displayed)
            self.assertTrue(all(panel.images))
        return panel

    def set_cuts(self, *numbers):
        panel = self.panel()
        invoke(panel.win, "清空切点")
        for number in numbers:
            panel.frame_var.set(str(number))
            invoke(panel.win, "添加切点")
        invoke(panel.win, "保存设置")
        self.wait()

    def test_adjacent_images_copy_remove_and_cancel(self):
        s = self.s
        baseline, previous = s.snapshot(), s.take
        panel = self.panel(wait=True)
        self.assertIsNone(panel.cuts)
        self.assertEqual(panel.active, (14,))
        invoke(panel.win, "复制现有切点")
        self.assertEqual(panel.cuts, (14,))
        invoke(panel.win, "删除切点")
        self.assertEqual(panel.cuts, ())
        invoke(panel.win, "下一帧")
        invoke(panel.win, "添加切点")
        self.assertEqual(panel.cuts, (15,))
        self.assertEqual(panel.list.size(), 1)
        invoke(panel.win, "撤销")
        self.assertEqual(panel.cuts, ())
        invoke(panel.win, "恢复自动")
        self.assertIsNone(panel.cuts)
        for invalid in ("abc", "0", "37", "1", "2.5"):
            panel.frame_var.set(invalid)
            invoke(panel.win, "添加切点")
            self.assertIsNone(panel.cuts)
        invoke(panel.win, "取消")
        self.wait()
        self.assertEqual(s.snapshot(), baseline)
        self.assertIs(s.take, previous)
        self.assertEqual(s.frame, 14)
        self.assertFalse(s.cut_settings.winfo_ismapped())

    def test_override_undo_trim_snapshot_reopen_and_cache(self):
        s = self.s
        original = s.take
        self.set_cuts(25, 3, 7, 9, 21, 23)
        self.assertEqual(s.shot_cuts, (2, 6, 8, 20, 22, 24))
        self.assertIn("3 镜", s.cut_settings.cget("text"))
        self.assertTrue(s.has_unsaved)
        self.assertIs(s.take, original)
        np.testing.assert_array_equal(s.timeline.cuts, [14])
        s.undo()
        self.assertIsNone(s.shot_cuts)
        s.redo()
        self.assertEqual(s.shot_cuts[0], 2)
        s.analyze()
        self.wait()
        self.assertEqual(self.calls, [(2, 14)])
        np.testing.assert_array_equal(s.timeline.cuts, [8, 20])
        self.assertEqual(s.take.meta["cut_frames"], [2, 14])
        saved = self.project()
        s.open_project(saved)
        self.wait()
        self.assertEqual(s.shot_cuts, (2, 6, 8, 20, 22, 24))
        self.assertEqual(s.track.source["cut_frames"], [2, 14])
        s.analyze(tracking=True)
        # The media digest is checked off the Tk thread before a cache hit
        # is confirmed. A successful check must not enqueue a new tracker.
        self.wait()
        self.assertEqual(self.calls, [(2, 14)])
        self.assertIn("复用", s.notice.get())
        s.trim("reset")
        s.analyze(tracking=True)
        self.wait()
        self.assertEqual(self.calls[-1], s.shot_cuts)
        self.assertIsNone(s.take)
        self.assertEqual(len(self.calls), 2)

    def test_explicit_empty_is_not_automatic_and_changes_signature(self):
        s = self.s
        s.analyze()
        self.wait()
        automatic = s.track_key
        self.assertEqual(self.calls, [None])
        self.set_cuts()
        s.analyze(tracking=True)
        self.wait()
        self.assertEqual(self.calls, [None, ()])
        self.assertNotEqual(automatic, s.track_key)
        saved = self.project()
        s.open_project(saved)
        self.wait()
        self.assertEqual(s.shot_cuts, ())
        self.assertEqual(s.track.source["cut_frames"], [])
        panel = self.panel()
        invoke(panel.win, "恢复自动")
        invoke(panel.win, "保存设置")
        s.analyze()
        self.wait()
        self.assertEqual(self.calls, [None, (), None])
        self.assertEqual(automatic, s.track_key)
        self.assertNotIn("cut_frames", s.take.meta)
        self.set_cuts(5)
        s.replace(wf.Media(self.photos(1)))
        self.wait()
        self.assertIsNone(s.shot_cuts)
        self.assertEqual(s.import_menu.entrycget(4, "state"), "disabled")

    def test_offline_restore_preserves_outside_cuts_and_invalid_scene_is_rejected(self):
        s = self.s
        self.set_cuts(4, 16, 28, 35)
        scene = self.project()
        s.replace(None, take())
        self.wait()
        away = self.source.with_name("临时离线.mp4")
        self.source.rename(away)
        s.open_project(scene)
        self.wait()
        self.assertIsNone(s.media)
        self.assertEqual(s.shot_cuts, (3, 15, 27, 34))
        offline = self.project()
        away.rename(self.source)
        s.open_project(offline)
        self.wait()
        self.assertTrue(s.media.video)
        panel = self.panel()
        invoke(panel.win, "复制现有切点")
        self.assertEqual(panel.cuts, (3, 14, 27, 34))
        invoke(panel.win, "取消")
        before = s.media
        data = json.loads(scene.read_text("utf8"))
        data["state"]["shot_cuts"] = [7, 7]
        scene.write_text(json.dumps(data), "utf8")
        s.open_project(scene)
        self.wait()
        self.assertIn("切点", self.errors.pop())
        self.assertIs(s.media, before)

    def test_canceled_analysis_and_manifest_use_only_committed_result(self):
        s = self.s
        self.set_cuts(16)
        previous = s.take
        with patch.object(self.engine, "track", side_effect=wf.Cancelled()):
            s.analyze()
            self.wait()
        self.assertIs(s.take, previous)
        self.assertEqual(s.shot_cuts, (15,))
        s.show_export()
        s.export_format.set("表演参数 NPZ")
        s.changed()
        s.export()
        self.wait()
        saved = json.loads((s.last_export/"manifest.json").read_text("utf8"))
        self.assertEqual(saved["shot_boundaries"], {"mode": "automatic", "cut_frames_1based": [15]})
        s.analyze()
        self.wait()
        s.export()
        self.wait()
        saved = json.loads((s.last_export/"manifest.json").read_text("utf8"))
        self.assertEqual(saved["shot_boundaries"], {"mode": "custom", "cut_frames_1based": [16]})
