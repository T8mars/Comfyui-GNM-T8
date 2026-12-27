"""Catch an impossible export before allocating the engine or creating a folder."""
from __future__ import annotations

from unittest.mock import patch

from test_ui import TkSession, take


class TestOutputGuards(TkSession):
    def choose(self, fmt):
        s = self.s
        s.export_format.set(fmt)
        s.changed()
        self.wait()

    def test_single_jumps_to_a_real_neighbor_and_recognizes_interpolation(self):
        s = self.s
        clip = take()
        clip.valid[1] = False
        s.replace(None, clip, offset=5)
        s.seek(6)
        s.show_export()
        self.wait()
        for fmt in ("当前帧 PNG", "透明 PNG", "静态网格 GLB", "静态网格 OBJ", "角色多视角", "三机位九宫格"):
            with self.subTest(fmt=fmt):
                self.choose(fmt)
                self.assertEqual(s.buttons["导出"]["state"], "disabled")
                self.assertIn("第 7 帧", s.summary.get())
        before = s.first, s.last
        self.assertIn("第 8 帧", s.fit_action["text"])
        s.fit_action.invoke()
        self.wait()
        self.assertEqual(s.frame, 7)
        self.assertEqual(before, (s.first, s.last))
        s.seek(6)
        s.vars["gap"].set(1)
        self.choose("当前帧 PNG")
        self.assertEqual(s.buttons["导出"]["state"], "normal")
        self.assertFalse(s.fit_action.winfo_ismapped())
        s.buttons["导出"].invoke()
        self.wait()
        self.assertTrue(any(s.last_export.glob("*.png")))
        s.vars["original"].set(True)
        s.changed()
        self.assertEqual(s.buttons["导出"]["state"], "disabled")
        s.vars["original"].set(False)
        self.choose("当前帧 PNG")
        self.assertEqual(s.buttons["导出"]["state"], "normal")

    def test_continuity_uses_shot_boundaries_and_real_selection_not_the_whole_clip(self):
        s = self.s
        clip = take()
        clip.valid[[2, 4]] = False
        s.replace(None, clip)
        s.show_export()
        s.vars["gap"].set(1)
        for fmt in ("动画 GLB · 实验", "Live2D 动作 · 实验"):
            with self.subTest(fmt=fmt):
                self.choose(fmt)
                self.assertIn("第 5 帧", s.summary.get())
                self.assertEqual(s.buttons["导出"]["state"], "disabled")
        self.assertIn("第 5 帧", s.fit_action["text"])
        s.fit_action.invoke()
        self.wait()
        self.assertEqual(s.frame, 4)
        with patch.object(s, "submit") as submit:
            s.export()
            s.export_alembic()
            submit.assert_not_called()
        self.assertIn("第 5 帧", s.notice.get())
        for fmt in ("表演参数 NPZ", "OpenXR CSV", "透明 PNG 序列", "视频 MP4"):
            self.choose(fmt)
            self.assertEqual(s.buttons["导出"]["state"], "normal")
        s.first = 2
        s.last = 3
        self.choose("动画 GLB · 实验")
        self.assertEqual(s.buttons["导出"]["state"], "normal")
        s.vars["gap"].set(0)
        s.changed()
        self.assertIn("第 3 帧", s.summary.get())
        self.assertEqual(s.buttons["导出"]["state"], "disabled")

    def test_image_limits_and_unavailable_source_are_checked_by_shortcuts_too(self):
        s = self.s
        s.replace(None, take())
        s.show_export()
        self.wait()
        with patch.object(s, "output_dimensions", return_value=(6000, 4000)):
            s.vars["supersample"].set(True)
            s.changed()
            self.assertIn("超采样", s.summary.get())
            with patch.object(s, "submit") as submit:
                s.export()
                submit.assert_not_called()
            s.vars["supersample"].set(False)
            s.changed()
            self.assertEqual(s.buttons["导出"]["state"], "normal")
        self.choose("对照视频 MP4")
        with patch.object(s, "submit") as submit:
            s.export()
            submit.assert_not_called()
        self.assertIn("重新关联", s.notice.get())
