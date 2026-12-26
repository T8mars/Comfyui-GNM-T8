"""Photo review selection, asynchronous preview and transactional recomputation."""
from __future__ import annotations

import time
from unittest.mock import patch

import numpy as np
from desktop import workflow as wf
from desktop.photo_review import observations
from test_ui import TkSession, invoke, take


class TestPhotoReview(TkSession):
    def open_list(self):
        self.s.review_photos()
        self.wait()
        panel = self.popup().photo_review
        until = time.monotonic()+4
        while panel.loading is not None and time.monotonic() < until:
            self.root.update()
            time.sleep(.01)
        self.assertIsNotNone(panel.image)
        return panel

    def test_photo_menu_selection_undo_and_cancel(self):
        s = self.s
        s.replace(wf.Media(self.photos(3)))
        self.wait()
        paths = s.media.paths
        self.assertEqual(s.import_menu.entrycget(4, "label"), "整理参考照片…")
        self.assertTrue(s.sort_photos.winfo_ismapped())
        panel = self.open_list()
        self.assertEqual(panel.table.item("0", "values")[-2:], ("未分析", "—"))
        invoke(panel.win, "反选")
        self.assertFalse(panel.keep.any())
        self.assertEqual(str(panel.submit["state"]), "disabled")
        invoke(panel.win, "全选")
        panel.toggle()
        invoke(panel.win, "下移")
        self.assertEqual(panel.order.tolist(), [1, 0, 2])
        invoke(panel.win, "撤销")
        self.assertEqual(panel.order.tolist(), [0, 1, 2])
        self.assertFalse(panel.keep[0])
        invoke(panel.win, "还原")
        self.assertTrue(panel.keep.all())
        invoke(panel.win, "取消")
        self.assertEqual(s.media.paths, paths)
        self.assertFalse(s.has_unsaved)
        s.replace(wf.Media(paths[:1]))
        self.wait()
        self.assertFalse(s.photo_menu_visible)
        self.assertFalse(s.sort_photos.winfo_ismapped())

    def test_reorder_recompute_maps_neutral_and_preserves_role_and_sources(self):
        s = self.s
        paths = self.photos(4)
        before = [p.read_bytes() for p in paths]
        s.replace(wf.Media(paths))
        s.vars["mode"].set("同人多图")
        s.vars["camera"].set("200,200,48,36")
        s.analyze()
        self.wait()
        s.set_neutral(1)
        s.card, s.card_name = take(1), "本地角色"
        s.vars["use_card"].set(True)
        s.parameters["strength"]._set(1.2)
        s.box, s.box_frame = (5, 4, 91, 63), 0
        s.vars["fixed"].set(True)
        self.wait()
        role = s.card
        with patch.object(s.engine, "reprojection_errors", return_value=np.array([1., 1.25, 2., 3.]),
                          create=True) as measure:
            panel = self.open_list()
        self.assertEqual(measure.call_count, 1)
        self.assertEqual(panel.table.item("1", "values")[-2:], ("有效", "1.25"))
        panel.table.selection_set("1")
        self.root.update()
        invoke(panel.win, "上移")
        panel.table.selection_set("3")
        self.root.update()
        panel.toggle()
        invoke(panel.win, "保留并重算")
        self.wait()
        self.assertEqual(s.media.paths, (paths[1], paths[0], paths[2]))
        self.assertEqual((s.first, s.last, s.frame), (0, 2, 1))
        self.assertEqual(s.vars["neutral"].get(), 0)
        self.assertIs(s.card, role)
        self.assertEqual(s.take.mode, "multi")
        self.assertEqual(s.vars["strength"].get(), 1.2)
        self.assertEqual(s.vars["camera"].get(), "")
        self.assertFalse(s.vars["fixed"].get())
        self.assertIsNone(s.box)
        self.assertIsNone(s.original_take)
        self.assertTrue(s.photos_backup.is_file())
        self.assertEqual(s.track_key, s.track.source["studio_track"])
        self.assertEqual(before, [p.read_bytes() for p in paths])
        s.import_menu.invoke("end")
        self.wait()
        self.assertEqual(s.media.paths, tuple(paths))
        self.assertEqual(s.vars["neutral"].get(), 1)
        self.assertEqual(s.vars["camera"].get(), "200,200,48,36")

    def test_click_checkbox_and_move_across_page_boundary(self):
        s = self.s
        s.replace(wf.Media(self.photos(102)))
        self.wait()
        panel = self.open_list()
        self.assertEqual(len(panel.table.get_children()), 100)
        x, y, w, h = panel.table.bbox("0", "#0")
        panel.table.event_generate("<Button-1>", x=x+w//2, y=y+h//2)
        self.root.update()
        self.assertFalse(panel.keep[0])
        invoke(panel.win, "下一页")
        self.assertEqual(panel.current, 100)
        self.assertEqual(len(panel.table.get_children()), 2)
        invoke(panel.win, "上移")
        self.assertEqual(panel.position, 99)
        self.assertEqual(panel.table.get_children()[-1], "100")
        self.assertEqual(panel.order[100], 99)
        self.assertFalse(panel.keep[0])
        invoke(panel.win, "撤销")
        self.assertEqual(panel.position, 100)
        invoke(panel.win, "全选")
        self.assertTrue(panel.keep.all())
        invoke(panel.win, "上一页")
        self.assertEqual(panel.current, 0)
        invoke(panel.win, "取消")
        self.wait()

    def test_failed_or_canceled_recompute_keeps_previous_order_and_retry(self):
        s = self.s
        s.replace(wf.Media(self.photos(3)))
        self.wait()
        old = s.media
        panel = self.open_list()
        panel.toggle()
        panel.backup.set(False)
        with patch.object(s.engine, "track", side_effect=wf.Cancelled()):
            invoke(panel.win, "保留并重算")
            self.wait()
        self.assertIs(s.media, old)
        self.assertIn("已取消", s.notice.get())
        s.restart_btn.invoke()
        self.wait()
        panel = self.popup().photo_review
        self.assertFalse(panel.keep[0])
        panel.backup.set(False)
        with patch.object(s.engine, "predict", side_effect=ValueError("无效照片")):
            invoke(panel.win, "保留并重算")
            self.wait()
        self.assertIn("无效照片", self.errors.pop())
        self.assertIs(s.media, old)
        self.assertIsNone(s.take)
        self.assertIsNone(s.photos_backup)
        s.restart_btn.invoke()
        self.wait()
        panel = self.popup().photo_review
        panel.backup.set(False)
        invoke(panel.win, "保留并重算")
        self.wait()
        self.assertEqual(s.media.paths, old.paths[1:])
        self.assertIsNone(s.photos_backup)

    def test_partial_results_and_manual_boxes_have_no_invented_error(self):
        data = take(2)
        data.valid[1] = False
        with patch.object(self.engine, "reprojection_errors", return_value=np.array([2., 3.]), create=True):
            valid, residual, _ = observations(lambda: self.engine, data, None, 5, 1, lambda *args: None)
        np.testing.assert_equal(valid, [-1, 1, 0, -1, -1])
        np.testing.assert_equal(residual, [np.nan, 2., np.nan, np.nan, np.nan])
        data.meta.clear()
        _, residual, _ = observations(lambda: self.fail("manual box"), data, None, 5, 1, lambda *args: None)
        self.assertTrue(np.isnan(residual).all())
