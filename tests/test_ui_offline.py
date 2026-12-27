"""Recover relocated shots before analysis and keep the layer menus executable."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from PIL import Image

from desktop import app, workflow as wf
from test_ui import TkSession, take


class TestOfflineWorkflow(TkSession):
    def save_raw(self, count=3):
        paths = self.photos(count)
        Image.new("RGB", (96, 72), (80, 70, 60)).save(paths[-1])
        s = self.s
        s.replace(wf.Media(paths))
        s.seek(count-1)
        s.box = (4, 6, 59, 68)
        s.box_frame = s.frame
        s.vars["yaw"].set(14.)
        self.wait()
        project = self.project()
        current = take()
        s.replace(None, current)
        self.wait()
        return paths, project, current

    def test_raw_moved_directory_recovered_from_one_file_and_saved_to_a_new_snapshot(self):
        s = self.s
        paths, project, current = self.save_raw()
        old = project.read_bytes()
        moved = self.base / "素材 库"
        moved.mkdir()
        files = [p.rename(moved / p.name) for p in paths]
        with patch.object(app.filedialog, "askopenfilenames", return_value=[files[1]]) as choose:
            s.open_project(project)
            self.wait()
        choose.assert_called_once()
        self.assertEqual([Path(p) for p in s.media.paths], files)
        self.assertEqual((s.frame, s.first, s.last), (2, 0, 2))
        self.assertEqual(s.box, (4, 6, 59, 68))
        self.assertEqual(s.vars["yaw"].get(), 14.)
        self.assertTrue(s.has_unsaved)
        new = self.project()
        self.assertNotEqual(new, project)
        self.assertEqual(old, project.read_bytes())
        with patch.object(app.filedialog, "askopenfilenames") as choose:
            s.open_project(new)
            self.wait()
        choose.assert_not_called()
        self.assertFalse(s.has_unsaved)
        self.assertEqual([Path(p) for p in s.media.paths], files)

    def test_raw_separate_photo_folders_relink_from_single_new_folder_in_original_order(self):
        s = self.s
        ordered = []
        for n in (2, 0, 1):
            photo = self.base / f"旧相册{n}" / f"原片{n}.png"
            photo.parent.mkdir()
            Image.new("RGB", (96, 72), (80, 70, 60+n)).save(photo)
            ordered.append(photo)
        s.replace(wf.Media(ordered))
        self.wait()
        project = self.project()
        previous = take()
        s.replace(None, previous)
        self.wait()
        moved = self.base / "新相册"
        moved.mkdir()
        files = [x.rename(moved / x.name) for x in ordered]
        intact = files[-1].read_bytes()
        Image.new("RGB", (96, 72), (88, 70, 60)).save(files[-1])
        with patch.object(app.filedialog, "askopenfilenames", return_value=[files[1]]):
            s.open_project(project)
            self.wait()
            self.assertIs(s.take, previous)
            self.assertIn("内容或顺序", self.errors.pop())
            files[-1].write_bytes(intact)
            s.open_project(project)
            self.wait()
        self.assertEqual(list(s.media.paths), files)
        self.assertTrue(s.has_unsaved)

    def test_ambiguous_matching_names_require_complete_selection(self):
        paths = [self.base / n / "头像.png" for n in ("甲", "乙")]
        selected = [self.base / "新位置" / "头像.png"]
        spec = dict(photo_order_sha256="a"*64)
        with self.assertRaisesRegex(ValueError, "同名"):
            wf.relink_paths(selected, (paths, spec))
        self.assertEqual(wf.relink_paths(selected, (paths, {})), selected)
        self.assertEqual(wf.relink_paths(paths, (paths, spec)), paths)

    def test_raw_missing_photo_cancel_and_reject_wrong_content_keep_workspace(self):
        s = self.s
        paths, project, current = self.save_raw()
        renamed = paths[-1].rename(self.base / "原片.png")
        with patch.object(app.filedialog, "askopenfilenames", return_value=()) as choose:
            s.open_project(project)
            self.wait()
        choose.assert_called_once()
        self.assertIs(s.take, current)
        with patch.object(app.filedialog, "askopenfilenames", return_value=[paths[0]]) as choose:
            s.open_project(project)
            self.wait()
        self.assertIn("内容或顺序", self.errors.pop())
        self.assertIs(s.take, current)
        with patch.object(app.filedialog, "askopenfilenames", return_value=[renamed]):
            s.open_project(project)
            self.wait()
        self.assertEqual(s.media.paths[-1], renamed)

    def test_raw_changed_in_place_can_be_restored_by_an_intact_copy(self):
        s = self.s
        paths, project, _ = self.save_raw(1)
        old = paths[0].rename(self.base / "旧版.png")
        Image.new("RGB", (96, 72), (0, 2, 0)).save(paths[0])
        with patch.object(app.filedialog, "askopenfilenames", return_value=[old]):
            s.open_project(project)
            self.wait()
        self.assertIsNotNone(s.media)
        self.assertEqual(s.media.paths[0], old)
        self.assertTrue(s.has_unsaved)

    def test_only_applicable_layers_offline_track_preview_and_relink(self):
        s = self.s
        paths = self.photos(3)
        s.replace(wf.Media(paths))
        self.wait()
        self.assertEqual(tuple(s.view_picker["values"]), ("原图",))
        s.analyze(True)
        self.wait()
        self.assertEqual(tuple(s.view_picker["values"]), ("原图", "关键点"))
        project = self.project()
        renamed = paths[1].rename(self.base / "改名.png")
        s.open_project(project)
        self.wait()
        self.assertIsNone(s.media)
        self.assertIsNone(s.preview_error)
        self.assertEqual(s.layer_info.get(), "离线跟踪")
        self.assertEqual(tuple(s.view_picker["values"]), ("关键点",))
        self.assertEqual(s.current_image.size, (96, 72))
        self.assertGreater(max(s.current_image.getextrema()[1]), 100)
        s.import_media(relink=True, files=[renamed])
        self.wait()
        self.assertEqual(tuple(s.view_picker["values"]), ("原图", "关键点"))
        self.assertNotIn("离线", s.layer_info.get())
        s.analyze()
        self.wait()
        self.assertEqual(tuple(s.view_picker["values"]), ("原图", *wf.VIEWS))
        self.assertEqual(tuple(s.output_view["values"]), tuple(wf.VIEWS))
        s.replace(None, take())
        self.wait()
        for menu in (s.view_picker, s.output_view):
            self.assertNotIn("原图", menu["values"])
            self.assertNotIn("叠加", menu["values"])
            self.assertIn("白模", menu["values"])
