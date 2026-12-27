"""Local-only snapshot navigation and save-as, exercised against the real Tk app."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
import tkinter as tk
from unittest.mock import patch

from desktop import app, projects
from test_ui import TkSession, take, descendants, invoke


class TestProjects(TkSession):
    def finish(self, browser):
        stop = time.monotonic()+6
        while self.s.inspections and time.monotonic()<stop:
            self.root.update()
            time.sleep(.012)
        self.root.update()
        self.assertFalse(self.s.inspections)
        if browser.pop.winfo_exists():
            self.assertFalse(browser.loading)

    def test_save_as_same_name_select_and_reopen(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        pop = s.name_project()
        field = next(descendants(pop, tk.Entry))
        field.delete(0, "end")
        field.insert(0, "    ")
        self.assertEqual(str(next(b for b in descendants(pop, tk.Button)
                              if b.cget("text").strip() == "保存快照")["state"]), "disabled")
        field.delete(0, "end")
        field.insert(0, "镜头 01/微笑")
        invoke(pop, "保存快照")
        self.wait()
        path = s.doc_path
        self.assertEqual(s.snapshot_name, "镜头 01_微笑")
        self.assertEqual(path.parent.parent, Path(s.cfg["project"]))
        self.assertTrue(path.parent.name.startswith("镜头 01_微笑_"))
        initial = path.read_bytes()
        s.parameters["yaw"]._set(16.)
        current = self.project()
        self.assertNotEqual(path, current)
        self.assertEqual(path.read_bytes(), initial)
        self.assertTrue(current.parent.name.startswith("镜头 01_微笑_"))
        s.replace(None, take(3))
        self.assertFalse(s.snapshot_name)
        browser = s.browse_projects()
        self.finish(browser)
        self.assertEqual(len(browser.items), 2)
        self.assertEqual(browser.selected().path, current)
        self.assertIn("1–8", browser.detail_text())
        browser.query.set("01 三维")
        self.assertEqual(len(browser.filtered), 2)
        browser.reveal_selected()
        app.folder.assert_called_once_with(current.parent)
        browser.open()
        self.wait()
        self.assertEqual(s.doc_path, current)
        self.assertEqual(s.vars["yaw"].get(), 16.)
        self.assertEqual(s.snapshot_name, "镜头 01_微笑")
        self.assertFalse(s.has_unsaved)
        # A previous named save is a distinct, unmodified snapshot.
        s.open_project(path)
        self.wait()
        self.assertEqual(s.vars["yaw"].get(), 0.)


    def test_project_name_preserves_display_punctuation_and_rejects_silent_truncation(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        name = "对白 · 镜头 3（甲）"
        pop = s.name_project()
        field = next(descendants(pop, tk.Entry))
        save = next(b for b in descendants(pop, tk.Button) if b.cget("text").strip() == "保存快照")
        field.delete(0, "end")
        field.insert(0, "长"*49)
        self.assertEqual(save["state"], "disabled")
        field.delete(0, "end")
        field.insert(0, "  " + name + "  ")
        save.invoke()
        self.wait()
        scene = s.doc_path
        self.assertEqual(s.snapshot_name, name)
        self.assertIn(name, s.document.get())
        self.assertEqual(scene.parent.parent, Path(s.cfg["project"]))
        self.assertTrue(scene.parent.name.startswith("对白 _ 镜头 3_甲__"))
        s.replace(None, take(3))
        browser = s.browse_projects()
        self.finish(browser)
        browser.query.set(name)
        self.assertEqual(len(browser.filtered), 1)
        self.assertEqual(browser.selected().label, name)
        browser.open()
        self.wait()
        self.assertEqual(s.snapshot_name, name)
        self.assertEqual(s.doc_path, scene)
        new = self.project()
        self.assertNotEqual(new, scene)
        self.assertEqual(s.snapshot_name, name)
        self.assertEqual(app.wf.snapshot_title("../旧盘\\照片:甲"), ".._旧盘_照片_甲")

    def test_directory_excludes_scratch_and_nested_files_and_never_probes_sources(self):
        base = Path(self.s.cfg["project"])
        paths = ["current", ".gnm-temp/content", ".gnm-other", "sub/nested", "bad", "large"]
        for name in paths:
            p = base / name / "scene.json"
            p.parent.mkdir(parents=True)
            if name == "bad":
                p.write_text("{not json", encoding="utf8")
            elif name == "large":
                p.write_bytes(b" " * (projects._SUMMARY_LIMIT + 1))
            else:
                p.write_text(json.dumps(dict(format="gnm-studio", version=1, state={"card_name":"甲"},
                                             sources=["../missing/ABC.mov"], contents=["take","card"])), "utf8")
        with patch.object(app.wf, "Media", side_effect=AssertionError("decoded a source")):
            b = self.s.browse_projects()
            self.finish(b)
            self.assertEqual(len(b.items), 3)
            b.query.set("abc 甲")
            self.assertEqual(b.selected().label, "current")
            b.query.set("bad")
            b.open()
            self.assertTrue(b.pop.winfo_exists())
            self.assertEqual(str(b.choose["state"]), "disabled")
            b.query.set("large")
            self.assertEqual(b.selected().kind, "大型工程")
            b.query.set("没有结果")
            self.assertFalse(b.table.get_children())
            self.assertEqual(str(b.folder["state"]), "disabled")
            b.clear_search()
            self.assertEqual(len(b.filtered), 3)
            b.pop.destroy()
        self.assertFalse(self.s.has_unsaved)

    def test_search_all_photo_names_full_role_and_filename_without_reading_media(self):
        scene = Path(self.s.cfg["project"]) / "合拍" / "scene.json"
        scene.parent.mkdir()
        names = ["../相册路径/" + "肖像"*33 + "近景.JPG", r"..\相册路径\反拍.png", "../其他/逆光_尾图.HEIC"]
        scene.write_text(json.dumps(dict(
            format="gnm-studio", version=1, state={"card_name": "笑"*41 + "主角A"},
            sources=names, contents=["take", "card"])), "utf8")
        with patch.object(app.wf, "Media", side_effect=AssertionError("accessed offline media")):
            b = self.s.browse_projects()
            self.finish(b)
            for query in ("近景.jpg", "反拍", "逆光_尾图.heic", "主角a", "反拍 尾图 三维 主角A"):
                with self.subTest(query=query):
                    b.query.set(query)
                    self.assertEqual([s.path for s in b.filtered], [scene])
                    self.assertIn(query.split()[0].casefold(), b.detail_text().splitlines()[0].casefold())
            b.query.set("相册路径")
            self.assertFalse(b.filtered)
            b.clear_search()
            self.assertIn("3 张", b.detail_text())
            b.pop.destroy()

    def test_search_ignores_malformed_additional_source_without_losing_other_projects(self):
        root = Path(self.s.cfg["project"])
        for name, last in (("有效", "侧面.png"), ("异常", {})):
            scene = root / name / "scene.json"
            scene.parent.mkdir()
            scene.write_text(json.dumps(dict(format="gnm-studio", version=1, state={},
                                             sources=["正面.png", last], contents=[])), "utf8")
        b = self.s.browse_projects()
        self.finish(b)
        b.query.set("异常")
        self.assertIsNotNone(b.selected())
        self.assertTrue(b.selected().problem)
        self.assertEqual(str(b.choose["state"]), "disabled")
        b.query.set("侧面")
        self.assertEqual(b.selected().path.parent.name, "有效")
        self.assertEqual(str(b.choose["state"]), "normal")
        b.pop.destroy()

    def test_keyboard_and_pagination_do_not_load_unselected_files(self):
        base = Path(self.s.cfg["project"])
        for i in range(projects._PAGE+3):
            folder = base / f"测试_{i:04}"
            folder.mkdir()
            p = folder / "scene.json"
            p.write_text(json.dumps(dict(format="gnm-studio", version=1, state={},
                                         sources=["test.mov"], contents=["track"])), "utf8")
            os.utime(p, (1600000000+i,)*2)
        self.s.canvas.focus_force()
        self.root.update()
        self.s.canvas.event_generate("<Control-p>")
        pop = self.popup()
        end = time.monotonic()+4
        while self.s.inspections and time.monotonic()<end:
            self.root.update()
            time.sleep(.01)
        self.root.update()
        table = next(descendants(pop, projects.ttk.Treeview))
        self.assertEqual(len(table.get_children()), projects._PAGE)
        invoke(pop, "下一页")
        self.assertEqual(len(table.get_children()), 3)
        invoke(pop, "上一页")
        self.assertEqual(len(table.get_children()), projects._PAGE)
        pop.destroy()
        self.assertIsNone(self.s.doc_path)
        self.assertFalse(self.s.has_unsaved)

    def test_close_before_scan_then_refresh_and_empty(self):
        started, stop = threading.Event(), threading.Event()
        def blocked(directory, cancel):
            started.set()
            stop.wait(3)
            return []
        with patch.object(projects, "scan", side_effect=blocked):
            b = self.s.browse_projects()
            self.assertTrue(started.wait(2))
            b.pop.destroy()
            stop.set()
            self.finish(b)
            self.assertTrue(b.stopped.is_set())
        b = self.s.browse_projects()
        self.finish(b)
        self.assertEqual(str(b.choose["state"]), "disabled")
        self.assertIn("暂无快照", b.result.cget("text"))
        with patch.object(projects, "scan", side_effect=OSError("cannot list")):
            b.refresh()
            self.finish(b)
        self.assertIn("无法读取", b.result.cget("text"))
        b.pop.destroy()

    def test_named_write_failure_never_changes_name_or_claims_saved(self):
        s = self.s
        s.replace(None, take())
        s.save_project(name="上次成功")
        self.wait()
        saved = s.doc_path
        s.parameters["strength"]._set(.44)
        with patch.object(s, "write_project", side_effect=OSError("full volume")):
            s.save_project(name="尝试新名")
            self.wait()
        self.assertEqual(self.errors.pop(), "full volume")
        self.assertEqual((s.doc_path, s.snapshot_name, s.has_unsaved), (saved, "上次成功", True))
        s.retry()
        self.wait()
        self.assertEqual(s.snapshot_name, "尝试新名")
        self.assertNotEqual(s.doc_path, saved)
        self.assertFalse(s.has_unsaved)

    def test_save_before_switch_uses_selected_path_once_and_preserves_edits(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        current = self.project()
        s.parameters["yaw"]._set(27.)
        with patch.object(app.messagebox, "askyesnocancel", return_value=True) as prompt, \
             patch.object(app.filedialog, "askopenfilename", return_value=str(current)) as picker:
            s.open_project()
            self.wait()
        prompt.assert_called_once()
        picker.assert_called_once()
        self.assertEqual(s.doc_path, current)
        self.assertEqual(s.vars["yaw"].get(), 0.)
        saved, = [p for p in Path(s.cfg["project"]).glob("*/scene.json") if p != current]
        self.assertEqual(json.loads(saved.read_text("utf8"))["state"]["yaw"], 27.)
        self.assertFalse(s.has_unsaved)
        self.assertFalse(s.busy)

    def test_failed_save_or_cancel_never_continues_a_switch(self):
        s = self.s
        original = take()
        s.replace(None, original)
        self.wait()
        s.parameters["yaw"]._set(12.)
        files = self.photos(2)
        with patch.object(app.messagebox, "askyesnocancel", return_value=True) as confirm, \
             patch.object(app.filedialog, "askopenfilenames", return_value=[]):
            s.import_media()
        confirm.assert_not_called()
        with patch.object(app.messagebox, "askyesnocancel", return_value=None):
            s.import_media(files=files)
        self.assertFalse(s.busy)
        with patch.object(app.messagebox, "askyesnocancel", return_value=True), \
             patch.object(s, "write_project", side_effect=OSError("offline disk")):
            s.import_media(files=files)
            self.wait()
        self.assertEqual(self.errors.pop(), "offline disk")
        self.assertIs(s.take, original)
        self.assertTrue(s.has_unsaved)
        self.assertEqual(s.vars["yaw"].get(), 12.)
        self.assertFalse(s.closing)
        with patch.object(app.messagebox, "askyesnocancel", return_value=False):
            s.import_media(files=files)
            self.wait()
        self.assertIsNone(s.take)
        self.assertEqual(len(s.media), 2)
        self.assertFalse(s.has_unsaved)

    def test_pick_save_on_exit_does_not_close_after_io_error(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        s.parameters["yaw"]._set(12.)
        with patch.object(app.messagebox, "askyesnocancel", return_value=True), \
             patch.object(s, "write_project", side_effect=OSError("save failed")):
            s.close()
            self.wait()
        self.assertEqual(self.errors.pop(), "save failed")
        self.assertTrue(s.has_unsaved)
        self.assertFalse(s.closing)
        self.assertIsNone(s.doc_path)
        with patch.object(app.messagebox, "askyesnocancel", return_value=True):
            s.close()
            end = time.monotonic() + 4
            while not s.closing and time.monotonic() < end:
                self.root.update()
                time.sleep(.005)
        self.assertTrue(s.closing)
        self.assertFalse(s.has_unsaved)
        self.assertEqual(json.loads(s.doc_path.read_text("utf8"))["state"]["yaw"], 12.)

    def test_combo_shortcuts_and_cancel_during_save_confirmation(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        s.parameters["pitch"]._set(19.)
        s.view_picker.focus_force()
        self.root.update()
        s.view_picker.event_generate("<Control-z>")
        self.root.update()
        self.assertEqual(s.vars["pitch"].get(), 0.)
        s.view_picker.event_generate("<Control-y>")
        self.root.update()
        self.assertEqual(s.vars["pitch"].get(), 19.)
        files = self.photos(2)
        before = s.take
        def confirm(*args, **kwargs):
            self.wait()
            self.assertIs(s.take, before)
            self.assertTrue(s.doc_path.is_file())
            return False
        with patch.object(app.messagebox, "askyesnocancel", return_value=True), \
                patch.object(app.messagebox, "askyesno", side_effect=confirm):
            s.import_media(files=files)
            s.close()
            self.wait()
        self.assertIsNone(s.take)
        self.assertEqual(len(s.media), 2)
        self.assertFalse(s.closing)
        self.assertFalse(s.has_unsaved)
