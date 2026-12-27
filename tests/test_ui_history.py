"""Document-level undo / redo and dirty-state interactions with the real Tk editor."""
from __future__ import annotations

import json
from types import SimpleNamespace as Event
from unittest.mock import patch

from desktop import app
from gnmstudio import api
from test_ui import TkSession, take


class TestEditHistory(TkSession):
    def load_role(self, name, value):
        card = take(1)
        card.identity[:] = value
        path = self.base / (name + ".npz")
        api.save_take(path, card)
        with patch.object(app.filedialog, "askopenfilename", return_value=str(path)):
            self.s.load_card()
        self.wait()
        return self.s.card

    def test_switch_clear_and_restore_target_with_preview_and_snapshot(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        role_a = self.load_role("甲", 0.1)
        s.checks["use_card"].invoke()
        scene = self.project()
        role_b = self.load_role("乙", 0.2)
        self.assertIsNot(role_a, role_b)
        s.clear_card()
        self.wait()
        self.assertIsNone(s.card)
        s.undo()
        self.wait()
        self.assertIs(s.card, role_b)
        self.assertTrue(s.vars["use_card"].get())
        self.assertEqual(s.card_label.get(), "乙.npz")
        self.assertAlmostEqual(float(s.edited(s.controls()).identity[0, 0]), 0.2)
        s.undo()
        self.wait()
        self.assertIs(s.card, role_a)
        self.assertEqual(s.card_name, "甲.npz")
        self.assertFalse(s.vars["use_card"].get())
        self.assertFalse(s.has_unsaved)
        s.redo()
        self.wait()
        self.assertIs(s.card, role_b)
        self.assertTrue(s.has_unsaved)
        s.redo()
        self.wait()
        self.assertIsNone(s.card)
        self.assertEqual(s.card_label.get(), "未指定目标角色")
        self.assertEqual(s.doc_path, scene)
        self.assertFalse(any(k.startswith("_") for k in json.loads(scene.read_text("utf8"))["state"]))

    def test_save_role_is_undoable_without_removing_the_saved_file(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        path = self.base / "新卡.npz"
        with patch.object(app.filedialog, "asksaveasfilename", return_value=str(path)):
            s.save_card()
        self.wait()
        selected = s.card
        self.assertTrue(s.has_unsaved)
        s.undo()
        self.wait()
        self.assertIsNone(s.card)
        self.assertTrue(path.exists())
        s.redo()
        self.assertIs(s.card, selected)
        self.wait()

    def test_loading_a_target_before_any_media_does_not_prompt_for_unsaveable_project(self):
        s = self.s
        role = self.load_role("目标", .2)
        with patch.object(app.messagebox, "askyesnocancel", return_value=None) as confirm:
            s.import_media(files=self.photos(1))
        self.wait()
        confirm.assert_not_called()
        self.assertIs(s.card, role)
        self.assertIsNotNone(s.media)

    def test_click_without_dragging_does_not_drop_redo_or_create_a_fake_step(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        s.parameters["yaw"]._set(45.)
        s.undo()
        self.wait()
        self.assertTrue(s.future)
        event = Event(x=60, y=60)
        s.start_drag(event)
        s.end_drag(event)
        self.wait()
        self.assertTrue(s.future)
        self.assertFalse(s.history)
        s.redo()
        self.assertEqual(s.vars["yaw"].get(), 45.)
        self.wait()

    def test_layer_and_current_frame_are_not_undone_with_an_edit(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        s.parameters["yaw"]._set(25.)
        s.layer("深度")
        s.seek(4)
        self.wait()
        s.undo()
        self.wait()
        self.assertEqual(s.vars["view"].get(), "深度")
        self.assertEqual(s.frame, 4)
        self.assertEqual(s.vars["yaw"].get(), 0)
        s.redo()
        self.assertEqual(s.vars["view"].get(), "深度")

    def test_dirty_state_tracks_checkpoint_without_hiding_new_analysis(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        s.parameters["strength"]._set(1.27)
        self.project()
        s.checks["mirror"].invoke()
        self.assertTrue(s.has_unsaved)
        s.undo()
        self.assertFalse(s.has_unsaved)
        self.assertFalse(s.document.get().startswith("●"))
        s.redo()
        self.assertTrue(s.has_unsaved)
        s.undo()
        s.refine()
        self.wait()
        s.parameters["strength"]._set(1.01)
        s.undo()
        self.wait()
        self.assertTrue(s.has_unsaved)
        self.assertIsNotNone(s.original_take)

    def test_noop_reset_keeps_redo_and_checkpoint(self):
        s = self.s
        s.replace(None, take())
        self.wait()
        self.project()
        s.checks["mirror"].invoke()
        s.undo()
        s.reset()
        self.assertTrue(s.future)
        self.assertFalse(s.has_unsaved)
        s.redo()
        self.assertTrue(s.vars["mirror"].get())
        self.wait()
