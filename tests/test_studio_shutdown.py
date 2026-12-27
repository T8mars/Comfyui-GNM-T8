"""Headless shutdown policy. Run tools/verify_studio_shutdown.py for the Windows test."""
from __future__ import annotations

import queue
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from desktop import app


class ShutdownState(unittest.TestCase):
    def setUp(self):
        s = self.s = app.Studio.__new__(app.Studio)
        s.root, s.worker = Mock(), Mock()
        s.worker.events = queue.SimpleQueue()
        s.busy = s.cancellable = s.closing = s.playing = s.previewing = False
        s.preview_wanted = s.has_unsaved = False
        s.pending_save = s.preview_job = s.play_job = s.body_editor = None
        s.inspections = 0
        s.media, s.engine, s.play = Mock(), Mock(), Mock()
        s.commit_field = Mock()
        prompts = patch.object(app.messagebox, "askyesno", return_value=False)
        self.ask = prompts.start()
        self.addCleanup(prompts.stop)

    def test_idle_close_is_idempotent_and_releases_in_poll(self):
        s = self.s
        s.preview_job = "pending"
        s.close()
        s.close()
        self.ask.assert_not_called()
        s.commit_field.assert_called_once()
        s.root.after_cancel.assert_called_once_with("pending")
        s.root.destroy.assert_not_called()
        s.poll()
        for resource in (s.media, s.engine, s.worker):
            resource.close.assert_called_once()
        s.root.destroy.assert_called_once()
        s.root.after.assert_not_called()

    def test_inspection_and_preview_hold_resources_until_complete(self):
        s = self.s
        s.inspections = 1
        s.previewing = True
        s.close()
        s.poll()
        s.previewing = False
        s.poll()
        s.root.destroy.assert_not_called()
        s.media.close.assert_not_called()
        s.inspections = 0
        s.poll()
        s.root.destroy.assert_called_once()

    def test_dirty_document_and_body_can_each_veto_exit(self):
        s = self.s
        s.has_unsaved = True
        body = s.body_editor = SimpleNamespace(win=Mock(), close=Mock(return_value=False))
        with patch.object(app.messagebox, "askyesnocancel", side_effect=[None, False]) as choices:
            s.close()
            self.assertFalse(s.closing)
            body.close.assert_not_called()
            s.close()
        self.assertEqual(choices.call_count, 2)
        body.close.assert_called_once()
        self.assertFalse(s.closing)
        s.root.destroy.assert_not_called()

    def test_cancelled_exit_does_not_cancel_background_work(self):
        s = self.s
        s.busy = s.cancellable = True
        s.close()
        s.worker.cancel.set.assert_not_called()
        self.assertFalse(s.closing)

    def test_confirmed_exit_can_be_revoked_during_pending_save(self):
        s = self.s
        pending = s.pending_save = app.PendingSave()
        s.busy = s.has_unsaved = True
        self.ask.side_effect = [True, False]
        s.close()
        self.assertTrue(pending.exit_requested)
        s.close()
        self.assertFalse(pending.exit_requested)
        self.assertFalse(s.closing)
        s.worker.cancel.set.assert_not_called()

    def test_save_can_finish_during_confirmation(self):
        for success in (False, True):
            with self.subTest(success=success):
                s = self.s
                s.busy = s.has_unsaved = True
                pending = s.pending_save = app.PendingSave()

                def answer(*args, **kwargs):
                    pending.saved = success
                    s.pending_save = None
                    s.busy = False
                    s.has_unsaved = not success
                    return True

                self.ask.side_effect = answer
                s.close()
                self.assertEqual(s.closing, success)
                self.assertEqual(s.has_unsaved, not success)
        self.assertEqual(self.ask.call_count, 2)


if __name__ == "__main__":
    unittest.main()
