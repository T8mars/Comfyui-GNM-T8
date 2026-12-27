"""Timecode input must use the visible clock, including source offsets and VFR."""
from __future__ import annotations

from types import SimpleNamespace as Event
import unittest

import numpy as np

from desktop import components, workflow as wf
from test_ui import TkSession, take


class TestClock(unittest.TestCase):
    def test_clip_clock_uses_own_origin_and_visible_intervals(self):
        clock = [10.2, 10.38, 10.4, 10.58, 10.6, 10.7]
        def find(text):
            return wf.clock_frame(text, 120, 124, lambda i: clock[i - 120])
        for s, expected in [("10.2", 120), ("00:10.379", 120), ("00:10.38", 121),
                            ("00:00:10.40", 122), ("00：10，58", 123), ("10.699", 124)]:
            self.assertEqual(find(s), expected)
        for s in ("10.199", "10.7", "10:60", "0:66:01", "-0.4", "10.2345", "nan",
                  "1e2", "", "0:0:0:0", "10.2.3", "Infinity", "十", "1" * 4500):
            with self.subTest(text=s[:35]), self.assertRaises(ValueError):
                find(s)

    def test_clock_roundtrip_for_ntsc_does_not_scan_whole_video(self):
        fps = 30000 / 1001
        count = 0
        def time(i):
            nonlocal count
            count += 1
            return i / fps
        for frame in (0, 1, 2, 19, 44, 1234, 99999, 360001, 1200000, 1999999):
            count = 0
            display = components.clock(frame / fps, 1.)
            self.assertEqual(wf.clock_frame(display, 0, 1999999, time), frame)
            self.assertLessEqual(count, 24)

    def test_stale_tail_metadata_cannot_stretch_video(self):
        value = take(3)
        value.meta.update(source_last_duration_seconds=1.2, source_last_time_seconds=20.)
        self.assertIsNone(wf.movie_clock(value, 0, 2))
        self.assertAlmostEqual(wf.frame_seconds(value, 3), .25)
        value.meta["source_last_time_seconds"] = value.times[2]
        self.assertAlmostEqual(wf.frame_seconds(value, 3), value.times[2] + 1.2)
        value.meta.pop("source_last_time_seconds")
        self.assertAlmostEqual(wf.frame_seconds(value, 3), value.times[2] + 1.2)


class TestTimeEntry(TkSession):
    def test_vfr_timestamp_jump_relative_frames_escape_and_feedback(self):
        s = self.s
        data = take(5)
        data.times[:] = np.array([10.20, 10.38, 10.4, 10.58, 10.6])
        data.meta.update(source_first_frame=120, source_last_duration_seconds=.1)
        s.replace(None, data, offset=120)
        self.wait()
        s.toggle_play()
        s.focus_clock()
        self.root.update()
        self.assertFalse(s.playing)
        self.assertTrue(s.time_box.selection_present())
        s.clock.set("00:10.39")
        s.goto(Event(widget=s.time_box))
        self.assertEqual(s.frame, 121)
        self.assertEqual(s.clock.get(), "00:10.380")
        for text, result in (("+2", 123), ("-3", 120), ("124", 123), ("00:10.400", 122)):
            s.frame_input.set(text)
            s.goto(Event(widget=s.jump))
            self.assertEqual(s.frame, result)
        s.frame_input.set("-10")
        s.goto(Event(widget=s.jump))
        self.assertIn("超出范围", s.notice.get())
        self.assertEqual(s.frame, 122)
        s.clock.set("12:75")
        s.goto(Event(widget=s.time_box))
        self.assertIn("59", s.notice.get())
        self.assertEqual(s.clock.get(), "00:10.400")
        s.focus_clock()
        s.clock.set("10.2")
        s.cancel_position()
        self.assertEqual(s.clock.get(), "00:10.400")
        self.assertFalse(s.has_unsaved)
        self.assertFalse(s.history)
        self.wait()

    def test_time_entry_keyboard_commits_and_escape_does_not_seek(self):
        s = self.s
        s.replace(None, take(48))
        self.wait()
        s.canvas.focus_force()
        self.root.update()
        s.canvas.event_generate("<Control-g>")
        self.root.update()
        self.assertIs(self.root.focus_get(), s.time_box)
        s.time_box.delete(0, "end")
        s.time_box.insert(0, "1.5")
        s.time_box.event_generate("<Return>")
        self.wait()
        self.assertEqual(s.frame, 18)
        s.focus_clock()
        self.root.update()
        s.clock.set("2.5")
        s.time_box.event_generate("<Escape>")
        self.root.update()
        self.assertEqual(s.frame, 18)
        self.assertEqual(s.clock.get(), "00:01.500")
        self.assertIs(self.root.focus_get(), s.canvas)
