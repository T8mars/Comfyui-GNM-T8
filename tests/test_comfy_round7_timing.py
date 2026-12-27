"""Timing and edit provenance through the same public nodes used in a graph."""

import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest

if __package__:
    from ._contexts import TestCase
else:
    from _contexts import TestCase
from unittest.mock import patch

import numpy as np

from ComfyUI_GNM import host, nodes
from gnmstudio import takes


HAS_MEDIA = all(importlib.util.find_spec(name) for name in ("av", "torch"))


class NodeTiming(TestCase):
    def setUp(self):
        self.enterContext(patch.object(host, "interrupt"))
        track = takes.blank(5, 64, 32, 10., mode="video")
        track.valid[:] = True
        track.times[:] = [0., .04, .19, .26, .4]
        self.params = takes.initialize(track, np.eye(3))

    def test_legacy_take_nested_range_keeps_ordinal_and_next_pts(self):
        first, *_ = nodes.GNMTakeRange.run(self.params, start=1)
        second, _, frames, _, report = nodes.GNMTakeRange.run(first, start=1, stop=3)
        summary = json.loads(report)
        self.assertEqual((frames, second.first_frame, summary["first_frame"]), (2, 2, 2))
        self.assertAlmostEqual(summary["duration_s"], .4 - .19)
        self.assertAlmostEqual(summary["end_timestamp_s"], .4)
        self.assertNotIn("source_first_frame", self.params.meta)

    @unittest.skipUnless(HAS_MEDIA, "requires the native video adapters")
    def test_gap_only_edit_is_not_offered_as_original_shot_for_repair(self):
        self.params.valid[1] = False
        self.params.expression[2, 0] = .95
        edited, = nodes.GNMEditRetarget.run(self.params, gap=1)
        self.assertTrue(edited.interpolated[1])
        self.assertTrue(edited.meta.get("edited"))
        self.assertAlmostEqual(edited.expression[1, 0], .2)
        self.assertFalse(self.params.valid[1])
        self.assertFalse(self.params.meta.get("edited"))
        with self.assertRaisesRegex(ValueError, "未编辑"):
            nodes.GNMAnalyzeVideo.run(None, None, repair_take=edited, box="4,4,28,28")

    @unittest.skipUnless(HAS_MEDIA, "requires the native video adapters")
    def test_saved_take_without_end_marker_has_same_duration_in_report_and_mp4(self):
        from ComfyUI_GNM import video

        # The recorded hold is meaningful even if a legacy writer omitted the
        # optional source_last_time_seconds. No connected VIDEO can supply it.
        self.params.meta["source_last_duration_seconds"] = .25
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        takes.save_take(root / "take.npz", self.params)
        loaded = takes.load_take(root / "take.npz")
        selected, _, _, _, report = nodes.GNMTakeRange.run(loaded)
        self.assertAlmostEqual(json.loads(report)["duration_s"], .65)
        pixels = np.zeros((32, 64, 3), np.uint8)
        engine = types.SimpleNamespace(render=lambda *args, **kw: (pixels, None))
        result = video.render_video(root / "out.mp4", engine, selected, lambda *a: None)
        self.assertAlmostEqual(result["seconds"], json.loads(report)["duration_s"], places=5)

    @unittest.skipUnless(HAS_MEDIA, "requires the native video adapters")
    def test_explicit_source_and_stale_or_invalid_terminal_metadata(self):
        from ComfyUI_GNM import video

        self.params.meta.update(source_last_time_seconds=1., source_last_duration_seconds=.25)
        for tail, expected in ((None, .50), (.08, .48)):
            _, tick, pts = video._timeline(self.params, tail)
            self.assertAlmostEqual(float(int(pts[-1]) * tick), expected)
        self.params.meta.update(source_last_time_seconds=.4, source_last_duration_seconds=True)
        for fn in (video._timeline, nodes.GNMTakeRange.run):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(ValueError, "末帧"):
                fn(self.params)


if __name__ == "__main__":
    unittest.main()
