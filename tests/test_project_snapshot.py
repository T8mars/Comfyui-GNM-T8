"""Projects retain the relationship between paired tracks and their snapshots."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from desktop import workflow as wf
from gnmstudio import api
from test_reliability import track, take


class TestSnapshot(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="GNM 快照 ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def save(self):
        return wf.save_project(self.root, "中文样本", None, take(), take(1), {}, api, original=take())

    def test_other_valid_snapshot_with_same_clock_is_detected(self):
        for name in ("card", "original", "take", "track"):
            with self.subTest(name=name):
                if name == "track":
                    p = wf.save_project(self.root, "跟踪", None, None, None, {}, api, track=track())
                    item = track()
                    item.points[0] += 1
                    api.save_track(p.parent/"track.npz", item)
                else:
                    p = self.save()
                    item = take(1 if name == "card" else 5)
                    item.expression[:, 1] += 1
                    api.save_take(p.parent/(name+".npz"), item)
                with self.assertRaisesRegex(ValueError, name+".npz"):
                    wf.open_project(p, api, allow_offline=True)

    def test_legacy_snapshot_without_digests_still_opens(self):
        p = self.save()
        doc = json.loads(p.read_text("utf8"))
        doc.pop("content_sha256", None)
        p.write_text(json.dumps(doc), "utf8")
        _, current, card, base, _, _ = wf.open_project(p, api)
        self.assertEqual((len(current), len(card), len(base)), (5, 1, 5))
        np.testing.assert_array_equal(base.expression, current.expression)

    def test_broken_digest_or_repeated_entries_cannot_disable_check(self):
        p = self.save()
        doc = json.loads(p.read_text("utf8"))
        for altered in (dict(content_sha256={}), dict(content_sha256=None),
                        dict(contents=["take", "take", "card", "original"]),
                        dict(content_sha256={"take": 0, "card": 0, "original": 0})):
            with self.subTest(altered=altered):
                p.write_text(json.dumps(dict(doc, **altered)), "utf8")
                with self.assertRaises(ValueError):
                    wf.open_project(p, api)

    def test_old_snapshots_still_check_shot_boundaries(self):
        p = self.save()
        doc = json.loads(p.read_text("utf8"))
        doc.pop("content_sha256", None)
        p.write_text(json.dumps(doc), "utf8")
        wrong = take()
        wrong.shots[3:] = 1
        api.save_take(p.parent/"original.npz", wrong)
        with self.assertRaisesRegex(ValueError, "时间线|镜头"):
            wf.open_project(p, api)

    def test_interrupted_save_does_not_leave_partial_snapshot(self):
        original = self.save()
        untouched = {p: p.read_bytes() for p in original.parent.iterdir() if p.is_file()}
        def broken(path, item):
            path.write_bytes(b"partial")
            raise OSError("disk full")
        with patch.object(api, "save_take", side_effect=broken), self.assertRaisesRegex(OSError, "disk full"):
            self.save()
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}, untouched)
