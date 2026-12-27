"""Regression checks for portable timelines, gap edits and exchange transactions."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from desktop import alembic_export, live_profile_ui, workflow
from gnmstudio import api, animation, live_profile, takes
from gnmstudio.animation_clock import write_clocks
from test_animation import MeshEngine, curves, take


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="GNM 交换 ")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_saved_track_prediction_retains_only_portable_source_fields(self):
        track = takes.blank(4, 384, 480, 10., "video")
        track.times[:] = [.39, .61, .8, .84]
        track.valid[:] = True
        timing = dict(source_first_frame=7, source_last_time_seconds=.84,
                      source_last_duration_seconds=.09, source_start_seconds=0.,
                      source_sample_sha256="0"*64, source_content_sha256="1"*64,
                      source_crop_xywh=[8, 10, 384, 480], source_display_mirrored=True,
                      source_decode="standard", max_cfr_error_seconds=.21)
        track.source.update(timing, studio_track="private", local_marker="not for export")
        takes.save_track(self.folder/"track.npz", track)
        restored = takes.load_track(self.folder/"track.npz")
        item = takes.initialize(restored, np.eye(3))
        cropped = item.slice(1, 3)
        self.assertEqual(cropped.first_frame, 8)
        self.assertEqual(cropped.source["source_first_frame"], 8)
        self.assertNotIn("studio_track", cropped.source)
        self.assertAlmostEqual(cropped.source["source_last_duration_seconds"], .04)
        self.assertEqual(takes.initialize(cropped, np.eye(3)).first_frame, 8)
        item.source["source_crop_xywh"][0] = 4
        restored.source["source_crop_xywh"][0] = 5
        takes.save_take(self.folder/"take.npz", item)
        saved = takes.load_take(self.folder/"take.npz")
        self.assertEqual(saved.first_frame, 7)
        for key, value in timing.items():
            self.assertEqual(saved.meta[key], value)
        self.assertNotIn("studio_track", saved.meta)
        self.assertNotIn("local_marker", saved.meta)
        self.assertEqual(takes.recorded_last_duration(saved), .09)
        self.assertEqual(takes.recorded_last_duration(restored), .09)
        saved.meta["hold_analysis"] = {"frames": 4, "analyzed": 3, "reused": 1}
        repeated = takes.repeat_template(saved.slice(0, 1), 7, 30.)
        self.assertNotIn("hold_analysis", repeated.meta)
        self.assertFalse(timing.keys() & repeated.meta.keys())
        self.assertEqual(repeated.first_frame, 0)

    def test_legacy_vfr_partial_exports_keep_ordinal_and_next_pts(self):
        source = take(6)
        source.fps = 10.
        source.times[:] = [0., .18, .2, .38, .4, .58]
        self.assertNotIn("source_first_frame", source.meta)
        part = source.slice(1, 5)
        self.assertEqual(part.first_frame, 1)
        self.assertAlmostEqual(takes.recorded_last_duration(part), .18)
        nested = part.slice(2, 3)
        self.assertEqual(nested.first_frame, 3)
        self.assertAlmostEqual(takes.recorded_last_duration(nested), .02)
        self.assertEqual(workflow.source_offset(nested), 3)
        np.testing.assert_array_equal(part.times, source.times[1:5])
        self.assertNotIn("source_first_frame", source.meta)
        # A CFR-only legacy project should not acquire strict relinking rules.
        regular = take(7).slice(2, 5)
        self.assertEqual(regular.first_frame, 2)
        self.assertNotIn("source_first_frame", regular.meta)

    def test_stale_last_frame_hold_is_not_inherited(self):
        item = take(4)
        item.meta.update(source_last_time_seconds=2., source_last_duration_seconds=.44)
        self.assertIsNone(takes.recorded_last_duration(item))
        report, _, _ = alembic_export._clock(item, 5)
        self.assertAlmostEqual(report["last_hold_s"], 1/item.fps)
        self.assertAlmostEqual(report["duration_s"], len(item)/item.fps)
        del item.meta["source_last_time_seconds"]  # Older takes only have the duration.
        self.assertEqual(takes.recorded_last_duration(item), .44)
        for value in (0., -1., float("nan"), True, "invalid", 10**500):
            item.meta["source_last_duration_seconds"] = value
            self.assertIsNone(takes.recorded_last_duration(item))
            with self.assertRaises(ValueError):
                takes.recorded_last_duration(item, strict=True)

    @unittest.skipUnless(os.name == "nt" and np.dtype(np.intp).itemsize == 8, "Windows x64")
    def test_actual_alembic_readback_ignores_an_old_tail(self):
        item = take(4)
        item.times[:] = [1.1, 1.14, 1.2, 1.5]
        item.shots[2:] = 1
        item.meta.update(source_last_time_seconds=1.58, source_last_duration_seconds=.44)
        abc = alembic_export.save_alembic(self.folder, MeshEngine(), item, first_frame=18)
        report = json.loads(abc.with_name("replay.json").read_text("utf8"))
        self.assertEqual(report["verified_samples"], 6)
        self.assertEqual(report["cut_frames_1based"], [20])
        self.assertAlmostEqual(report["duration_s"], .4 + 1/item.fps)

    def test_gap_only_marks_an_actual_interpolation_as_edited(self):
        original = take(5)
        original.valid[1:3] = False
        self.assertNotIn("edited", api.edit(original, gap=1).meta)
        original.shots[2:] = 1
        self.assertNotIn("edited", api.edit(original, gap=2).meta)
        original.shots[:] = 0
        filled = api.edit(original, gap=2)
        self.assertEqual(filled.interpolated.tolist(), [False, True, True, False, False])
        self.assertTrue(filled.meta["edited"])
        self.assertFalse(original.interpolated.any())
        self.assertNotIn("edited", original.meta)
        takes.save_take(self.folder/"fill.npz", filled)
        saved = takes.load_take(self.folder/"fill.npz")
        engine = api.Engine(self.folder, device="cpu")
        self.addCleanup(engine.close)
        with self.assertRaisesRegex(ValueError, "编辑"):
            engine.refine(saved)
        with self.assertRaisesRegex(ValueError, "编辑"):
            engine.repair_shot([None]*len(saved), saved, 0, [1, 2, 20, 20])
        # Edited results remain valid animation inputs.
        animation.save_animation(self.folder/"filled.glb", MeshEngine(), saved)
        self.assertGreater((self.folder/"filled.glb").stat().st_size, 100)

    def test_curve_export_never_replaces_good_output_with_a_short_row_or_nan(self):
        data = dict(names=["jaw_drop"], values=[[.1], [.2], [.3]], fps=30., times=[0., .03, .09],
                    valid=[True]*3, frames=[12, 13, 14], shots=[0, 0, 1],
                    rotations=np.zeros((3, 4, 3)).tolist(), translation=np.zeros((3, 3)).tolist())
        for ext in ("json", "csv"):
            target = self.folder/("curves."+ext)
            api.save_curves(target, data)
            original = target.read_bytes()
            for key, bad in (("values", [[.1], [.2]]), ("values", [[.1], [], [.3]]),
                             ("valid", [True, True]), ("frames", [12, 13, 14, 15]),
                             ("valid", [1., .5, 0.]), ("interpolated", [0., 0., -1.]),
                             ("shots", [1]), ("rotations", [0, 0, 0]),
                             ("translation", [[.1]]*3), ("values", [[.1], [np.nan], [.3]]),
                             ("fps", np.inf)):
                with self.subTest(field=key, ext=ext):
                    with self.assertRaises(ValueError):
                        api.save_curves(target, dict(data, **{key: bad}))
                    self.assertEqual(original, target.read_bytes())
            with self.assertRaises(ValueError):
                api.save_curves(target, {})
            self.assertEqual(original, target.read_bytes())
        with (self.folder/"curves.csv").open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual([row["frame"] for row in csv.DictReader(f)], ["12","13","14"])
        summary = dict(valid=[True, True], fps=30., times=[.12, .15])
        api.save_curves(self.folder/"timing.json", summary)
        self.assertEqual(json.loads((self.folder/"timing.json").read_text("utf8")), summary)

    def test_matching_preserves_manual_bindings_and_disabled_ids(self):
        angle, mouth = "ParamAngleX", "ParamMouthForm"
        source = live_profile.live2d_mapping({angle: {"enabled": False},
                                             mouth: {"id": angle, "gain": .2, "offset": .25}})
        role = live_profile.Catalog({angle: "custom"}, {})
        for current in (source, live_profile.match_catalog(live_profile.Catalog({"X": ""}, {}), source)):
            matched = live_profile.match_catalog(role, current)
            self.assertFalse(matched[angle]["enabled"])
            self.assertEqual(matched[mouth], source[mouth])
            path = self.folder/"role.motion3.json"
            animation.save_live2d(path, curves(3), matched)
            row, = json.loads(path.read_text("utf8"))["Curves"]
            self.assertEqual(row["Id"], angle)
            self.assertEqual(row["Segments"][1::3], [.25]*4)
        # An earlier active row whose custom ID is absent may not take the ID
        # of a later active row by falling back to its own canonical spelling.
        source[angle] = dict(id="Other")
        self.assertEqual(live_profile.match_catalog(role, source)[mouth], source[mouth])

    def test_motion3_serialization_cannot_merge_distinct_float32_samples(self):
        # An isolated long hold followed by adjacent ticks. Rounding to nine
        # decimals first would put both keys on one player timestamp.
        stamps = np.array([0, 9601263, 9601264])/300000.
        self.assertTrue(np.all(np.diff(stamps.astype("f")) > 0))
        self.assertEqual(len(set(np.round(stamps, 9).astype("f"))), 2)
        for n in (2, 3):
            c = curves(n)
            c.update(times=stamps[:n], source_last_duration_seconds=1/300000. if n == 2 else .01)
            f = self.folder/("tail" if n == 2 else "sample")/"performance.motion3.json"
            animation.save_live2d(f, c)
            write_clocks(f.parent, c, 1)
            doc = json.loads(f.read_text("utf8"))
            with f.with_name("performance.clock.csv").open(encoding="utf8", newline="") as stream:
                clock = [r["clock_s_float32"] for r in csv.DictReader(stream)]
            for row in doc["Curves"]:
                keys = row["Segments"][::3]
                self.assertEqual(keys[-1], doc["Meta"]["Duration"])
                self.assertTrue(np.all(np.diff(np.asarray(keys, dtype="f")) > 0))
                np.testing.assert_array_equal(np.asarray(keys, dtype="f"), np.asarray(clock, dtype="f"))

    def test_editor_can_reload_a_custom_role_after_zero_matches_without_a_window(self):
        # Use a Tcl interpreter without loading Tk or opening a real window.
        tk = live_profile_ui.tk
        interp = tk.Tcl()
        editor = live_profile_ui._Editor.__new__(live_profile_ui._Editor)
        editor.pop, editor.update = None, lambda: None
        rows = live_profile.live2d_mapping({"ParamEyeLOpen": {"id": "EyeCustom", "gain": -.7}})
        editor.flags = {k: tk.BooleanVar(interp) for k in rows}
        editor.fields = {k:{field:tk.StringVar(interp) for field in row} for k,row in rows.items()}
        editor.set_rows(rows)
        for item in ("Different", "EyeCustom"):
            file = self.folder/(item+".json")
            file.write_text(json.dumps({"ids": [item]}), encoding="utf8")
            with patch.object(live_profile_ui.filedialog, "askopenfilename", return_value=file):
                editor.load_role()
            self.assertEqual(sum(v.get() for v in editor.flags.values()), int(item=="EyeCustom"))
        self.assertEqual(editor.rows()["ParamEyeLOpen"], rows["ParamEyeLOpen"])

    def test_write_clocks_cancel_and_retry_leave_motion_unchanged(self):
        c = curves(451)
        c["shots"][450:] = 1
        motion = self.folder/"performance.motion3.json"
        animation.save_live2d(motion, c, split_long=True)
        def snapshot():
            return {p.relative_to(self.folder):p.read_bytes() if p.is_file() else None
                    for p in self.folder.rglob("*")}
        initial = snapshot()
        for stage in ("播放时钟", "兼容分段", "last"):
            def cancel(i, total, message):
                if stage in message or stage=="last" and i==total:
                    raise InterruptedError()
            with self.assertRaises(InterruptedError):
                write_clocks(self.folder, c, 16, cancel)
            self.assertEqual(initial, snapshot())
        result = write_clocks(self.folder, c, 16)
        self.assertEqual(result["frame_rows"], 451)
        self.assertEqual(result["segments"], 2)
        self.assertTrue((self.folder/result["sync"]["index"]).is_file())
        self.assertEqual(motion.read_bytes(), initial[Path(motion.name)])

    def test_late_clock_conflict_cannot_replace_existing_content(self):
        c = curves(452)
        animation.save_live2d(self.folder/"performance.motion3.json", c, split_long=True)
        later = self.folder/"performance_segments"/"part_0002.clock.csv"
        def conflict(i, total, _):
            if i == total:
                later.write_text("retained", encoding="utf8")
        with self.assertRaises(FileExistsError):
            write_clocks(self.folder, c, 1, conflict)
        self.assertEqual(later.read_text("utf8"), "retained")
        self.assertEqual(list(self.folder.rglob("*.clock.csv")), [later])
        self.assertFalse((self.folder/"performance_sync").exists())
        self.assertFalse(list(self.folder.glob(".gnm-clocks-*")))


if __name__ == "__main__":
    unittest.main()
