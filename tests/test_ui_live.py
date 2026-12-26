"""Offline UI acceptance against the packaged synthetic First-Take and actual GNM assets.

Enable with GNM_UI_FULL=1. Optional GNM_UI_SAMPLE and GNM_UI_MODELS point to
the First-Take directory and the model root when running from the source ZIP.
Ordinary tests rely on neither a release directory nor model downloads.
Set GNM_UI_CUDA=1 as well to run the NVIDIA pipeline check on a compatible PC.
Set GNM_UI_DEVICES=1 to switch between CPU, CUDA and LiteRT GPU in one session.
Set GNM_UI_BENCH=1 to exercise the built-in short CPU/CUDA sample benchmark.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import struct
import subprocess
from types import SimpleNamespace as Event
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from desktop import app, workflow as wf
from gnmstudio import api
from test_ui import TkSession, invoke, descendants

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = Path(os.environ.get("GNM_UI_SAMPLE", ROOT/"examples/First-Take"))
MODELS = Path(os.environ.get("GNM_UI_MODELS", ROOT/"models"))


@unittest.skipUnless(os.environ.get("GNM_UI_FULL") == "1", "set GNM_UI_FULL=1 for real local models")
class TestIntegratedStudio(TkSession):
    def setUp(self):
        super().setUp()
        self.s.cfg.update(model=str(MODELS), threads=8, device="仅 CPU")
        self.s.engine = None

    def wait(self, timeout=240):
        super().wait(timeout)
        self.assertFalse(self.errors)
        self.assertFalse(self.callbacks)
        self.assertIsNone(self.s.preview_error)

    def test_float_video_relays_native_clip_and_restores_time(self):
        s = self.s
        source = SAMPLE/"source.mp4"
        with patch.object(app.filedialog, "askopenfilename", return_value=str(source)):
            s.import_menu.invoke("导入浮点 RGB 视频…")
        self.wait()
        self.assertTrue(s.media.float_rgb)
        self.assertIn("浮点 RGB", s.info.get())
        s.trim_range(12, 17, "begin")
        s.trim_range(12, 17, "end")
        s.buttons["分析"].invoke()
        self.wait()
        self.assertEqual(s.take.meta["source_decode"], "float_rgb")
        self.assertEqual(len(s.take), 6)
        self.assertTrue(s.take.valid.all())
        pix = s.media[12].copy()
        first = self.project()
        s.open_project(first)
        self.wait()
        self.assertTrue(s.media.float_rgb)
        self.assertEqual(s.track.source["source_decode"], "float_rgb")
        np.testing.assert_array_equal(s.media[12], pix)
        # VIDEO selects a time range before analyzing. Its clock starts at
        # the first decoded frame, irrespective of the file's own start.
        segment = s.take.slice(0, 6)
        segment.meta.pop("source_decode")
        segment.meta.pop("studio_track", None)
        segment.meta.update(source_start_seconds=1.2, source_first_frame=0, source_crop_xywh=None,
                            source_last_time_seconds=.5)
        segment.times = np.arange(6, dtype=float)/10
        external = self.base/"外部选段.npz"
        api.save_take(external, segment)
        with patch.object(app.filedialog, "askopenfilename", return_value=str(external)):
            s.import_take()
        self.wait()
        self.assertEqual(s.offset, 0)
        s.seek(2)
        self.wait()
        s.trim_range(1, 4, "begin")
        s.trim_range(1, 4, "end")
        self.wait()
        cursor = s.frame
        s.import_media(relink=True, files=[source])
        self.wait()
        self.assertEqual((s.offset, s.first, s.last, s.frame), (12, 13, 16, 12+cursor))
        self.assertTrue(s.media.float_rgb)
        np.testing.assert_array_equal(s.media[12], pix)
        np.testing.assert_allclose(s.take.times, np.arange(12,18)/10)
        s.undo()
        self.wait()
        self.assertEqual((s.first, s.last), (12,17))
        s.redo()
        self.wait()
        self.assertEqual((s.first, s.last), (13,16))
        second = self.project()
        s.open_project(second)
        self.wait()
        self.assertEqual((s.offset, s.first, s.last), (12,13,16))
        np.testing.assert_array_equal(s.media[12], pix)
        self.assertEqual(s.take.first_frame, 12)

    def configure_models(self, device, quality, low_memory=False):
        self.s.settings()
        pop = self.popup()
        choices = list(descendants(pop, app.ttk.Combobox))
        for menu, key, options in ((choices[0], device, wf.DEVICES), (choices[1], quality, wf.QUALITIES)):
            menu.current(list(options.values()).index(key))
            menu.event_generate("<<ComboboxSelected>>")
        if self.s.cfg["low_memory"] != low_memory:
            next(descendants(pop, app.ttk.Checkbutton)).invoke()
        invoke(pop, "保存设置")
        self.wait()

    @unittest.skipUnless(os.environ.get("GNM_UI_BENCH") == "1", "set GNM_UI_BENCH=1 for sample timings")
    def test_real_benchmark_settings_are_explicit_and_document_is_retained(self):
        s = self.s
        s.demo_path = SAMPLE/"scene.json"
        s.open_project(s.demo_path)
        self.wait()
        previous = s.take, s.media, s.snapshot(), s.doc_path, s.has_unsaved, s.cfg.copy()
        s.settings()
        invoke(self.popup(), "本机测速…")
        self.wait()
        pop = self.popup()
        result = pop.benchmark
        self.assertEqual((result["valid"], result["frames"]), (8, 8))
        self.assertEqual(len(result["times_s"]["cpu"]), 4)
        self.assertEqual(result["cpu_hot_s"], np.median(result["times_s"]["cpu"][1:]))
        self.assertIn(result["recommended"], ("cpu", "cuda"))
        if result["cuda_hot_s"] is not None:
            self.assertEqual(len(result["times_s"]["cuda"]), 4)
            self.assertEqual(result["cuda_hot_s"], np.median(result["times_s"]["cuda"][1:]))
            self.assertAlmostEqual(result["speedup"], result["cpu_hot_s"]/result["cuda_hot_s"])
            self.assertIsNotNone(result["vertex_max_mm"])
            self.assertIsNotNone(result["openxr_max"])
        elif os.environ.get("GNM_UI_CUDA") == "1":
            self.fail(result["reason"])
        self.assertIs(s.take, previous[0])
        self.assertIs(s.media, previous[1])
        self.assertIsNone(s.engine)
        self.assertEqual((s.snapshot(), s.doc_path, s.has_unsaved, s.cfg), previous[2:])
        selected = "CUDA" if result["cuda_hot_s"] is not None else "CPU"
        invoke(pop, "选择 "+selected)
        panel = self.popup()
        self.assertEqual(wf.DEVICES[next(descendants(panel, app.ttk.Combobox)).get()], selected.lower())
        invoke(panel, "取消")
        self.assertFalse(self.settings.exists())
        self.assertEqual(previous[-1], s.cfg)
        print("DEVICE_BENCHMARK", json.dumps(result, ensure_ascii=False), flush=True)

    @unittest.skipUnless(os.environ.get("GNM_UI_CUDA") == "1", "requires a local CUDA device")
    def test_custom_shots_cuda_override_reopen_and_export(self):
        s = self.s
        self.configure_models("cuda", "fast")
        s.import_media(files=[SAMPLE/"source.mp4"])
        self.wait()
        s.trim_range(96, 103, "begin")
        s.trim_range(96, 103, "end")
        s.buttons["分析"].invoke()
        self.wait()
        baseline = s.take
        self.assertEqual(baseline.meta["pipeline"], "cpu_tracking_cuda_prediction")
        self.assertNotIn("cut_frames", baseline.meta)
        np.testing.assert_equal(s.timeline.cuts, [100])
        s.seek(100)
        self.wait()
        s.import_menu.invoke(4)
        editor = self.popup().shot_editor
        invoke(editor.win, "复制现有切点")
        self.assertEqual(editor.cuts, (100,))
        editor.frame_var.set("99")
        invoke(editor.win, "添加切点")
        invoke(editor.win, "保存设置")
        self.assertEqual(s.shot_cuts, (98, 100))
        self.assertIs(s.take, baseline)
        np.testing.assert_equal(s.timeline.cuts, [100])
        s.buttons["分析"].invoke()
        self.wait()
        updated = s.take
        self.assertTrue(updated.valid.all())
        self.assertEqual(updated.meta["pipeline"], baseline.meta["pipeline"])
        self.assertEqual(updated.meta["cut_frames"], [2, 4])
        np.testing.assert_equal(updated.shots, [0, 0, 1, 1, 2, 2, 2, 2])
        np.testing.assert_equal(updated.times, baseline.times)
        np.testing.assert_equal(s.timeline.cuts, [98, 100])
        scene = self.project()
        s.open_project(scene)
        self.wait()
        self.assertEqual(s.track.source["cut_frames"], [2, 4])
        with patch.object(s.engine, "track", side_effect=AssertionError("cached track expected")):
            s.analyze(tracking=True)
            self.wait()
        self.assertIn("复用", s.notice.get())
        s.show_export()
        s.export_format.set("表演参数 NPZ")
        s.changed()
        s.buttons["导出"].invoke()
        self.wait()
        saved = api.load_take(s.last_export/"performance.npz")
        recipe = json.loads((s.last_export/"manifest.json").read_text("utf8"))
        self.assertEqual(recipe["shot_boundaries"], {"mode": "custom", "cut_frames_1based": [99, 101]})
        np.testing.assert_equal(saved.shots, updated.shots)
        self.assertEqual(saved.meta["cut_frames"], [2, 4])
        s.edit_shots()
        editor = self.popup().shot_editor
        invoke(editor.win, "清空切点")
        invoke(editor.win, "保存设置")
        s.buttons["跟踪预览"].invoke()
        self.wait()
        self.assertEqual(s.track.source["cut_frames"], [])
        np.testing.assert_equal(s.track.shots, np.zeros(8))
        print("SHOT_EDITOR", "AUTO", baseline.shots.tolist(), "CUSTOM", saved.shots.tolist(),
              "SINGLE", s.track.shots.tolist(), "PROJECT_AND_EXPORT_OK", flush=True)

    def test_photo_group_reprojection_reorder_recompute_and_snapshot(self):
        s = self.s
        files = [self.base/f"参考_{k+1:02}.png" for k in range(5)]
        video = wf.Media([SAMPLE/"source.mp4"])
        try:
            for path, index in zip(files, (5, 18, 36, 60)):
                Image.fromarray(video[index]).save(path)
            Image.new("RGB", video.size).save(files[-1])
        finally:
            video.close()
        content = [p.read_bytes() for p in files]
        s.import_media(files=files)
        self.wait()
        s.vars["mode"].set("同人多图")
        s.changed()
        s.analyze()
        self.wait()
        original = s.take
        self.assertEqual(original.mode, "multi")
        np.testing.assert_equal(original.valid, [True]*4+[False])
        s.import_menu.invoke(4)
        self.wait()
        panel = self.popup().photo_review
        self.assertEqual(panel.table.item("4", "values")[-2:], ("未检出", "—"))
        self.assertTrue(np.isnan(panel.errors[-1]))
        # Verify the displayed residuals against projection of the full mesh.
        reference = []
        for i in range(4):
            points = original.points[i]
            valid = ((original.sigmas[i, :, 0] > 0)
                     & (points >= 0).all(axis=1) & (points < (original.width, original.height)).all(axis=1))
            vertices, _faces = s.engine.mesh(original, i)
            q = vertices[original.meta["landmark_indices"]] @ original.K[i].T
            delta = np.linalg.norm(q[:, :2]/q[:, 2:] - points, axis=1)
            reference.append(float(np.median(delta[valid])))
            self.assertEqual(panel.table.item(str(i), "values")[-1], f"{panel.errors[i]:.2f}")
        np.testing.assert_allclose(panel.errors[:4], reference, rtol=0, atol=.002)
        panel.table.selection_set("1")
        self.root.update()
        invoke(panel.win, "上移")
        panel.table.selection_set("4")
        self.root.update()
        panel.toggle()
        invoke(panel.win, "保留并重算")
        self.wait()
        chosen = tuple(files[i] for i in (1, 0, 2, 3))
        self.assertTrue(s.photos_backup.is_file())
        snapshot = s.photos_backup
        self.assertEqual(s.media.paths, chosen)
        self.assertTrue(s.take.valid.all())
        self.assertEqual(len(s.take), 4)
        self.assertEqual(s.take.mode, "multi")
        result = s.take
        scene = self.project()
        self.assertNotEqual(snapshot, scene)
        for project, paths, expected in ((snapshot, tuple(files), original), (scene, chosen, result)):
            s.open_project(project)
            self.wait()
            self.assertEqual(s.media.paths, paths)
            np.testing.assert_equal(s.take.identity, expected.identity)
            np.testing.assert_equal(s.take.expression, expected.expression)
            np.testing.assert_equal(s.take.valid, expected.valid)
        self.assertEqual([p.read_bytes() for p in files], content)
        print("PHOTO_GROUP", np.round(panel.errors, 4), "FULL_MESH_MAX_DELTA",
              np.max(np.abs(panel.errors[:4]-reference)), "SNAPSHOT_AND_RECOMPUTE_OK", flush=True)

    def test_real_shot_repair_preserves_neighbor_refit_and_snapshot(self):
        s = self.s
        s.open_project(SAMPLE/"scene.json")
        self.wait()
        self.assertIsNotNone(s.original_take)
        # The sample already includes reference refinement. Retain four frames
        # on each side of its cut; the selected interval is deliberately narrower.
        take, original = s.take.slice(96, 104), s.original_take.slice(96, 104)
        self.assertEqual(api.shot_bounds(take, 5), (4, 8))
        s.replace(s.media, take, offset=96)
        s.original_take = original
        s.trim_range(101, 102, "begin")
        s.trim_range(101, 102, "end")
        s.seek(101)
        s.parameters["head_pitch"]._set(2.)
        self.wait()
        s.buttons["修正本镜头"].invoke()
        self.wait()
        self.assertEqual(s.vars["view"].get(), "原图")
        x, y, w, h = s.display_rect
        l, t, r, b = original.boxes[5] / np.array([take.width, take.height, take.width, take.height])
        drag = Event(x=x+min(1., r)*w, y=y+min(1., b)*h)
        s.start_drag(Event(x=x+max(0., l)*w, y=y+max(0., t)*h))
        s.motion(drag)
        s.end_drag(drag)
        self.wait()
        self.assertEqual(s.box_frame, 101)
        s.buttons["修正本镜头"].invoke()
        invoke(self.popup(), "开始修正")
        self.wait()
        self.assertIsNotNone(s.repair_backup)
        self.assertTrue(s.repair_backup.is_file())
        self.assertEqual((s.first, s.last, s.frame, s.offset), (101, 102, 101, 96))
        self.assertEqual(s.vars["head_pitch"].get(), 2.)
        self.assertEqual(s.vars["view"].get(), "叠加")
        self.assertIsNone(s.track)
        self.assertIsNone(s.track_key)
        self.assertIsNone(s.box)
        self.assertIsNotNone(s.original_take)
        record = s.take.meta["shot_repairs"][-1]
        self.assertEqual((record["first"], record["last"], record["anchor"]), (4, 7, 5))
        self.assertGreater(record["refit_steps"], 0)
        for changed, previous in ((s.take, take), (s.original_take, original)):
            self.assertTrue(changed.valid[5])
            np.testing.assert_array_equal(changed.times, previous.times)
            np.testing.assert_array_equal(changed.shots, previous.shots)
            for field in ("identity", "expression", "translation", "rotations", "K", "boxes",
                          "points", "sigmas", "valid", "interpolated"):
                np.testing.assert_array_equal(getattr(changed, field)[:4], getattr(previous, field)[:4])
        current, raw = s.take, s.original_take
        saved = self.project()
        s.open_project(saved)
        self.wait()
        np.testing.assert_array_equal(s.take.expression, current.expression)
        self.assertIn("框选帧 102", s.analysis_summary())
        s.buttons["退回初始解"].invoke()
        self.wait()
        np.testing.assert_array_equal(s.take.expression, raw.expression)
        print("REPAIRED_SHOT", record["first"], record["last"], record["anchor"],
              record["valid"], record["refit_steps"], "OTHER_SHOT_UNCHANGED", flush=True)

    @unittest.skipUnless(os.environ.get("GNM_UI_CUDA") == "1", "requires a local CUDA device")
    def test_review_cuda_pair_keeps_prediction_and_reopens_cached_observations(self):
        s = self.s
        self.configure_models("cuda", "fast")
        s.import_media(files=[SAMPLE/"source.mp4"])
        self.wait()
        s.trim_range(5, 9, "begin")
        s.trim_range(5, 9, "end")
        s.buttons["分析"].invoke()
        self.wait()
        baseline = s.take
        self.configure_models("cuda", "review")
        self.assertIn("CUDA 复核", s.device_info.get())
        s.buttons["分析"].invoke()
        self.wait()
        reviewed = s.take
        report = reviewed.meta["glr_review"]
        self.assertEqual(report["backend"], "CUDA FP32")
        self.assertEqual(report, s.track.source["glr_review"])
        self.assertEqual(report["accepted"]+report["fallback"], 5)
        self.assertEqual(reviewed.meta["pipeline"], "cpu_tracking_cuda_prediction")
        for field in ("boxes", "identity", "expression", "translation", "rotations", "K", "valid", "times"):
            np.testing.assert_array_equal(getattr(baseline, field), getattr(reviewed, field))
        delta = np.max(np.abs(baseline.points-reviewed.points))
        self.assertGreater(report["accepted"], 0)
        self.assertGreater(delta, 0.)
        s.layer("关键点")
        self.wait()
        saved = self.project()
        self.configure_models("cuda", "fast")
        s.open_project(saved)
        self.wait()
        self.assertEqual(s.quality, "review")
        self.assertEqual(wf.QUALITIES[s.cfg["quality"]], "fast")
        self.assertEqual(report, s.track.source["glr_review"])
        self.assertIn("复核", s.analysis_summary())
        with patch.object(s.engine, "track", side_effect=AssertionError("repeated paired review")):
            s.buttons["分析"].invoke()
            self.wait()
        np.testing.assert_array_equal(reviewed.points, s.take.points)
        self.assertEqual(s.take.meta["glr_review"], report)
        s.show_export()
        s.export_format.set("当前帧 PNG")
        s.buttons["导出"].invoke()
        self.wait()
        manifest = json.loads((s.last_export/"manifest.json").read_text("utf-8"))
        self.assertEqual(manifest["model"]["glr_review"], report)
        s.box = (36, 28, 340, 435)
        s.vars["fixed"].set(True)
        s.analyze(True)
        self.wait()
        self.assertNotIn("glr_review", s.track.source)
        self.assertFalse(s.track.points.any())
        print("REVIEW_CUDA", report["accepted"], report["fallback"], "landmark_delta_px", float(delta),
              "PREDICTION_IDENTICAL", flush=True)

    @unittest.skipUnless(os.environ.get("GNM_UI_DEVICES") == "1", "requires LiteRT GPU")
    def test_review_low_memory_cpu_and_experimental_prediction_share_cpu_landmarks(self):
        s = self.s
        self.configure_models("cpu", "review", low_memory=True)
        s.import_media(files=[SAMPLE/"source.mp4"])
        self.wait()
        s.trim_range(5, 9, "begin")
        s.trim_range(5, 9, "end")
        s.analyze()
        self.wait()
        track = s.track
        report = track.source["glr_review"]
        self.assertEqual(report["backend"], "LiteRT CPU")
        self.assertEqual(report["accepted"]+report["fallback"], 5)
        self.assertEqual(s.take.meta["glr_review"], report)
        self.assertNotIn("small", s.engine._models)
        self.assertNotIn("large", s.engine._models)
        self.configure_models("gpu", "review")
        with patch.object(s.engine, "track", side_effect=AssertionError("review ran twice")):
            s.analyze()
            self.wait()
        self.assertIs(s.track, track)
        self.assertEqual(s.take.meta["prediction"], "LiteRT WebGPU")
        self.assertEqual(s.take.meta["tracking"], "LiteRT CPU")
        self.assertEqual(s.take.meta["glr_review"], report)
        print("REVIEW_CPU", report["accepted"], report["fallback"], "WEBGPU_REUSED_CPU_GLR", flush=True)

    def test_fit_inspector_real_full_take_export_and_navigation(self):
        from tkinter import ttk
        s = self.s
        s.open_project(SAMPLE/"scene.json")
        self.wait()
        before = (s.doc_path, s.has_unsaved, s.take, s.original_take)
        self.assertIsNotNone(s.original_take)
        s.buttons["逐帧质检"].invoke()
        self.wait()
        pop = self.popup()
        tree = next(iter(descendants(pop, ttk.Treeview)))
        wanted = int(tree.selection()[0])
        invoke(pop, "定位到所选帧")
        self.wait()
        self.assertEqual(s.frame, wanted + s.offset)
        s.buttons["逐帧质检"].invoke()
        self.wait()
        invoke(self.popup(), "导出 CSV 与 JSON")
        self.wait()
        report = json.loads((s.last_export/"quality.json").read_text("utf8"))
        rows = list(csv.reader((s.last_export/"quality.csv").read_text("utf-8-sig").splitlines()))[1:]
        self.assertEqual(len(rows), 150)
        self.assertEqual(report["comparable"], len(rows))
        self.assertEqual([int(row[0]) for row in rows], list(range(1,151)))
        self.assertEqual([int(row[1]) for row in rows], [1]*100+[2]*50)
        self.assertTrue(all(row[3]=="已测量" for row in rows))
        values = np.array([row[4:] for row in rows], dtype=float)
        np.testing.assert_allclose(values[:,0] - values[:,1], values[:,2], atol=2e-7)
        self.assertAlmostEqual(float(np.median(values[:,0])), report["current"]["median_px"], places=6)
        self.assertEqual(wanted, int(np.argmax(values[:,0])))
        self.assertEqual(before, (s.doc_path, s.has_unsaved, s.take, s.original_take))
        print("FIT_REVIEW", report, flush=True)

    def test_offline_alembic_and_optional_mitsuba_exports(self):
        s = self.s
        s.open_project(SAMPLE/"scene.json")
        self.wait()
        s.seek(99)
        self.wait()
        s.trim_range(98, 101, "begin")
        s.trim_range(98, 101, "end")
        s.show_export()
        self.wait()
        s.export_abc_button.invoke()
        self.wait()
        folder = s.last_export
        self.assertEqual(len(list(folder.glob("*.abc"))),1)
        self.assertEqual(json.loads((folder/"manifest.json").read_text("utf8"))["timeline_frames_1based"],[99,102])
        q = wf.quality
        if not (q.runtime()/"manifest.json").is_file():
            if (wf.ROOT/"runtime/python312._pth").exists():
                self.fail("missing offline render payload")
            print("Optional renderer absent from source environment")
            return
        for movie in (False, True):
            s.quality_button.invoke()
            self.root.update()
            form = s.quality_panel
            form.tiles["celadon"].invoke()
            requested = "cuda" if movie and os.environ.get("GNM_UI_CUDA")=="1" else "llvm"
            form.device.set(q.DEVICES[requested])
            form.spp.set(q.SAMPLES[16])
            if movie:
                form.mode.set("选段  ·  视频 MP4")
            else:
                form.exr.set(True)
            form.sync()
            form.start.invoke()
            self.wait()
            folder = s.last_export
            report = json.loads((folder/"manifest.json").read_text("utf8"))["quality_render"]
            self.assertEqual((report["actual"], report["material"]), (requested, "celadon"))
            if movie:
                clip = wf.Media([folder/"render.mp4"])
                try:
                    self.assertEqual(len(clip),4)
                    self.assertEqual(clip.size,tuple(report["size"]))
                    self.assertTrue(np.any(clip[1]!=clip[2]))
                finally:
                    clip.close()
            else:
                self.assertEqual((folder/"beauty.exr").read_bytes()[:4], bytes.fromhex("762f3101"))
                with Image.open(folder/"transparent.png") as im:
                    self.assertEqual(im.mode,"RGBA")
                    self.assertEqual(im.getextrema()[-1],(0,255))
            print("MITSUBA", report["actual"], report["size"], report["spp"], flush=True)
        s.save_project()
        self.wait()
        snapshot = s.doc_path
        s.quality_render = q.options()
        s.open_project(snapshot)
        self.wait()
        self.assertEqual(s.quality_render,dict(material="celadon",backend=requested,spp=16,exr=True))

    def test_first_take_editor_views_and_every_export_format(self):
        s = self.s
        s.open_project(SAMPLE/"scene.json")
        self.wait()
        self.assertEqual((len(s.take), int(s.take.valid.sum())), (150, 150))
        self.assertEqual(list(s.timeline.cuts), [100])
        self.assertEqual(s.current_image.size, (384, 480))
        s.toggle_comparison()
        self.wait()
        self.assertIsNotNone(s.comparison_image)
        s.toggle_comparison()
        for layer in app.OPTIONS["view"]:
            with self.subTest(layer=layer):
                s.layer(layer)
                self.wait()
                self.assertIsNotNone(s.current_image.getbbox())
                print("LAYER", layer, s.current_image.size, flush=True)
        s.layer("遮罩")
        for mask in wf.REGIONS:
            s.vars["region"].set(mask)
            s.changed()
            self.wait()
            self.assertIsNotNone(s.current_image.getbbox())
        s.layer("白模")
        for size, (width, height) in wf.SIZES.items():
            s.vars["size"].set(size)
            s.changed()
            self.wait()
            self.assertLessEqual(max(s.current_image.size), 960)
            if width:
                self.assertAlmostEqual(s.current_image.width/s.current_image.height, width/height, places=2)
        s.vars["size"].set("原始画幅")
        s.vars["region"].set("整个头部")
        s.changed()
        s.seek(98)
        s.trim("in")
        s.seek(102)
        s.trim("out")
        s.seek(100)
        s.keyframe("a")
        s.parameters["yaw"]._set(15)
        s.parameters["zoom"]._set(1.15)
        s.keyframe("b")
        s.checks["motion"].invoke()
        s.checks["use_card"].invoke()
        s.parameters["gaze_x"]._set(2.)
        s.parameters["head_pitch"]._set(4.)
        s.parameters["strength"]._set(1.05)
        self.wait()
        with patch.object(app.filedialog, "askopenfilename", return_value=str(SAMPLE/"role.npz")):
            s.load_card()
        self.wait()
        self.assertTrue(s.vars["use_card"].get())
        s.curves()
        self.wait()
        self.assertEqual(len(s.curve_cache[3]["values"]), 5)
        self.assertEqual(len(s.curve_cache[3]["names"]), 68)
        invoke(self.popup(), "闭眼 · 左")
        invoke(self.popup(), "张颌")
        invoke(self.popup(), "关闭")
        saved = self.project()
        s.open_project(saved)
        self.wait()
        self.assertEqual((s.first, s.last, s.frame), (98, 102, 100))
        self.assertTrue(s.vars["motion"].get())
        s.show_export()
        previous = set()
        with patch.object(s.engine, "curves", wraps=s.engine.curves) as mapper:
            for fmt in wf.FORMATS:
                with self.subTest(export=fmt):
                    s.export_format.set(fmt)
                    s.changed()
                    self.wait()
                    s.buttons["导出"].invoke()
                    self.wait()
                    path = s.last_export
                    self.assertIsNotNone(path)
                    self.assertNotIn(path, previous)
                    previous.add(path)
                    files = list(path.iterdir())
                    self.assertTrue(files and all(p.stat().st_size > 0 for p in files))
                    recipe = json.loads((path/"manifest.json").read_text("utf-8"))
                    self.assertEqual(recipe["format"], fmt)
                    self.assertTrue(recipe["controls"]["motion"])
                    self.assertEqual(recipe["controls"]["head_pitch"], 4.)
                    self.assertIn("smile", recipe["controls"])
                    if "PNG" in fmt or fmt in ("角色多视角", "三机位九宫格"):
                        expected = {"角色多视角": 5, "三机位九宫格": 10}.get(fmt, 5 if "序列" in fmt else 1)
                        pngs = list(path.glob("*.png"))
                        self.assertEqual(len(pngs), expected)
                        for png in pngs:
                            with Image.open(png) as im:
                                self.assertEqual(im.mode, "RGBA" if fmt.startswith("透明") else "RGB")
                                self.assertIsNotNone(im.getbbox())
                    elif fmt.endswith("MP4"):
                        import av
                        with av.open(str(path/"render.mp4")) as movie:
                            self.assertEqual(sum(1 for _ in movie.decode(video=0)), 5)
                            self.assertEqual(movie.streams.video[0].codec_context.width,
                                             768 if fmt.startswith("对照") else 384)
                    elif "GLB" in fmt:
                        raw = next(path.glob("*.glb")).read_bytes()
                        self.assertEqual(struct.unpack("<4sII", raw[:12]), (b"glTF", 2, len(raw)))
                    elif "OBJ" in fmt:
                        self.assertGreater((path/"head.obj").stat().st_size, 100_000)
                    elif "NPZ" in fmt:
                        reload = api.load_take(path/"performance.npz")
                        self.assertEqual(len(reload), 5)
                        np.testing.assert_allclose(reload.identity[0], s.card.identity[0])
                    elif "CSV" in fmt:
                        with (path/"curves.csv").open(encoding="utf-8-sig") as handle:
                            self.assertEqual(len(list(csv.reader(handle))), 6)
                    elif "JSON" in fmt:
                        curves = json.loads((path/"curves.json").read_text("utf8"))
                        self.assertEqual((len(curves["values"]), len(curves["names"])), (5, 68))
                    elif "Live2D" in fmt:
                        motion = json.loads((path/"performance.motion3.json").read_text("utf8"))
                        self.assertEqual(len(motion["Curves"]), 11)
                        with (path/"performance.clock.csv").open(encoding="utf8", newline="") as fp:
                            ticks = list(csv.DictReader(fp))
                        self.assertEqual(ticks[0]["delta_s_float32"], "0")
                        self.assertEqual(ticks[-1]["event"], "end")
                        self.assertAlmostEqual(float(ticks[-1]["elapsed_s"]), motion["Meta"]["Duration"], places=7)
                        manifest = json.loads((path/"manifest.json").read_text("utf8"))
                        self.assertEqual(manifest["live2d_clock"]["frame_rows"], len(ticks)-1)
                    print("EXPORT", fmt, len(files), sum(p.stat().st_size for p in files), flush=True)
            self.assertEqual(mapper.call_count, 1)
        self.assertNotIn("gmr", s.engine._models)
        self.assertNotIn("small", s.engine._models)
        print("MAPPER_CALLS 1, NO_REPEAT_ANALYSIS", flush=True)

    def test_actual_portrait_tracking_snapshot_prediction_and_release(self):
        s = self.s
        s.import_media(files=[SAMPLE/"portrait.jpg"])
        self.wait()
        s.analyze(True)
        self.wait()
        self.assertTrue(s.track.valid.all())
        project = self.project()
        self.assertTrue((project.parent/"track.npz").exists())
        s.open_project(project)
        self.wait()
        with patch.object(s.engine, "track", side_effect=AssertionError("duplicate GLR inference")):
            s.analyze()
            self.wait()
        self.assertTrue(s.take.valid.all())
        self.assertEqual(s.take.identity.shape, (1, 253))
        self.assertEqual(s.take.expression.shape, (1, 383))
        print("TRACK_SNAPSHOT_REUSE", s.take.meta.get("prediction"), flush=True)
        s.buttons["曲线"].invoke()
        self.wait()
        invoke(self.popup(), "关闭")
        s.buttons["精修表演"].invoke()
        self.wait()
        self.assertEqual(s.take.meta["refinement"]["executed_steps"], 250)
        print("JAX", s.take.meta["refinement"]["executed_steps"], flush=True)
        s.buttons["退回初始解"].invoke()
        self.wait()
        engine = s.engine
        s.release_btn.invoke()
        self.wait()
        self.assertFalse(engine._models)
        self.assertFalse(engine._geometry)
        self.assertIsNone(s.engine)
        s.template()
        self.wait()
        self.assertEqual(len(s.take), 1)
        self.assertTrue(s.take.meta["template"])
        print("MODEL_RELEASE_AND_RELOAD", flush=True)

    @unittest.skipUnless(os.environ.get("GNM_UI_CUDA") == "1", "requires a local CUDA device")
    def test_cuda_overlapped_analysis_on_trimmed_video(self):
        s = self.s
        s.cfg["device"] = next(name for name, value in wf.DEVICES.items() if value == "cuda")
        s.import_media(files=[SAMPLE/"source.mp4"])
        self.wait()
        s.trim_range(87, 107, "begin")
        s.trim_range(87, 107, "end")
        s.vars["camera"].set("384,480,192,240")
        s.changed()
        self.wait()
        self.assertIn("CUDA", s.device_info.get())
        s.buttons["分析"].invoke()
        self.wait()
        self.assertEqual(s.take.meta["pipeline"], "cpu_tracking_cuda_prediction")
        self.assertEqual(s.track.source["studio_track"], s.track_key)
        self.assertTrue(s.take.valid.all())
        self.assertEqual(s.offset, 87)
        self.assertEqual(len(s.take), 21)
        np.testing.assert_allclose(s.take.times, np.arange(87, 108) / s.fps)
        np.testing.assert_array_equal(s.take.times, s.track.times)
        np.testing.assert_allclose(s.take.K[0, :2], [[384., 0., 192.], [0., 480., 240.]])
        initial = s.take
        with patch.object(s.engine, "analyze", side_effect=AssertionError("pipeline run twice")), \
             patch.object(s.engine, "track", side_effect=AssertionError("duplicate GLR tracking")):
            s.buttons["分析"].invoke()
            self.wait()
        self.assertIsNot(initial, s.take)
        for field in ("identity", "expression", "rotations", "translation", "K", "times", "valid", "shots"):
            np.testing.assert_array_equal(getattr(s.take, field), getattr(initial, field))
        print("CUDA_PIPELINE", s.take.meta.get("prediction"), s.offset, len(s.take), flush=True)

    def test_offline_model_scan_verify_download_and_constant_rate(self):
        s = self.s
        for action in ("保存并扫描", "保存并校验", "保存并下载"):
            s.settings()
            pop = self.popup()
            invoke(pop, action)
            self.wait()
            report = self.popup()
            text = next(descendants(report, app.tk.Text)).get("1.0", "end")
            self.assertEqual(text.count("✓"), 7)
            invoke(report, "关闭")
            print("MODELS", action, 7, flush=True)
        s.convert(SAMPLE/"source.mp4", "20")
        self.wait()
        self.assertTrue(s.media.video)
        self.assertEqual((len(s.media), s.fps), (300, 20.))
        self.assertNotEqual(s.media.paths[0], SAMPLE/"source.mp4")
        print("CFR", len(s.media), s.fps, flush=True)

    def test_held_frames_preserve_vfr_cuts_audio_and_normal_reanalysis(self):
        import av
        source = self.base/"定格 与切点.mp4"
        subprocess.run([wf.ffmpeg(), "-v", "error", "-nostdin", "-n",
                        "-loop", "1", "-framerate", "10", "-i", str(SAMPLE/"portrait.jpg"),
                        "-f", "lavfi", "-i", "sine=frequency=600:sample_rate=48000:duration=1.4",
                        "-map", "0:v:0", "-map", "1:a:0", "-t", "1.4",
                        "-vf", r"select=not(eq(n\,4))", "-vsync", "vfr", "-pix_fmt", "yuv420p",
                        "-threads", "2", "-c:v", "libx264", "-crf", "0", "-c:a", "aac", str(source)],
                       check=True, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        with av.open(str(source)) as reader:
            times = np.array([f.time for f in reader.decode(video=0)])
        times -= times[0]
        s = self.s
        self.assertFalse(s.hold_button.winfo_manager())
        s.import_media(files=[source])
        self.wait()
        self.assertTrue(s.media.variable_timing)
        self.assertTrue(s.hold_button.winfo_manager())
        s.shot_cuts = (6,)
        s.trim_range(1, 10, "begin")
        s.trim_range(1, 10, "end")
        self.wait()
        with patch.object(app.messagebox,"askokcancel",return_value=False) as confirm:
            s.hold_button.invoke()
            confirm.assert_called_once()
        self.assertIsNone(s.take)
        with patch.object(app.messagebox,"askokcancel",return_value=True):
            s.hold_button.invoke()
        self.wait()
        track_key = s.track_key
        self.assertIsNotNone(track_key)
        self.assertTrue(s.take.valid.all())
        self.assertEqual(s.take.meta["cut_frames"], [5])
        self.assertIn("复用 8 帧",s.analysis_summary())
        np.testing.assert_array_equal(s.take.shots, [0]*5+[1]*5)
        for pos in (0,5):
            self.assertFalse(np.diff(s.take.expression[pos:pos+5],axis=0).any())
        snapshot = self.project()
        s.open_project(snapshot)
        self.wait()
        self.assertEqual(s.take.meta["hold_analysis"]["analyzed"],2)
        self.assertEqual(s.track_key, track_key)
        self.assertIsNotNone(s.track)
        for item in (s.track,s.take):
            np.testing.assert_allclose(item.times,times[1:11],rtol=0,atol=1e-9)
        s.show_export()
        s.export_format.set("对照视频 MP4")
        s.changed()
        s.buttons["导出"].invoke()
        self.wait()
        with av.open(str(next(s.last_export.glob("*.mp4")))) as output:
            self.assertEqual(len(output.streams.audio),1)
            actual = [f.time for f in output.decode(video=0)]
            np.testing.assert_allclose(actual,times[1:11]-times[1],rtol=0,atol=1e-6)
        s.vars["camera"].set("445,449,192,240")
        with patch.object(app.messagebox,"askokcancel",return_value=True), \
             patch.object(s.engine, "analyze", side_effect=AssertionError("duplicate tracking")):
            s.hold_button.invoke()
            self.wait()
        self.assertTrue(s.take.meta["hold_analysis"]["reused_track"])
        np.testing.assert_array_equal(s.take.K[0],[[445,0,192],[0,449,240],[0,0,1]])
        np.testing.assert_allclose(s.take.times,times[1:11],rtol=0,atol=1e-9)
        s.buttons["分析"].invoke()
        self.wait()
        self.assertNotEqual(s.track_key, track_key)
        self.assertNotIn("hold_analysis",s.track.source)
        self.assertNotIn("hold_analysis",s.take.meta)
        self.assertIsNotNone(s.track_key)
        self.assertEqual(s.take.meta["cut_frames"], [5])
        self.assertEqual(len(s.take),10)

    def test_real_trimmed_variable_video_refine_reopen_render_and_reload(self):
        import av
        source = self.base / "时间戳与原声.mp4"
        subprocess.run([wf.ffmpeg(), "-v", "error", "-nostdin", "-n", "-i", str(SAMPLE/"source.mp4"),
                        "-f", "lavfi", "-i", "sine=frequency=500:sample_rate=48000:duration=2.4",
                        "-map", "0:v:0", "-map", "1:a:0", "-t", "2.4",
                        "-vf", r"select=lt(n\,10)+not(mod(n\,2))", "-vsync", "vfr",
                        "-threads", "2", "-c:v", "libx264", "-crf", "12", "-c:a", "aac", str(source)],
                       check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with av.open(str(source)) as reader:
            stamps = np.array([frame.time for frame in reader.decode(video=0)])
            stamps -= stamps[0]
        s = self.s
        s.import_media(files=[source])
        self.wait()
        self.assertTrue(s.media.variable_timing)
        self.assertEqual(len(s.media), len(stamps))
        start, stop = 2, len(stamps)-1
        s.trim_range(start, stop-1, "begin")
        s.trim_range(start, stop-1, "end")
        s.buttons["分析"].invoke()
        self.wait()
        self.assertTrue(s.take.valid.all())
        self.assertFalse(s.vars["fast_video"].get())
        s.buttons["精修表演"].invoke()
        self.wait()
        baseline = s.take
        reference = baseline.meta["refinement"]
        # This sample has one shot, one calibration and one temporal window.
        self.assertEqual((reference["steps"], reference["executed_steps"]), (250, 500))
        self.assertFalse(reference.get("fast_video"))
        self.assertEqual(reference["segments"][0]["solver"], "full")
        s.buttons["退回初始解"].invoke()
        self.wait()
        s.checks["fast_video"].invoke()
        self.assertTrue(s.vars["fast_video"].get())
        s.buttons["精修表演"].invoke()
        self.wait()
        accelerated = s.take.meta["refinement"]
        self.assertTrue(accelerated["fast_video_requested"])
        self.assertTrue(accelerated["fast_video"])
        self.assertEqual(accelerated["segments"][0]["solver"], "compact_video")
        self.assertEqual(accelerated["executed_steps"], reference["executed_steps"])
        np.testing.assert_array_equal(s.take.valid, baseline.valid)
        print("VFR_REFINE", len(baseline), "steps", reference["executed_steps"],
              accelerated["executed_steps"], "max_translation_m",
              float(np.max(np.abs(baseline.translation-s.take.translation))), flush=True)
        recorded = self.project()
        s.open_project(recorded)
        self.wait()
        for item in (s.track, s.original_take, s.take):
            np.testing.assert_allclose(item.times, stamps[start:stop], rtol=0, atol=1e-9)
        self.assertEqual(s.take.meta["refinement"]["executed_steps"], 500)
        self.assertTrue(s.vars["fast_video"].get())
        self.assertEqual(s.take.first_frame, start)
        self.assertAlmostEqual(s.take.meta["source_last_duration_seconds"], stamps[stop]-stamps[stop-1])
        s.show_export()
        for fmt in ("对照视频 MP4", "OpenXR JSON", "表演参数 NPZ"):
            s.export_format.set(fmt)
            s.changed()
            s.buttons["导出"].invoke()
            self.wait()
            if fmt.endswith("MP4"):
                recipe = json.loads((s.last_export/"manifest.json").read_text("utf-8"))
                self.assertTrue(recipe["refinement"]["fast_video"])
                self.assertTrue(recipe["controls"]["fast_video"])
                with av.open(str(s.last_export/"render.mp4")) as output:
                    actual = [frame.time for frame in output.decode(video=0)]
                    np.testing.assert_allclose(actual, stamps[start:stop]-stamps[start], atol=1e-6, rtol=0)
                    self.assertEqual(len(output.streams.audio), 1)
            elif fmt.endswith("JSON"):
                curves = json.loads((s.last_export/"curves.json").read_text("utf-8"))
                self.assertEqual(curves["frames"], list(range(start, stop)))
                np.testing.assert_allclose(curves["times"], stamps[start:stop], rtol=0, atol=1e-9)
        with patch.object(s.engine, "track", side_effect=AssertionError("repeated GLR after reopening")):
            s.buttons["分析"].invoke()
            self.wait()
        with patch.object(app.filedialog, "askopenfilename", return_value=str(s.last_export/"performance.npz")):
            s.import_take()
        self.wait()
        self.assertEqual((s.offset, s.first, s.last), (start, start, stop-1))
        self.assertEqual(s.timeline.visible(), (start, stop-1))
        np.testing.assert_allclose(s.take.times, stamps[start:stop], rtol=0, atol=1e-9)
        s.import_media(relink=True, files=[source])
        self.wait()
        self.assertEqual(s.timeline.visible(), (0, len(stamps)-1))
        self.assertEqual((s.offset, s.first, s.last), (start, start, stop-1))
        np.testing.assert_allclose(s.take.times, stamps[start:stop], rtol=0, atol=1e-9)
        self.assertEqual(s.media.paths[0], source.resolve())
        print("VFR_GLROBS_JAX_MP4_OPENXR_NPZ", len(stamps), len(s.take), len(actual), flush=True)

    @unittest.skipUnless(os.environ.get("GNM_UI_DEVICES") == "1", "requires CUDA and LiteRT GPU")
    def test_switch_devices_and_memory_modes_without_restarting(self):
        s = self.s
        s.import_media(files=[SAMPLE/"source.mp4"])
        self.wait()
        s.trim_range(5, 9, "begin")
        s.trim_range(5, 9, "end")
        self.wait()
        cpu = None
        fields = ("identity", "expression", "rotations", "translation", "K", "valid")
        for device, quality, low in (("cpu", "fast", False), ("cpu", "quality", False),
                                     ("cuda", "fast", False), ("cuda", "fast", True),
                                     ("gpu", "fast", False), ("cpu", "fast", False)):
            with self.subTest(device=device, quality=quality, low_memory=low):
                last_engine, last_take = s.engine, s.take
                s.settings()
                pop = self.popup()
                combos = list(descendants(pop, app.ttk.Combobox))
                combos[0].current(list(wf.DEVICES.values()).index(device))
                combos[1].current(list(wf.QUALITIES.values()).index(quality))
                if s.cfg["low_memory"] != low:
                    next(descendants(pop, app.ttk.Checkbutton)).invoke()
                invoke(pop, "保存设置")
                self.wait()
                if last_engine is not None:
                    self.assertFalse(last_engine._models)
                    self.assertFalse(last_engine._geometry)
                self.assertIs(s.take, last_take)
                self.assertEqual(wf.paths_from_settings(self.settings), s.cfg)
                s.buttons["分析"].invoke()
                self.wait()
                self.assertIsNot(s.take, last_take)
                self.assertEqual(s.engine.device, device)
                self.assertEqual(s.engine.low_memory, low)
                self.assertTrue(s.take.valid.all())
                self.assertEqual(len(s.take), 5)
                for field in fields:
                    self.assertTrue(np.isfinite(getattr(s.take, field)).all(), field)
                if low:
                    self.assertNotIn("pipeline", s.take.meta)
                if cpu is None:
                    cpu = s.take
                elif device == "cpu" and quality == "fast":
                    for field in fields:
                        np.testing.assert_array_equal(getattr(s.take, field), getattr(cpu, field))
                print("DEVICE", device, quality, low, s.take.meta.get("prediction"),
                      "identity", float(np.abs(s.take.identity - cpu.identity).max()),
                      "expression", float(np.abs(s.take.expression - cpu.expression).max()),
                      flush=True)
        s.release_btn.invoke()
        self.wait()
        self.assertIsNone(s.engine)

    def test_single_frame_local_expressions_and_animation(self):
        s = self.s
        s.template()
        self.wait()
        self.assertEqual(set(app.EXPRESSIONS), set(api.LOCAL_EXPRESSIONS))
        s.face_group.toggle()
        s.buttons["扩展为动画"].invoke()
        invoke(self.popup(), "创建动画")
        self.wait()
        self.assertEqual((len(s.take), s.fps), (30, 30.))
        self.assertTrue(s.take.meta.get("generated_timeline"))
        s.buttons["记录首帧表情"].invoke()
        for name in app.EXPRESSIONS:
            s.parameters[name]._set(.3)
            self.wait()
            self.assertIsNotNone(s.current_image.getbbox())
            self.assertIn(name, s.edited(s.controls()).meta["local_expressions"])
        s.buttons["记录尾帧表情"].invoke()
        s.checks["expression_motion"].invoke()
        self.wait()
        edited = s.edited(s.controls())
        np.testing.assert_allclose(edited.expression[0], s.take.expression[0])
        self.assertGreater(np.linalg.norm(edited.expression[-1]-edited.expression[0]), .01)
        np.testing.assert_allclose(edited.expression[13], edited.expression[-1]*13/29,
                                   atol=1e-5, rtol=1e-5)
        self.assertFalse(s.take.expression.any())
        project = self.project()
        s.open_project(project)
        self.wait()
        np.testing.assert_allclose(s.edited(s.controls()).expression, edited.expression)
        s.show_export()
        s.export_format.set("动画 GLB · 实验")
        s.changed()
        s.buttons["导出"].invoke()
        self.wait()
        path = s.last_export/"performance.glb"
        self.assertGreater(path.stat().st_size, 1_000_000)
        print("TEMPLATE_TRANSITION", len(edited), len(app.EXPRESSIONS), path.stat().st_size, flush=True)


if __name__ == "__main__":
    unittest.main()

