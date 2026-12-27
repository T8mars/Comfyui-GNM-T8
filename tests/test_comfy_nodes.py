"""Portable checks for schema, wiring and file safety. Tensor cases need PyTorch."""

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest

if __package__:
    from ._contexts import TestCase
else:
    from _contexts import TestCase
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ComfyUI_GNM import host
from ComfyUI_GNM import nodes as n

ROOT = Path(__file__).resolve().parents[1]
FLOW = ROOT / "ComfyUI_GNM" / "example_workflows"
try:
    import torch
except ImportError:
    torch = None


class TestWiring(TestCase):
    def test_cold_import(self):
        # An embeddable interpreter can omit cwd and hard-code site-packages
        # in its ._pth despite -S. Keep only stdlib, then load this exact pack.
        package = Path(os.environ.get("GNM_TEST_PACKAGE", ROOT / "ComfyUI_GNM")).resolve()
        cmd = """
import sys
from pathlib import Path
import importlib.util
sys.path[:] = [p for p in sys.path if p and not {'site-packages','dist-packages'}.intersection(Path(p).parts)]
spec = importlib.util.spec_from_file_location('ComfyUI_GNM', Path(sys.argv[1]) / '__init__.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
assert len(m.NODE_CLASS_MAPPINGS) == 16
assert not {'torch','numpy','gnmstudio','jax','tensorflow','cv2','av','numba'}.intersection(sys.modules)
"""
        subprocess.run([sys.executable, "-I", "-B", "-S", "-c", cmd, str(package)], check=True, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": ""})

    def test_examples(self):
        paths = sorted(FLOW.glob("*.json"))
        self.assertEqual(len(paths), 4)
        paths.append(FLOW.parent / "extras" / "05_LongVideo.json")
        paths.append(FLOW.parent / "extras" / "06_RepairShot.json")
        paths.append(FLOW.parent / "extras" / "07_Animation.json")
        paths.append(FLOW.parent / "extras" / "08_ResumeTake.json")
        classes = {node.__name__: node for node in n.NODES}
        for path in paths:
            with self.subTest(path=path.name):
                graph = json.loads(path.read_text("utf-8"))
                self.assertEqual(graph["version"], 0.4)
                nodes = {node["id"]: node for node in graph["nodes"]}
                self.assertEqual(len(nodes), graph["last_node_id"])
                self.assertEqual(len(graph["links"]), graph["last_link_id"])
                inputs = {}
                for num, src, si, dst, di, kind in graph["links"]:
                    out = nodes[src]["outputs"][si]
                    inp = nodes[dst]["inputs"][di]
                    self.assertIn(num, out["links"])
                    self.assertEqual(inp["link"], num)
                    self.assertEqual(out["type"], kind)
                    self.assertIn(inp["type"], ("*", kind))
                    inputs[nodes[dst]["type"], inp["name"]] = nodes[src]["type"], si
                for node in nodes.values():
                    if node["type"] not in classes:
                        self.assertFalse(node["type"].startswith("GNM"))
                        continue
                    cls = classes[node["type"]]
                    self.assertEqual(tuple(x["type"] for x in node["outputs"]), cls.RETURN_TYPES)
                    ports = {p["name"]: p for p in node["inputs"]}
                    widgets = iter(node["widgets_values"])
                    for group, fields in cls.INPUT_TYPES().items():
                        for name, (kind, *_) in fields.items():
                            # The 1.1 workflows stay byte-for-byte identical. The
                            # host creates newly appended controls on load.
                            if group == "optional" and name == "cut_frames":
                                self.assertIn(cls, (n.GNMDetectTrack, n.GNMAnalyzeVideo))
                                self.assertEqual(kind, "STRING")
                                self.assertEqual(fields[name][1]["default"], "")
                                self.assertEqual(next(widgets, ""), "")
                                continue
                            if group == "optional" and cls is n.GNMAnalyzeVideo:
                                if name == "repair_take" and name not in ports:
                                    self.assertEqual(kind, "GNM_PARAMS")
                                    continue
                                if name == "anchor_frame":
                                    self.assertEqual(fields[name][1]["default"], 0)
                                    anchor = 7 if path.name.startswith("06") and node["id"] == 14 else 0
                                    self.assertEqual(next(widgets, 0), anchor)
                                    continue
                            if isinstance(kind, list):
                                self.assertIn(next(widgets), kind)
                            elif kind in ("STRING", "FLOAT", "INT", "BOOLEAN"):
                                next(widgets)
                            else:
                                self.assertEqual(ports[name]["type"], kind)
                                if group == "required":
                                    self.assertIsNotNone(ports[name]["link"])
                    self.assertEqual(list(widgets), [])
                if path.name[:2] in ("01", "02"):
                    self.assertEqual(inputs["GNMPredictHead", "images"], inputs["GNMDetectTrack", "images"])
                    self.assertEqual(inputs["GNMPredictHead", "track"], ("GNMDetectTrack", 0))
                if path.name.startswith("02"):
                    self.assertEqual(inputs["CreateVideo", "audio"], ("GetVideoComponents", 1))
                    self.assertEqual(inputs["CreateVideo", "fps"], ("GetVideoComponents", 2))
                    self.assertEqual(inputs["GNMDetectTrack", "fps"], inputs["CreateVideo", "fps"])
                    self.assertEqual(inputs["GetVideoComponents", "video"], ("Video Slice", 0))
                    self.assertEqual(inputs["GNMEditRetarget", "assets"], ("GNMLoadAssets", 0))
                if path.name.startswith("03"):
                    self.assertEqual(inputs["SaveGLB", "mesh"], ("GNMToMesh", 0))
                    self.assertEqual(inputs["Preview3DAdvanced", "model_3d"], ("MeshToFile3D", 0))
                    self.assertEqual(inputs["Preview3DAdvanced", "camera_info"], ("CreateCameraInfo", 0))
                    self.assertEqual(inputs["CreateCameraInfo", "mesh"], ("GNMToMesh", 0))
                    self.assertEqual(nodes[6]["widgets_values"][1:], [1024, 1024])
                    self.assertNotIn("Last Time Model File", nodes[6]["properties"])
                if path.name.startswith("04"):
                    self.assertEqual(inputs["GNMSaveTake", "curves"], ("GNMExpressionCurves", 0))
                if path.name.startswith("05"):
                    self.assertEqual(inputs["GNMAnalyzeVideo", "video"], ("Video Slice", 0))
                    self.assertEqual(inputs["GNMRenderVideo", "source"], ("Video Slice", 0))
                    self.assertEqual(inputs["GNMRenderVideo", "params"], ("GNMAnalyzeVideo", 0))
                    self.assertEqual(inputs["SaveVideo", "video"], ("GNMRenderVideo", 0))
                    self.assertFalse(any(n["type"] == "GetVideoComponents" for n in nodes.values()))
                if path.name.startswith("06"):
                    wires = {(dst, di): (src, si) for _, src, si, dst, di, _ in graph["links"]}
                    self.assertEqual(nodes[1]["widgets_values"][0], "dual.mp4")
                    self.assertEqual(nodes[3]["widgets_values"][:4], ["auto", "all", "auto", "fast"])
                    self.assertEqual(nodes[4]["widgets_values"], [2, "64,58,336,478", False, "", 0])
                    self.assertEqual(nodes[14]["widgets_values"], [2, "448,58,720,478", False, "", 7])
                    self.assertEqual(nodes[14]["inputs"][2]["name"], "repair_take")
                    self.assertEqual(nodes[7]["widgets_values"][0], "overlay")
                    self.assertEqual(wires[4, 0], wires[14, 0])
                    self.assertEqual(wires[7, 2], wires[14, 0])
                    self.assertEqual(wires[14, 2], (4, 0))
                    self.assertEqual(wires[5, 0], (4, 0))
                    self.assertEqual(wires[15, 0], (14, 0))
                    self.assertEqual(wires[7, 1], (14, 0))
                    self.assertEqual(wires[8, 0], (7, 0))
                    self.assertFalse(any(n["type"] == "GNMLoadTake" for n in nodes.values()))
                if path.name.startswith("07"):
                    self.assertEqual(inputs["GNMSaveAnimatedGLB", "params"], ("GNMAnalyzeVideo", 0))
                    self.assertEqual(inputs["GNMSaveLive2D", "curves"], ("GNMExpressionCurves", 0))
                    self.assertEqual(inputs["GNMSaveTake", "params"], ("GNMAnalyzeVideo", 0))
                if path.name.startswith("08"):
                    self.assertEqual(inputs["GNMTakeRange", "params"], ("GNMLoadTake", 0))
                    self.assertEqual(inputs["GNMTakeRange", "source"], ("LoadVideo", 0))
                    self.assertEqual(inputs["GNMRenderVideo", "source"], ("GNMTakeRange", 1))
                    self.assertEqual(inputs["GNMRenderVideo", "params"], ("GNMEditRetarget", 0))


class TestHostBoundary(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.paths = [self.base / "中文 路径" / "gnm", self.base / "backup" / "gnm"]
        for path in self.paths:
            path.mkdir(parents=True)
        folder_paths = types.SimpleNamespace(
            get_output_directory=lambda: str(self.base / "output"),
            get_input_directory=lambda: str(self.base / "input"),
            get_temp_directory=lambda: str(self.base / "temp"),
            get_folder_paths=lambda name: list(map(str, self.paths)),
        )
        # patch.dict(sys.modules) would also evict newly imported binary modules
        # such as numpy.fft, which cannot be reloaded in the same interpreter.
        if "folder_paths" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "folder_paths", sys.modules["folder_paths"])
        else:
            self.addCleanup(sys.modules.pop, "folder_paths", None)
        sys.modules["folder_paths"] = folder_paths
        self.enterContext(patch.object(host, "interrupt"))
        self.enterContext(patch.object(host, "progress", return_value=lambda *args: None))

    def test_roots_cache_and_alias(self):
        self.assertEqual(host.resolve_roots("auto"), self.paths)
        self.assertEqual(host.resolve_roots(list(host.roots())[1]), self.paths[1:])
        with self.assertRaises(ValueError):
            host.resolve_roots("missing")
        calls = []
        def fingerprint(roots, scope):
            calls.append(scope)
            return scope
        api = types.SimpleNamespace(fingerprint=fingerprint)
        with patch.object(host, "core", return_value=api):
            small = n.GNMLoadAssets.IS_CHANGED(scope="track")
            large = n.GNMLoadAssets.IS_CHANGED(scope="track", quality="quality")
            self.assertEqual(calls, ["small", "large"])
            self.assertNotEqual(small, large)
            self.assertRegex(small, "^[0-9a-f]{64}$")
            self.assertRegex(large, "^[0-9a-f]{64}$")
            self.assertNotEqual(n.GNMLoadAssets.IS_CHANGED(scope="mapper"), n.GNMLoadAssets.IS_CHANGED())
            n.GNMLoadAssets.IS_CHANGED(scope="shape")
            self.assertEqual(calls[-3:], ["small", "shape", "openxr"])
            n.GNMLoadAssets.IS_CHANGED(scope="shape", quality="review")
            self.assertEqual(calls[-3:], ["large", "shape", "openxr"])
        local = self.paths[0] / "v4_0/shape/gnm_head.npz"
        summary = host.display_report(f"{local}\n{local.as_posix()}\n{str(local)!r}", self.paths)
        self.assertNotIn(str(self.base), summary)
        self.assertNotIn(self.base.as_posix(), summary)
        self.assertEqual(summary.count("[1 · gnm]"), 3)

    def test_review_uses_both_tracking_fingerprints_and_keeps_old_defaults(self):
        options, spec = n.GNMLoadAssets.INPUT_TYPES()["required"]["quality"]
        self.assertEqual(options, ["fast", "quality", "review"])
        self.assertEqual(spec["default"], "fast")
        self.assertIn("大模型复核", spec["tooltip"])
        state = {"small": "s1", "large": "l1", "all": "all"}
        api = types.SimpleNamespace(fingerprint=lambda roots, scope: state[scope])
        with patch.object(host, "core", return_value=api):
            def key(quality, verify=False):
                return n.GNMLoadAssets.IS_CHANGED(scope="track", quality=quality, verify=verify)
            original = {quality: key(quality) for quality in options}
            state["large"] = "l2"
            self.assertEqual(key("fast"), original["fast"])
            self.assertNotEqual(key("review"), original["review"])
            state.update(small="s2", large="l1")
            self.assertEqual(key("quality"), original["quality"])
            self.assertNotEqual(key("review"), original["review"])
            self.assertNotEqual(key("review", True), key("review"))
            self.assertRaisesRegex(ValueError, "质量", key, "other")

    def test_crop_grid_is_opt_in_and_separates_tracking_cache(self):
        options = n.GNMLoadAssets.INPUT_TYPES()["optional"]
        self.assertEqual(list(options)[-2:], ["verify", "portable_crops"])
        self.assertIs(options["portable_crops"][1]["default"], False)
        key = n.GNMLoadAssets.IS_CHANGED
        self.assertEqual(key(scope="track"), key(scope="track", portable_crops=False))
        self.assertNotEqual(key(scope="track"), key(scope="track", portable_crops=True))
        assets, report = n.GNMLoadAssets.run(scope="track", portable_crops=True)
        with assets.engine("track") as engine:
            self.assertIs(engine.portable_crops, True)
        self.assertIn("跨平台裁剪", report)

    def test_tensor_options_are_appended_without_renumbering_older_devices(self):
        devices, options = n.GNMLoadAssets.INPUT_TYPES()["required"]["device"]
        self.assertEqual(devices, ["auto", "cpu", "gpu", "cuda", "tensor", "tensor_exact", "cuda_base"])
        self.assertEqual(options["default"], "auto")
        self.assertIn("FP32", options["tooltip"])
        self.assertIn("逐帧", options["tooltip"])
        self.assertEqual(len({n.GNMLoadAssets.IS_CHANGED(device=device) for device in devices}), len(devices))

    def test_prediction_and_manifest_keep_actual_tensor_fallback(self):
        from gnmstudio import takes
        params = takes.initialize(takes.blank(3, 40, 28, 10., mode="video"), np.eye(3))
        status = dict(backend_name="CUDA Tensor Core + CUDA FP32", checks=2, tensor_frames=2,
                      fp32_frames=1, fallback_reason="精度复核", requested="tensor", exact=False)
        params.meta.update(prediction=status["backend_name"], tensor_core=status)
        name, = n.GNMSaveTake.run("tensor", params=params)
        file = self.base / "output" / name / "take.npz"
        manifest = file.with_name("manifest.json")
        self.assertEqual(json.loads(manifest.read_text("utf8"))["tensor_core"], status)
        _, text = n.GNMLoadTake.run()
        self.assertEqual(json.loads(text)["tensor_core"], status)
        self.assertTrue(json.loads(text)["manifest_checked"])
        params.meta["tensor_core"]["tensor_frames"] = 1
        takes.save_take(file, params)
        with self.assertRaisesRegex(ValueError, "校验"):
            n.GNMLoadTake.run()
        with self.assertRaisesRegex(ValueError, "校验"):
            n.GNMLoadTake.IS_CHANGED()
        # An independently imported NPZ need not carry a plug-in manifest.
        imported = self.base / "input/take.npz"
        imported.parent.mkdir()
        imported.write_bytes(file.read_bytes())
        (imported.parent / "manifest.json").write_text("{}", "utf8")
        _, text = n.GNMLoadTake.run("input", "take.npz")
        self.assertFalse(json.loads(text)["manifest_checked"])

    def test_generated_outputs_cache_the_success_not_a_deleted_file(self):
        for cls, kind in ((n.GNMSaveTake, "take"), (n.GNMSaveAnimatedGLB, "glb"), (n.GNMSaveLive2D, "live2d")):
            with self.subTest(kind=kind):
                before = cls.IS_CHANGED()
                with host.new_output("saved", kind=kind) as (pending, name):
                    (pending / "nested").mkdir()
                    (pending / "nested" / "result").write_bytes(b"ok")
                self.assertEqual(cls.IS_CHANGED(), before)
                result = self.base / "output" / name / "nested" / "result"
                result.rename(self.base / (kind + "_moved"))
                self.assertNotEqual(cls.IS_CHANGED(), before)
        original = n.GNMRenderVideo.IS_CHANGED()
        with host.temporary_video() as (partial, result):
            partial.write_bytes(b"ok")
        self.assertEqual(n.GNMRenderVideo.IS_CHANGED(), original)
        result.rename(self.base / "moved.mp4")
        self.assertNotEqual(n.GNMRenderVideo.IS_CHANGED(), original)

    def test_never_replaces_created_targets_on_publication(self):
        with self.assertRaises(FileExistsError):
            with host.new_output("safe") as (pending, name):
                protected = self.base / "output" / name
                protected.mkdir()
                (protected / "preserve.txt").write_text("original", "utf8")
                (pending / "preserve.txt").write_text("new", "utf8")
        self.assertEqual((protected / "preserve.txt").read_text("utf8"), "original")
        self.assertFalse(pending.exists())
        with self.assertRaises(FileExistsError):
            with host.temporary_video() as (partial, result):
                result.write_bytes(b"original")
                partial.write_bytes(b"new")
        self.assertEqual(result.read_bytes(), b"original")
        self.assertFalse(partial.exists())

    def test_video_fingerprint_is_full_private_and_scoped_to_one_prompt(self):
        from ComfyUI_GNM import cache
        from gnmstudio import api
        path = self.base / "input/sample.mp4"
        path.parent.mkdir()
        path.write_bytes(b"0" * 1024**2)
        original = path.stat()
        sample = api.video_sample_hash(path)
        class Prompt:
            graph = {
                "1": dict(class_type="LoadVideo", inputs=dict(file=path.name)),
                "2": dict(class_type="VideoTrim", inputs=dict(video=["1", 0])),
                "3": dict(class_type="VideoCrop", inputs=dict(video=["2", 0])),
                "4": dict(class_type="GNMAnalyzeVideo", inputs=dict(video=["3", 0])),
            }
            has_node = graph.__contains__
            get_node = graph.__getitem__
        with patch.object(sys.modules["folder_paths"], "annotated_filepath",
                          lambda name: (name, None), create=True), \
                patch.object(cache, "_context", return_value=(Prompt(), "4")) as current, \
                patch.object(api, "video_content_hash", wraps=api.video_content_hash) as digest:
            first = n.GNMAnalyzeVideo.IS_CHANGED(video=None)
            self.assertRegex(first, "^[a-f0-9]{64}$")
            self.assertEqual(n.GNMAnalyzeVideo.IS_CHANGED(video=None), first)
            self.assertEqual(digest.call_count, 1)
            with path.open("r+b") as stream:
                stream.seek(131072)
                stream.write(b"different")
            os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
            self.assertEqual(api.video_sample_hash(path), sample)
            with self.assertRaisesRegex(ValueError, "改变"):
                cache.content(path, video=True)
            current.return_value = Prompt(), "4"
            self.assertNotEqual(n.GNMAnalyzeVideo.IS_CHANGED(video=None), first)
            self.assertEqual(digest.call_count, 2)

    def test_atomic_output_and_same_name_reload(self):
        with self.assertRaises(ValueError), host.new_output("../../escape"):
            pass
        with self.assertRaises(RuntimeError), host.new_output("take") as (directory, _):
            (directory / "take.npz").write_bytes(b"partial")
            raise RuntimeError("cancel")
        self.assertEqual(list(host.output_root().iterdir()), [])
        with host.new_output("role") as (directory, _):
            (directory / "take.npz").write_bytes(b"first")
        original = host.take_file("output/GNM", "@latest")
        before = n.GNMLoadTake.IS_CHANGED()
        self.assertRegex(before, "^[0-9a-f]{64}$")
        original.write_bytes(b"other")
        self.assertNotEqual(n.GNMLoadTake.IS_CHANGED(), before)
        with host.new_output("performance") as (directory, _):
            (directory / "take.npz").write_bytes(b"second")
        self.assertEqual(original, host.take_file("output/GNM", "@role"))
        for bad in ("../x.npz", "C:/x.npz", r"\\server\x.npz", "a/../../x.npz"):
            with self.assertRaises(ValueError):
                host.take_file("input", bad)

    def test_stale_component_detection_uses_object_identity_not_equal_pixels(self):
        import gc
        import weakref
        from ComfyUI_GNM import cache
        batch = np.ones((1, 3, 5, 3), dtype=np.float32)
        reference, key = weakref.ref(batch), id(batch)
        with patch.object(cache, "image_origin", return_value="first") as origin:
            self.assertEqual(cache.check_image_batch(batch), "first_observation")
            self.assertEqual(cache.check_image_batch(batch), "same_batch_and_file")
            origin.return_value = "audio-replaced"
            with self.assertRaisesRegex(ValueError, "旧批次"):
                cache.check_image_batch(batch)
            self.assertEqual(cache.check_image_batch(batch.copy()), "first_observation")
        del batch
        gc.collect()
        self.assertIsNone(reference())
        self.assertNotIn(key, cache._batches)

    def test_cache_probe_does_not_consume_a_pending_interrupt(self):
        from ComfyUI_GNM import cache
        path = self.base / "video.mp4"
        path.write_bytes(b"x" * 64)
        module = types.SimpleNamespace(processing_interrupted=lambda: True)
        with patch.dict(sys.modules, {"comfy.model_management": module}), \
                patch.object(host, "interrupt") as consume, self.assertRaises(InterruptedError):
            cache.content(path, video=True, fingerprint=True)
        consume.assert_not_called()

    def test_atomic_temp_video_and_cancel_after_encode(self):
        with self.assertRaises(RuntimeError), patch.object(host, "interrupt", side_effect=RuntimeError("cancel")):
            with host.temporary_video() as (pending, result):
                pending.write_bytes(b"partial")
        self.assertFalse(pending.exists())
        self.assertFalse(result.exists())
        with host.temporary_video() as (pending, result):
            pending.write_bytes(b"complete")
            self.assertFalse(result.exists())
        self.assertFalse(pending.exists())
        self.assertEqual(result.read_bytes(), b"complete")

    def test_digest_supports_interruption_between_chunks(self):
        import hashlib
        file = self.base / "take.npz"
        raw = b"m" * (4 * 1024**2 + 13)
        file.write_bytes(raw)
        with patch.object(host, "interrupt", side_effect=[None, RuntimeError("cancel")]):
            with self.assertRaisesRegex(RuntimeError, "cancel"):
                host.digest(file)
        self.assertEqual(host.digest(file), hashlib.sha256(raw).hexdigest())

    def test_frame_controls_cover_the_full_take_limit(self):
        for node, name, limit in (
            (n.GNMToMesh, "frame", 199999), (n.GNMExpressionCurves, "frame", 199999),
            (n.GNMEditRetarget, "neutral", 199999), (n.GNMLoadTake, "start", 199999),
            (n.GNMLoadTake, "stop", 200000),
        ):
            self.assertEqual(node.INPUT_TYPES()["required"][name][1]["max"], limit)

    def test_saved_vfr_subclip_timing_and_curve_alignment(self):
        from gnmstudio import takes
        original = takes.initialize(takes.blank(5, 40, 28, 10, mode="video"), np.eye(3))
        original.valid[:] = True
        original.times[:] = [0., .14, .2, .34, .4]
        original.meta.update(source_first_frame=0, source_last_time_seconds=.4, source_last_duration_seconds=.09)
        folder, = n.GNMSaveTake.run("video", params=original)
        filename = Path(folder).name + "/take.npz"
        selected, _ = n.GNMLoadTake.run(file=filename, start=1, stop=3)
        np.testing.assert_array_equal(selected.times, [.14, .2])
        self.assertEqual(selected.meta["source_first_frame"], 1)
        self.assertAlmostEqual(selected.meta["source_last_time_seconds"], .2)
        self.assertAlmostEqual(selected.meta["source_last_duration_seconds"], .14)
        final, _ = n.GNMLoadTake.run(file=filename, start=3)
        self.assertEqual(final.meta["source_first_frame"], 3)
        self.assertEqual(final.meta["source_last_duration_seconds"], .09)
        curves = dict(valid=[True, True], fps=10., times=final.times.tolist())
        with self.assertRaisesRegex(ValueError, "时间戳"):
            n.GNMSaveTake.run("invalid", "json", selected, curves)
        self.assertFalse(list(host.output_root().glob("invalid_*")))
        curves["times"] = selected.times.tolist()
        for key, values in (("valid", [True, False]), ("shots", [0, 1]), ("frames", [0, 1]),
                            ("interpolated", [False, True])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "不一致"):
                n.GNMSaveTake.run("invalid", "json", selected, dict(curves, **{key: values}))
        self.assertFalse(list(host.output_root().glob("invalid_*")))
        output, = n.GNMSaveTake.run("aligned", "json", selected, curves)
        self.assertTrue((host.output_root() / Path(output).name / "curves.json").is_file())

    def test_cache_bounded_per_stage_and_release_on_interrupt(self):
        class Session:
            def __init__(self, roots, **kw):
                self.low_memory = kw["low_memory"]
                self.released = []

            def release(self, stage):
                self.released.append(stage)

            def close(self):
                self.released.append("close")

        cpu = n.Assets(self.paths, "all", "cpu", "fast", 2, "reuse")
        gpu = n.Assets(self.paths, "predict", "gpu", "fast", 2, "reuse")
        low = n.Assets(self.paths, "predict", "cpu", "fast", 2, "low_memory")
        with patch.object(host, "core", return_value=types.SimpleNamespace(Engine=Session)):
            with cpu.engine("track") as session:
                self.assertFalse(session.low_memory)
            with cpu.engine("predict") as reuse:
                self.assertIs(session, reuse)
            with gpu.engine("predict") as accelerated:
                self.assertEqual(session.released, ["predict"])
            with self.assertRaises(RuntimeError), gpu.engine("predict"):
                raise RuntimeError("interrupted")
            self.assertEqual(accelerated.released, ["predict"])
            with gpu.engine("predict") as again:
                self.assertIs(again, accelerated)
            with low.engine("predict") as standby:
                self.assertTrue(standby.low_memory)
            self.assertEqual(accelerated.released, ["predict", "predict"])
            self.assertEqual(standby.released, ["close"])
            self.assertIsNone(low._engine)
            with self.assertRaises(ValueError), gpu.engine("track"):
                pass

    def test_smoothing_preserves_cuts_and_gaps(self):
        valid = [True, True, False, True, True]
        class Params:
            mode = "video"
            shots = [0, 0, 0, 0, 1]
            def __len__(self):
                return len(valid)
        curves = dict(names=["Blink"], valid=valid, values=[[0.], [1.], [0.], [1.], [0.]])
        api = types.SimpleNamespace(curves=lambda *args, **kw: curves)
        assets = types.SimpleNamespace(engine=lambda stage: contextlib.nullcontext(api))
        result, serial, value = n.GNMExpressionCurves.run(assets, Params(), "blink", 0, 2)
        self.assertEqual(value, 0.5)
        self.assertEqual(result["values"], [[0.5], [0.5], [0.], [1.], [0.]])
        self.assertEqual(result, json.loads(serial))
        self.assertEqual(curves["values"][0], [0.])

    def test_refine_fast_video_is_optional_and_reports_actual_use(self):
        fields = n.GNMRefine.INPUT_TYPES()
        self.assertEqual(tuple(fields["required"]), ("assets", "params", "steps"))
        self.assertIs(fields["optional"]["fast_video"][1]["default"], False)
        calls = []

        class Result(list):
            @property
            def valid(self):
                return self

        def refine(params, *, steps, progress, **options):
            calls.append((steps, options))
            self.assertTrue(callable(progress))
            used = bool(options.get("fast_video") and len(params) > 1)
            result = Result(params)
            result.meta = {"refinement": {"segments": [{"solver": "compact_video" if used else "full"}]}}
            if options:
                result.meta["refinement"].update(fast_video=used, fast_video_requested=True)
            return result

        def session(scope):
            self.assertEqual(scope, "shape")
            return contextlib.nullcontext(types.SimpleNamespace(refine=refine))

        assets = types.SimpleNamespace(engine=session)
        for args, frames, requested, used in (({}, 2, False, False), ({"fast_video": False}, 2, False, False),
                                              ({"fast_video": True}, 1, True, False),
                                              ({"fast_video": True}, 2, True, True)):
            result, text = n.GNMRefine.run(assets, [True] * frames, 250, **args)
            self.assertEqual(calls[-1], (250, {"fast_video": True} if requested else {}))
            report = json.loads(text)
            self.assertIs(report["fast_video_requested"], requested)
            self.assertIs(report["fast_video"], used)
            self.assertEqual(report["diagnostics"], result.meta["refinement"])
            self.assertEqual(report["valid"], frames)

    def test_legacy_edit_and_optional_local_expressions(self):
        original = object()
        edited = object()
        controls = {}
        def express(params, values):
            self.assertIs(params, original)
            controls.update(values)
            return edited
        engine = types.SimpleNamespace(express=express)
        assets = types.SimpleNamespace(engine=lambda stage: contextlib.nullcontext(engine))
        api = types.SimpleNamespace(edit=lambda target, **kwargs: target)
        with patch.object(host, "core", return_value=api):
            self.assertEqual(n.GNMEditRetarget.run(original), (original,))
            self.assertEqual(n.GNMEditRetarget.run(original, assets=assets), (original,))
            self.assertFalse(controls)
            with self.assertRaisesRegex(ValueError, "assets"):
                n.GNMEditRetarget.run(original, smile=.3)
            self.assertEqual(n.GNMEditRetarget.run(original, assets=assets, smile=.15), (edited,))
            self.assertEqual(controls["smile"], .15)
            self.assertEqual(len(controls), 7)

    @unittest.skipUnless(torch is not None, "requires the host PyTorch runtime")
    def test_native_video_dispatch_and_source_timestamps(self):
        try:
            from ComfyUI_GNM import video
        except ImportError:
            self.skipTest("requires PyAV")
        from gnmstudio import api
        seen = []
        review = dict(backend="CUDA FP32", glr="stub", accepted=3, fallback=1)
        class Session:
            def __init__(self, roots, **params):
                self.device = params["device"]
                self.quality = params["quality"]

            def track(self, images, **kw):
                seen.append("manual" if kw.get("manual") else "track")
                result = api.blank(len(images), 32, 24, 10., mode="video")
                result.valid[:] = True
                if kw.get("cuts") is not None:
                    result.source["cut_frames"] = list(kw["cuts"])
                    for cut in kw["cuts"]:
                        result.shots[cut:] += 1
                if self.quality == "review" and not kw.get("manual"):
                    result.source["glr_review"] = review
                return result

            def predict(self, images, track, **kw):
                seen.append("predict")
                take = api.initialize(track, np.eye(3))
                if self.device in ("tensor", "tensor_exact"):
                    take.meta.update(prediction="CUDA FP32", tensor_core=dict(
                        requested=self.device, checks=4, tensor_frames=0, fp32_frames=4,
                        backend_name="CUDA FP32", fallback_reason="精度检查"))
                return take

            def analyze(self, images, **kw):
                seen.append("analyze")
                track = self.track(images, **kw)
                take = self.predict(images, track)
                take.meta["pipeline"] = "cpu_tracking_cuda_prediction"
                return track, take

            def release(self, stage):
                pass

            def close(self):
                pass

        class Frames:
            fps = 10.
            first_time = 1.2
            last_duration = .06
            peak_frames = 2
            streaming = True
            index_cached = False
            decode_passes = 1
            crop = None
            times = np.asarray([0., .07, .24, .31])
            def source_sample(self):
                return "a" * 64
            def __len__(self):
                return 4
            def __getitem__(self, index):
                return np.zeros((24, 32, 3), np.uint8)
            def check_unchanged(self):
                pass
            def reset(self):
                seen.append("reset")

        for device, cache, quality, fixed, use_pipeline in [
            ("cuda", "reuse", "fast", False, True), ("cuda", "low_memory", "fast", False, False),
            ("gpu", "reuse", "fast", False, True), ("gpu", "low_memory", "fast", False, False),
            ("gpu", "reuse", "fast", True, False),
            ("auto", "reuse", "fast", False, False), ("cuda", "reuse", "fast", True, False),
            ("cuda", "reuse", "review", False, True), ("cuda", "low_memory", "review", False, False),
            ("cpu", "reuse", "review", False, False), ("cuda", "reuse", "review", True, False),
            ("tensor", "reuse", "fast", False, True), ("tensor_exact", "reuse", "review", False, True),
            ("tensor", "low_memory", "fast", False, False), ("tensor_exact", "reuse", "fast", True, False),
        ]:
            seen.clear()
            assets = n.Assets(self.paths, "all", device, quality, 1, cache)
            with patch.object(video, "VideoFrames", return_value=Frames()), patch.object(api, "Engine", Session):
                take, fps, count, report = n.GNMAnalyzeVideo.run(
                    object(), assets, 2, box="2,3,20,21", fixed_box=fixed, cut_frames="1, 3")
            self.assertEqual((fps, count), (10., 4))
            self.assertEqual(seen[-1], "reset")
            self.assertEqual("analyze" in seen, use_pipeline)
            self.assertEqual("manual" in seen, fixed)
            self.assertEqual(json.loads(report)["start_seconds"], 1.2)
            self.assertEqual(json.loads(report)["cut_frames"], [1, 3])
            self.assertEqual(json.loads(report)["shot_starts"], [0, 1, 3])
            self.assertEqual(json.loads(report).get("glr_review"), review if quality == "review" and not fixed else None)
            self.assertEqual(json.loads(report).get("tensor_core"), take.meta.get("tensor_core"))
            if device.startswith("tensor"):
                self.assertEqual(json.loads(report)["prediction"], "CUDA FP32")
            self.assertEqual(take.meta["source_first_frame"], 0)
            self.assertEqual(take.meta["source_sample_sha256"], "a" * 64)
            self.assertIsNone(take.meta["source_crop_xywh"])
            self.assertEqual(take.meta["source_last_duration_seconds"], .06)
            np.testing.assert_array_equal(take.times, Frames.times)
        assets = n.Assets(self.paths, "track", "cuda", "review", 1, "reuse")
        with patch.object(api, "Engine", Session):
            _, _, report = n.GNMDetectTrack.run(torch.zeros((4, 24, 32, 3)), assets, preview=False)
        self.assertEqual(json.loads(report)["glr_review"], review)

    @unittest.skipUnless(torch is not None, "requires the host PyTorch runtime")
    def test_rgb_masks_and_invalid_frames(self):
        from ComfyUI_GNM.tensors import masks_for, rgb_batch, render_batch, box_pixels
        images = torch.rand((2, 32, 48, 3))
        original = images.clone()
        frames, signature = rgb_batch(images)
        self.assertEqual(frames.dtype, np.uint8)
        self.assertTrue(torch.equal(images, original))
        self.assertNotEqual(signature, rgb_batch(images.flip(0))[1])
        mask = torch.zeros((1, 64, 64))
        self.assertIsNone(masks_for(mask, images.shape, False))
        self.assertEqual(masks_for(mask, images.shape, True).shape, (2, 32, 48))
        self.assertRaises(ValueError, masks_for, torch.zeros((3, 32, 48)), images.shape, True)
        self.assertEqual(box_pixels("0， 0,48,32", 48, 32), (0, 0, 48, 32))
        self.assertRaises(ValueError, box_pixels, "0,0,nan,32", 48, 32)
        class Params:
            valid = [True, False]
            width, height = 48, 32
            def __len__(self):
                return 2
        engine = types.SimpleNamespace(render=lambda *args, **kw: (frames[0], np.ones((32, 48))))
        result, masks = render_batch(engine, Params(), "overlay", images, 0, 0, 0., 0., {},
                                     lambda *a: None, invert=True)
        self.assertTrue(torch.equal(result[1], images[1]))
        self.assertTrue(torch.all(masks[1] == 0))
        self.assertTrue(torch.all(masks[0] == 1))
        with patch.object(host, "interrupt", side_effect=RuntimeError("cancel")):
            self.assertRaisesRegex(RuntimeError, "cancel", rgb_batch, images)

    @unittest.skipUnless(torch is not None, "requires the host PyTorch runtime")
    def test_lazy_rgb_does_not_retain_whole_batch_or_accept_mismatched_skipped_input(self):
        from ComfyUI_GNM.tensors import RGBFrames
        rgb = torch.linspace(-.1, 1.1, 17 * 20 * 28 * 3).reshape(17, 20, 28, 3).transpose(1, 2)
        samples = RGBFrames(rgb)
        self.assertIsNone(samples.frame)
        self.assertTrue(np.array_equal(samples[2], (rgb[2].clip(0, 1) * 255).round().byte().numpy()))
        self.assertEqual(sum(x is not None for x in samples.checks), 1)
        self.assertEqual(samples.frame.shape, (28, 20, 3))
        expected = samples.signature()
        altered = rgb.clone()
        altered[4] = 0
        late_check = RGBFrames(altered, expected=expected)
        _ = late_check[0]
        self.assertRaisesRegex(ValueError, "第 4 帧", late_check.signature)
        self.assertRaisesRegex(ValueError, "不同的图像", RGBFrames, rgb[:2], expected)
        altered[4, 0, 0, 0] = float("nan")
        self.assertRaisesRegex(ValueError, "非有限", RGBFrames(altered).signature)

    @unittest.skipUnless(torch is not None, "requires the host PyTorch runtime")
    def test_cut_frames_override_flash_and_validate_video_only(self):
        assets = n.Assets(self.paths, "predict", "cpu", "fast", 1, "reuse")
        images = torch.ones((4, 40, 24, 3))
        images[2:] = 0
        def run(value, mode="video"):
            return n.GNMDetectTrack.run(images, assets, mode, box="2,2,21,35",
                                        fixed_box=True, preview=False, cut_frames=value)
        for value, expected, cuts in [
                ("", [0, 0, 1, 1], None), ("auto", [0, 0, 1, 1], None),
                ("none", [0, 0, 0, 0], []), ("1，3", [0, 1, 1, 2], [1, 3])]:
            obs, _, report = run(value)
            self.assertEqual(obs.track.shots.tolist(), expected)
            self.assertEqual(obs.track.source.get("cut_frames"), cuts)
            self.assertEqual(json.loads(report).get("cut_frames"), cuts)
        for value in ("0", "4", "1,1", "3,1", "2.0"):
            with self.assertRaisesRegex(ValueError, "镜头"):
                run(value)
        for mode in ("multi", "batch", "manual"):
            with self.assertRaisesRegex(ValueError, "video"):
                run("none", mode)

    @unittest.skipUnless(torch is not None, "requires the host PyTorch runtime")
    def test_fixed_video_and_multi_modes_do_not_need_glr(self):
        from ComfyUI_GNM.tensors import masks_for
        assets = n.Assets(self.paths, "predict", "cpu", "fast", 1, "reuse")
        images = torch.ones((4, 40, 24, 3))
        images[2:] = 0
        selection = torch.ones((4, 8, 8))
        selection[1] = 0
        selection[3] = 0
        self.assertEqual(masks_for(selection, images.shape, True).dtype, np.uint8)
        obs, preview, report = n.GNMDetectTrack.run(
            images, assets, "video", 25, fixed_box=True, mask=selection, preview=False)
        self.assertIs(preview, images)
        self.assertEqual(obs.track.mode, "video")
        self.assertEqual(json.loads(report)["tracking"], "manual")
        self.assertEqual(obs.track.valid.tolist(), [True, False, True, False])
        self.assertEqual(obs.track.shots.tolist(), [0, 0, 1, 1])
        obs, _, _ = n.GNMDetectTrack.run(images, assets, "multi", box="2,2,21,35", fixed_box=True, mask=selection)
        self.assertTrue(obs.track.valid.all())
        self.assertEqual(obs.track.mode, "multi")
        self.assertFalse(obs.track.points.any())
        with self.assertRaises(ValueError):
            n.GNMDetectTrack.run(images, assets, "manual", mask=torch.zeros(1, 8, 8), strict_mask=False)

    @unittest.skipUnless(torch is not None, "requires the host PyTorch runtime")
    def test_depth_is_precomputed_per_shot_and_size_checked_before_allocation(self):
        from ComfyUI_GNM.tensors import render_batch
        from gnmstudio import api
        params = api.initialize(api.blank(4, 40, 24, 30, mode="video"), np.eye(3))
        params.valid[:] = True
        params.shots[:] = [0, 0, 1, 1]
        params.translation[:, 2] = [1, 2, 3, 4]
        received = []
        def render(*args, **kw):
            received.append(kw["depth_range"])
            return np.zeros((24, 40, 3), "uint8"), np.zeros((24, 40), "f")
        renderer = types.SimpleNamespace(render=render)
        with patch.object(api, "depth_ranges", wraps=api.depth_ranges) as ranges:
            render_batch(renderer, params, "depth", None, 0, 0, 0, 0, {}, lambda *a: None)
            self.assertEqual(ranges.call_count, 1)
        self.assertEqual(received, [(1.25, 1.75)] * 2 + [(3.25, 3.75)] * 2)
        with self.assertRaises(ValueError):
            render_batch(renderer, params, "clay", None, 8100, 8100, 0, 0, {}, lambda *a: None)

    @unittest.skipUnless(torch is not None, "requires the host PyTorch runtime")
    def test_encoder_timestamps_and_odd_dimensions(self):
        try:
            import av
        except ImportError:
            self.skipTest("requires PyAV")
        from ComfyUI_GNM.video import render_video
        from gnmstudio import api
        params = api.initialize(api.blank(5, 41, 25, 10, mode="video"), np.eye(3))
        params.valid[:] = True
        params.times[:] = [1., 1.05, 1.2, 1.3, 1.47]
        params.meta.update(source_last_time_seconds=1.47, source_last_duration_seconds=.04)
        def render(take, i, **options):
            return np.full((25, 41, 3), 55 * i, np.uint8), None
        engine = types.SimpleNamespace(render=render)
        target = self.base / "odd.mp4"
        report = render_video(target, engine, params, lambda *a: None)
        self.assertEqual((report["width"], report["height"]), (42, 26))
        self.assertFalse(report["audio"])
        self.assertAlmostEqual(report["seconds"], .51, places=4)
        with av.open(str(target)) as reader:
            actual = [frame.time for frame in reader.decode(video=0)]
        np.testing.assert_allclose(actual, params.times - params.times[0], atol=1 / 90000)
        params.times[3] = params.times[2]
        with self.assertRaisesRegex(ValueError, "时间戳"):
            render_video(target, engine, params, lambda *a: None)
        with self.assertRaisesRegex(ValueError, "source"):
            render_video(target, engine, params, lambda *a: None, mode="overlay")


@unittest.skipUnless(torch is not None, "requires the host PyTorch runtime")
class TestStreaming(TestCase):
    def setUp(self):
        try:
            from ComfyUI_GNM import video
        except ImportError:
            self.skipTest("requires PyAV")
        self.video = video
        self.enterContext(patch.object(host, "interrupt"))

    @staticmethod
    def repair_sample():
        from gnmstudio import api
        track = api.blank(4, 32, 24, 10., mode="video")
        track.valid[:] = True
        track.shots[2:] = 1
        track.times[:] = [.5, .68, .7, .88]  # a subclip retains its original time axis
        take = api.initialize(track, np.eye(3))
        take.meta.update(source_start_seconds=1., source_first_frame=5, source_last_time_seconds=.88,
                         source_last_duration_seconds=.02, source_sample_sha256="a" * 64,
                         source_crop_xywh=[4, 2, 32, 24])
        return take

    def test_repair_validates_timestamps_tail_content_and_crop(self):
        take = self.repair_sample()
        frames = object.__new__(self.video.VideoFrames)
        frames.pts = np.arange(4)
        frames.time_base = .001
        frames.fps, frames.first_time, frames.last_duration = 10., 1.5, .02
        frames.times = np.array([0., .18, .20, .38])
        frames.crop = [4, 2, 32, 24]
        check = lambda: frames.match_repair(take, 32, 24, "a" * 64)
        check()
        for name, value, reason in (
                ("first_time", 1.51, "入点"), ("last_duration", .04, "末帧"),
                ("fps", 9.9, "帧率"), ("times", np.array([0., .1801, .2, .38]), "时间戳"),
                ("crop", [6, 2, 32, 24], "裁剪")):
            with patch.object(frames, name, value), self.assertRaisesRegex(ValueError, reason):
                check()
        with self.assertRaisesRegex(ValueError, "画幅"):
            frames.match_repair(take, 30, 24, "a" * 64)
        with self.assertRaisesRegex(ValueError, "内容"):
            frames.match_repair(take, 32, 24, "b" * 64)
        frames.content = "c" * 64
        with patch.dict(take.meta, source_content_sha256="d" * 64):
            with self.assertRaisesRegex(ValueError, "内容"):
                check()
            with self.assertRaisesRegex(ValueError, "内容"):
                self.video._check_source(frames, take)
        with patch.dict(take.meta, source_content_sha256="c" * 64), \
                patch.object(frames, "source_sample", return_value="a" * 64):
            check()
            self.assertEqual(self.video._check_source(frames, take), "content_and_timing")
            with patch.object(frames, "last_duration", .05), self.assertRaisesRegex(ValueError, "末帧"):
                self.video._check_source(frames, take)
        # A pre-1.2 analysis has the timing fields but no sample or crop tag.
        del take.meta["source_sample_sha256"], take.meta["source_crop_xywh"]
        check()
        del take.meta["source_start_seconds"]
        with self.assertRaisesRegex(ValueError, "入点"):
            check()

    def test_repair_dispatch_leases_and_time_axis(self):
        import copy
        take = self.repair_sample()
        stages = []
        record = dict(first=2, last=3, anchor=3, tracking="LiteRT CPU", prediction="CUDA FP32",
                      valid=2, refit_steps=0, glr_review={"accepted": 2, "fallback": 0})
        class Frames:
            peak_frames = 1
            streaming = True
            index_cached = False
            decode_passes = 1
            times = np.array([0., .18, .20, .38])
            first_time, last_duration, fps, time_base = 1.5, .02, 10., .001
            crop = [4, 2, 32, 24]
            def __len__(self):
                return 4
            def __getitem__(self, index):
                return np.zeros((24, 32, 3), np.uint8)
            def reset(self):
                stages.append("reset")
            def source_sample(self):
                return "a" * 64
            def check_unchanged(self):
                pass
        Frames.match_repair = self.video.VideoFrames.match_repair
        frames = Frames()

        def repair(source, original, anchor, box, *, progress):
            self.assertIs(source, frames)
            self.assertIs(original, take)
            self.assertEqual(anchor, 3)
            self.assertEqual(box, (2., 3., 20., 21.))
            self.assertEqual(stages, ["track", "predict"])
            progress(1000, 1000, "")
            fixed = copy.deepcopy(original)
            fixed.meta["shot_repairs"] = [record]
            return fixed, None

        @contextlib.contextmanager
        def engine(stage):
            stages.append(stage)
            try:
                yield types.SimpleNamespace(repair_shot=repair)
            finally:
                stages.append("exit_" + stage)

        assets = types.SimpleNamespace(engine=engine, scope="all", reuse=False, options={"device": "cuda"})
        with patch.object(self.video, "VideoFrames", return_value=frames), \
                patch.object(host, "progress", return_value=lambda *args: None):
            result, fps, count, report = n.GNMAnalyzeVideo.run(
                object(), assets, box="2,3,20,21", repair_take=take, anchor_frame=3)
        self.assertEqual((fps, count), (10., 4))
        self.assertEqual(stages, ["track", "predict", "exit_predict", "exit_track", "reset"])
        self.assertEqual(json.loads(report)["shot_repair"], record)
        self.assertEqual(json.loads(report)["glr_review"], record["glr_review"])
        self.assertEqual(result.first_frame, 5)
        self.assertEqual(result.meta["source_start_seconds"], 1.)
        self.assertNotIn("shot_repairs", take.meta)
        np.testing.assert_array_equal(result.times, take.times)

    def test_repair_rejects_invalid_requests_before_decoding(self):
        take = self.repair_sample()
        base = dict(video=object(), assets=object(), box="2,3,20,21", repair_take=take)
        for field, value, reason in (
                ("fixed_box", True, "fixed_box"), ("camera", "35,35,16,12", "camera"),
                ("cut_frames", "none", "原始轨道"), ("cut_frames", "2", "原始轨道"),
                ("box", "", "box"), ("anchor_frame", -1, "超出"), ("anchor_frame", 4, "超出"),
                ("anchor_frame", True, "超出")):
            with self.assertRaisesRegex(ValueError, reason):
                n.GNMAnalyzeVideo.run(**{**base, field: value})
        for key in ("edited", "retargeted", "generated_timeline", "refinement"):
            message = "未精修" if key == "refinement" else "未编辑"
            with patch.dict(take.meta, {key: {} if key == "refinement" else True}):
                with self.assertRaisesRegex(ValueError, message):
                    n.GNMAnalyzeVideo.run(**base)

    def test_oversized_image_output_rejected_before_allocation(self):
        from ComfyUI_GNM.tensors import render_batch
        import psutil
        class Params:
            def __len__(self):
                return 200000
        with patch.object(psutil, "virtual_memory", return_value=types.SimpleNamespace(available=16 * 1024**3)), \
                patch.object(psutil, "swap_memory", return_value=types.SimpleNamespace(free=4 * 1024**3)), \
                patch.object(torch, "empty", side_effect=AssertionError("allocation attempted")):
            with self.assertRaisesRegex(RuntimeError, "VIDEO"):
                render_batch(None, Params(), "clay", None, 3840, 2160, 0, 0, {}, lambda *a: None)

    def test_coarse_timebase_preserves_pcm_and_real_gap(self):
        from fractions import Fraction
        import av
        # Packet 9 ends at exactly 192ms, so a 120ms gap can be represented
        # unambiguously even in the coarse 1ms time base.
        source = np.arange(16 * 1024, dtype=np.float32) / 32768 + .1
        stream = types.SimpleNamespace(time_base=Fraction(1, 1000))
        delay, gap = 2400, 5760

        def decode(selected):
            self.assertIs(selected, stream)
            for i, values in enumerate(np.split(source, 16)):
                raw = av.AudioFrame.from_ndarray(values[None], format="fltp", layout="mono")
                raw.sample_rate = 48000
                raw.time_base = stream.time_base
                raw.pts = round((i * 1024 + delay + (gap if i >= 9 else 0)) / 48)
                yield raw

        container = types.SimpleNamespace(streams=types.SimpleNamespace(audio=[None, stream]), decode=decode)
        frames = types.SimpleNamespace(audio_index=1, audio_layout="mono", first_time=0.)
        expected = np.r_[np.zeros(delay, "f"), source[:9216], np.zeros(gap, "f"), source[9216:]]
        chunks = self.video._audio_chunks(container, frames, len(expected) / 48000)
        actual = np.concatenate([f.to_ndarray()[0] for f in chunks])
        np.testing.assert_array_equal(actual, expected)

    def test_audio_seek_and_resampling_match_the_original_sample_clock(self):
        from fractions import Fraction
        import av
        for rate, tick, packed in ((48000, Fraction(1, 1000), False), (44100, Fraction(1, 44100), False),
                                   (44100, Fraction(1, 44100), True)):
            with self.subTest(rate=rate, tick=tick, packed=packed):
                raw = np.random.default_rng(7).uniform(-.5, .5, (2, 320 * 1024)).astype("f")
                stream = types.SimpleNamespace(time_base=tick, sample_rate=rate, start_time=0)
                sought = []

                def seek(when, *, stream):
                    self.assertEqual(stream.time_base, Fraction(1, rate))
                    sought.append(when // 1024)

                def decode(_stream):
                    first = sought[-1] if sought else 0
                    for i in range(first, 320):
                        array = raw[:, 1024*i:1024*(i+1)]
                        if packed:
                            array = array.T.reshape(1, -1)
                        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(array),
                            format="flt" if packed else "fltp", layout="stereo")
                        frame.sample_rate, frame.time_base = rate, tick
                        frame.pts = round(i * 1024 / rate / tick)
                        yield frame

                source = types.SimpleNamespace(streams=types.SimpleNamespace(audio=[stream]), decode=decode,
                                               seek=seek)

                def clip(start, duration):
                    frames = types.SimpleNamespace(audio_index=0, audio_layout="stereo", first_time=start)
                    chunks = self.video._audio_chunks(source, frames, duration)
                    return np.concatenate([part.to_ndarray() for part in chunks], axis=1)

                expected = clip(0., 6.)[:, 216000:240000]
                actual = clip(4.5, .5)
                self.assertEqual(bool(sought), rate == 44100)
                np.testing.assert_allclose(actual, expected, atol=1.e-6, rtol=0)

    def test_skip_unsupported_track(self):
        import av
        unsupported = types.SimpleNamespace(codec_context=None)
        good = types.SimpleNamespace(codec_context=types.SimpleNamespace(layout=av.AudioLayout("stereo")))
        streams = types.SimpleNamespace(audio=[unsupported, good])
        container = types.SimpleNamespace(streams=streams)
        self.assertEqual(self.video._audio_track(container), (1, "stereo"))
        streams.audio.pop()
        self.assertEqual(self.video._audio_track(container), (None, ""))
        streams.audio.clear()
        self.assertEqual(self.video._audio_track(container), (None, None))

    def test_vfr_neighbor_is_not_same_clip(self):
        class Clip:
            fps = 9.615384615
            time_base = 1. / 90000
            times = np.array([.18])
            meta = {"source_start_seconds": 0.}
            def __len__(self):
                return 1
        frames = Clip()
        frames.times, frames.first_time = np.array([0.]), .18
        self.video._check_alignment(frames, Clip())
        frames.first_time = .20
        with self.assertRaisesRegex(ValueError, "入点"):
            self.video._check_alignment(frames, Clip())
        bad = Clip()
        bad.meta = {"source_start_seconds": "0"}
        with self.assertRaisesRegex(ValueError, "起始时间"):
            self.video._check_alignment(frames, bad)

    def test_pts_cache_lifetime_and_file_change(self):
        import gc
        import weakref
        class Input:
            pass
        source = Input()
        ref = weakref.ref(source)
        build = unittest.mock.Mock(return_value=(np.arange(5), 20))
        self.assertFalse(self.video._index(source, "version1", build)[1])
        self.assertTrue(self.video._index(source, "version1", build)[1])
        self.assertFalse(self.video._index(source, "version2", build)[1])
        self.assertFalse(self.video._index(Input(), "version2", build)[1])
        self.assertEqual(build.call_count, 3)
        del source
        gc.collect()
        self.assertIsNone(ref())

    def test_close_on_interrupt_or_rewind(self):
        closed = []
        frames = object.__new__(self.video.VideoFrames)
        frames.pts = np.arange(30)
        frames.chunk_size = 3
        frames.streaming = True
        frames.peak_frames = 0
        frames._reader = frames._next = frames.chunk_start = None
        frames.check_unchanged = lambda: None
        def stream(start):
            try:
                for i in range(start, 30):
                    if i == 7:
                        raise RuntimeError("cancel")
                    yield i
            finally:
                closed.append(start)
        frames._stream = stream
        self.assertEqual(frames[0], 0)
        self.assertEqual(frames[4], 4)
        self.assertEqual(closed, [])
        self.assertEqual(frames[1], 1)
        self.assertEqual(closed, [0])
        self.assertEqual(frames[5], 5)
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            frames[6]
        self.assertIsNone(frames._reader)
        self.assertIsNone(frames.chunk)
        self.assertEqual(closed, [0, 0])

    def test_changed_iterator_interface_falls_back(self):
        class Other:
            def _decode_frames(self, video_stream, output):
                yield None
        self.assertFalse(self.video._can_stream(Other()))
        self.assertFalse(self.video._can_stream(object()))


if __name__ == "__main__":
    unittest.main()
