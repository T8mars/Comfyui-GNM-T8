"""Native queue integrity when sources or previously published results change."""

import contextlib
import importlib.util
import os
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

from ComfyUI_GNM import cache, host, nodes
from gnmstudio import aux_assets


class QueueIntegrity(TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = root
        self.output, self.temp, self.models = root / "output", root / "temp", root / "models"
        self.models.mkdir()
        self.enterContext(patch.dict(os.environ, GNM_AUX_DIR=""))
        self.enterContext(patch.object(aux_assets, "CORE", root / "empty_core"))
        self.enterContext(patch.object(host, "interrupt"))
        self.enterContext(patch.object(host, "progress", return_value=lambda *a: None))
        self.enterContext(patch.object(cache, "_outputs", {}))
        self.enterContext(patch.object(cache, "_epochs", {}))
        paths = types.SimpleNamespace(
            get_output_directory=lambda: str(self.output),
            get_input_directory=lambda: str(self.root / "input"),
            get_temp_directory=lambda: str(self.temp),
            get_folder_paths=lambda name: [str(self.models)],
            annotated_filepath=lambda name: (name, None),
        )
        if "folder_paths" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "folder_paths", sys.modules["folder_paths"])
        else:
            self.addCleanup(sys.modules.pop, "folder_paths", None)
        sys.modules["folder_paths"] = paths

    def overwrite(self, path):
        old = path.stat()
        with path.open("r+b") as f:
            f.write(b"x")
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        current = path.stat()
        self.assertEqual(current.st_size, old.st_size)
        self.assertEqual(current.st_mtime_ns, old.st_mtime_ns)
        self.assertEqual(current.st_ino, old.st_ino)

    def test_same_size_output_replacement_invalidates_only_affected_kind(self):
        groups = {"take": "take.npz", "glb": "part_0001.glb", "live2d": "segments/part_0001.motion3.json"}
        for kind, relative in groups.items():
            with self.subTest(kind=kind):
                video_before = cache.output_key("video")
                before = cache.output_key(kind)
                with host.new_output("sample", kind=kind) as (staging, name):
                    f = staging / relative
                    f.parent.mkdir(exist_ok=True, parents=True)
                    f.write_bytes(b"original")
                self.assertEqual(before, cache.output_key(kind))
                path = self.output / name / relative
                self.overwrite(path)
                changed = cache.output_key(kind)
                self.assertNotEqual(before, changed)
                self.assertEqual(changed, cache.output_key(kind))
                self.assertEqual(video_before, cache.output_key("video"))
                self.assertEqual(path.read_bytes(), b"xriginal")

    def test_temporary_video_final_revision_and_in_place_replacement(self):
        before = nodes.GNMRenderVideo.IS_CHANGED()
        with host.temporary_video() as (pending, target):
            pending.write_bytes(b"original")
        # Renaming itself updates NT ChangeTime and linking updates POSIX ctime.
        self.assertEqual(before, nodes.GNMRenderVideo.IS_CHANGED())
        self.overwrite(target)
        changed = nodes.GNMRenderVideo.IS_CHANGED()
        self.assertNotEqual(before, changed)
        self.assertEqual(changed, nodes.GNMRenderVideo.IS_CHANGED())
        self.assertEqual(target.read_bytes(), b"xriginal")

    def test_pending_abort_during_output_inventory_never_evicts_a_good_result(self):
        before = cache.output_key("glb")
        with host.new_output("abort", kind="glb") as (staging, name):
            for i in range(72):
                (staging / f"{i}.glb").write_bytes(b"file")
        with patch.object(cache, "check_pending", side_effect=InterruptedError("stop")), \
                patch.object(host, "interrupt") as consume, self.assertRaises(InterruptedError):
            cache.output_key("glb")
        consume.assert_not_called()
        self.assertEqual(cache.output_key("glb"), before)

    def test_scoped_report_tracks_directory_changes_without_hashing_unused_contents(self):
        def key():
            return nodes.GNMLoadAssets.IS_CHANGED(scope="mapper")

        def load():
            return nodes.GNMLoadAssets.run(scope="mapper")[1]

        missing = key()
        self.assertIn("缺少YuNet", load())
        model = self.models / aux_assets.relative("yunet")
        model.parent.mkdir(parents=True)
        model.write_bytes(bytes(aux_assets.WEIGHTS["yunet"].size))
        present = key()
        self.assertIn("已找到", load())
        self.assertNotEqual(missing, present)
        self.overwrite(model)
        self.assertEqual(present, key())  # same inventory, not in the mapper scope
        model.rename(model.with_suffix(".backup"))
        self.assertEqual(key(), missing)
        self.assertNotIn(str(self.root), load())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires the host tensor adapters")
    def test_overlay_rejects_stale_component_batch_without_blocking_a_fresh_decode(self):
        class Graph:
            graph = {
                "v": dict(class_type="LoadVideo", inputs=dict(file="scene.mp4")),
                "c": dict(class_type="GetVideoComponents", inputs=dict(video=["v", 0])),
                "r": dict(class_type="GNMRenderPass", inputs=dict(images=["c", 0])),
            }
            has_node = graph.__contains__
            get_node = graph.__getitem__

        class Images:
            pass

        path = self.root / "input/scene.mp4"
        path.parent.mkdir()
        path.write_bytes(b"original")
        assets = types.SimpleNamespace(engine=lambda stage: contextlib.nullcontext(None))
        source = Images()
        with patch.object(cache, "_context", return_value=(Graph(), "r")) as active, \
                patch("ComfyUI_GNM.tensors.render_batch", return_value=("rgb", "alpha")) as render:
            before = nodes.GNMRenderPass.IS_CHANGED(mode="overlay", images=None)
            first = nodes.GNMRenderPass.run(assets, None, mode="overlay", images=source)
            self.assertEqual(first, ("rgb", "alpha"))
            self.overwrite(path)
            active.return_value = Graph(), "r"
            self.assertNotEqual(nodes.GNMRenderPass.IS_CHANGED(mode="overlay", images=None), before)
            for mode in ("overlay", "points"):
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "旧批次"):
                    nodes.GNMRenderPass.run(assets, None, mode=mode, images=source)
            self.assertEqual(render.call_count, 1)
            nodes.GNMRenderPass.run(assets, None, mode="overlay", images=Images())
            nodes.GNMRenderPass.run(assets, None, mode="clay", images=source)
            self.assertEqual(render.call_count, 3)


if __name__ == "__main__":
    unittest.main()
