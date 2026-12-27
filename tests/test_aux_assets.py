"""Exercise auxiliary discovery and explicit model transport with no remote I/O."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

if __package__:
    from ._contexts import TestCase
else:
    from _contexts import TestCase
from unittest.mock import patch

from gnmstudio import assets, aux_assets as aux

ROOT = Path(__file__).resolve().parents[1]


def response(payload):
    data = io.BytesIO(payload)
    data.headers = {"Content-Length": str(len(payload))}
    return data


class LocalAuxiliary(TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.base = Path(self.temp)
        self.models = self.base / "本地 模型"
        self.extra = self.base / "另一 库"
        self.enterContext(patch.dict(os.environ, GNM_AUX_DIR=""))
        self.enterContext(patch.object(aux, "CORE", self.base / "包/gnmstudio"))
        self.enterContext(patch.object(aux, "DESKTOP", self.base / "包/desktop"))
        self.request = self.enterContext(patch.object(
            assets.urllib.request, "urlopen", side_effect=AssertionError("unexpected network access")))
        self.values = {k: (k.encode() + bytes(range(254))) * 3 for k in aux.WEIGHTS}
        self.enterContext(patch.dict(aux.WEIGHTS, {
            key: value._replace(size=len(self.values[key]), sha256=hashlib.sha256(self.values[key]).hexdigest())
            for key, value in aux.WEIGHTS.items()}))

    def place(self, key, path=None, *, invalid=False):
        path = path or (self.models / aux.relative(key))
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.values[key]
        path.write_bytes(data[::-1] if invalid else data)
        return path

    def test_sharing_only_the_models_folder_of_legacy_portable(self):
        root = self.base / "便携版" / "models"
        root.mkdir(parents=True)
        name = aux.WEIGHTS["yunet"].name
        old = self.place("yunet", root.parent / "gnmstudio" / "yunet" / name)
        with self.assertRaises(FileNotFoundError):
            aux.locate(root, "yunet")
        (root.parent / "gnm-release.json").touch()
        (root.parent / "GNM-Studio.exe").touch()
        self.assertEqual(aux.locate(root, "yunet")[0], old)
        self.assertEqual(aux.locate(root / "v4_0", "yunet")[0], old)
        primary = self.place("yunet", root / aux.relative("yunet"))
        self.assertEqual(aux.locate(root, "yunet")[0], primary)
        self.request.assert_not_called()

    def test_canonical_portable_auxiliaries_with_separate_shape_library(self):
        for key in aux.WEIGHTS:
            path = self.place(key, aux.CORE.parent / "models" / aux.relative(key))
            (aux.CORE.parent / "gnm-release.json").touch()
            self.assertEqual(aux.locate(self.extra, key)[0], path)
        self.request.assert_not_called()

    def test_default_source_and_exact_relative_layout(self):
        files = {assets.model_url(key, file).removeprefix(aux.MIRROR)
                 for key in assets.LABELS for file in assets.files_for(key)}
        expected = {"v4_0/shape/" + name for name in ("gnm_head.npz", "gnm_body.npz", "gnm_openxr_head.npz")}
        expected.update(f"v4_0/{d}/{name}" for d in ("glr/edge_xxs", "glr/vit_large", "gmr/vit_large", "openxr/mapper")
                        for name in ("model.tflite", "metadata.json"))
        expected.update(("opencv/yunet/face_detection_yunet_2023mar.onnx",
                         "opencv/body_assets/person_detection_mediapipe_2023mar.onnx",
                         "opencv/body_assets/pose_estimation_mediapipe_2023mar.onnx"))
        self.assertEqual(files, expected)
        self.assertEqual(aux.MIRROR, "https://huggingface.co/t8star/GNM-Comfy/resolve/main/")
        for key in assets.LABELS:
            for name in assets.files_for(key):
                url = assets.model_url(key, name, "upstream")
                self.assertTrue(url.startswith("https://") and url.endswith("/" + name))
                self.assertNotIn("t8star", url)
                self.assertNotIn("/main/", url)
        with self.assertRaises(ValueError):
            assets.model_url("yunet", "../../other.onnx")
        with self.assertRaises(ValueError):
            assets.download(self.models, "yunet", source="unknown")
        self.assertFalse(self.models.exists())
        self.request.assert_not_called()

    def test_pack_selection_has_no_unrelated_body_download(self):
        self.assertEqual(assets.download_keys("basic"), ("head", "small", "gmr", "mapper", "yunet"))
        self.assertEqual(assets.download_keys("body_capture"), ("person", "pose"))
        self.assertEqual(assets.download_keys("body"), ("body", "person", "pose"))
        self.assertTrue({"body", "person", "pose"}.isdisjoint(assets.download_keys("all")))
        aux.DESKTOP.mkdir(parents=True)
        (aux.DESKTOP / "body_capture.py").touch()
        self.assertEqual(set(assets.download_keys("all")), set(assets.LABELS))
        report = assets.report(self.models, include_body=False)
        self.assertNotIn("身体模型", report)
        self.assertNotIn("身体动作", report)
        self.assertIn("YuNet", report)
        self.assertIn("身体动作", assets.report(self.models))

    def test_discovery_never_requests_and_reports_no_private_paths(self):
        with self.assertRaisesRegex(FileNotFoundError, "opencv/yunet"):
            aux.locate(self.models, "yunet")
        self.assertIn("缺少YuNet", assets.report(self.models, True))
        file = self.place("yunet", self.extra / "face_detection_yunet_2023mar.onnx")
        os.environ["GNM_AUX_DIR"] = str(self.extra)
        self.assertEqual(assets.resolve(self.models, "yunet"), file)
        lines = assets.report(self.models, True)
        self.assertIn("YuNet", lines)
        self.assertNotIn(str(self.extra), lines)
        self.assertIn("已核验", lines)
        self.request.assert_not_called()

    def test_reuse_offline_layout_and_external_roots(self):
        yunet = self.place("yunet", aux.CORE / "yunet" / aux.WEIGHTS["yunet"].name)
        person = self.place("person", aux.DESKTOP / "body_assets" / aux.WEIGHTS["person"].name)
        pose = self.place("pose", self.extra / aux.relative("pose"))
        roots = [self.models, self.extra]
        for key, expected in (("yunet", yunet), ("person", person), ("pose", pose)):
            self.assertEqual(assets.resolve(roots, key), expected)
            self.assertEqual(aux.locate(roots, key)[1], self.values[key])
        assets.download(roots, "yunet")
        assets.download(roots, "body_capture", source="upstream")
        self.assertFalse(self.models.exists())
        self.request.assert_not_called()

    def test_valid_lower_priority_copy_beats_corrupt_copy(self):
        primary = self.place("yunet", invalid=True)
        existing = primary.read_bytes()
        valid = self.place("yunet", self.extra / aux.relative("yunet"))
        self.assertEqual(assets.resolve([self.models, self.extra], "yunet"), valid)
        assets.download([self.models, self.extra], "yunet")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            assets.download(self.models, "yunet")
        self.assertEqual(primary.read_bytes(), existing)
        self.request.assert_not_called()

    def test_mirror_hub_cache_and_explicit_v4_folder(self):
        repo = self.extra / "hub/models--t8star--GNM-Comfy/snapshots/stable"
        local = self.place("yunet", repo / aux.relative("yunet"))
        glr = repo / "v4_0/glr/edge_xxs"
        glr.mkdir(parents=True)
        for name in assets.files_for("small"):
            (glr / name).write_bytes(b"layout only")
        self.assertEqual(assets.resolve(self.extra, "small", False), glr)
        self.assertEqual(assets.resolve(self.extra, "yunet"), local)
        self.assertEqual(assets.resolve(repo / "v4_0", "yunet"), local)
        with self.assertRaisesRegex(ValueError, "快照"):
            assets.download(repo, "person")
        self.request.assert_not_called()

    def test_fingerprint_invalidates_when_file_size_and_mtime_match(self):
        p = self.place("yunet")
        stamp = p.stat()
        keys = ("small", "large", "all", "shape", "mapper")
        before = [assets.fingerprint(self.models, k) for k in keys]
        self.place("yunet", invalid=True)
        os.utime(p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        after = [assets.fingerprint(self.models, k) for k in keys]
        self.assertTrue(all(a != b for a, b in zip(before[:3], after[:3])))
        self.assertEqual(before[3:], after[3:])
        with self.assertRaisesRegex(ValueError, "校验失败"):
            aux.locate(self.models, "yunet")
        self.request.assert_not_called()

    def test_explicit_download_writes_verified_missing_files_only(self):
        self.place("person")
        self.request.side_effect = lambda url, timeout: response(self.values["pose"])
        assets.download(self.models, "body_capture")
        self.request.assert_called_once_with(aux.MIRROR + aux.relative("pose").as_posix(), timeout=30)
        self.assertEqual((self.models / aux.relative("pose")).read_bytes(), self.values["pose"])
        assets.download(self.models, "body_capture")
        self.assertEqual(self.request.call_count, 1)
        self.request.side_effect = lambda url, timeout: response(self.values["yunet"])
        assets.download(self.models, "yunet", source="upstream")
        self.assertEqual(self.request.call_args.args[0], aux.WEIGHTS["yunet"].upstream + aux.WEIGHTS["yunet"].name)
        self.assertEqual(self.request.call_count, 2)

    def test_cancel_invalid_response_and_existing_file_safety(self):
        path = self.models / aux.relative("yunet")
        for blob in (b"partial", self.values["yunet"][::-1], self.values["yunet"] + b"extra"):
            self.request.side_effect = lambda url, timeout: response(blob)
            with self.assertRaisesRegex(ValueError, "校验失败"):
                assets.download(self.models, "yunet")
            self.assertFalse(path.exists())
        self.request.side_effect = lambda url, timeout: response(self.values["yunet"])
        def cancel(done, total, text):
            if done:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            assets.download(self.models, "yunet", cancel)
        self.assertFalse(path.exists())
        self.assertFalse(any(p.is_dir() for p in path.parent.iterdir()))
        self.request.side_effect = OSError("offline")
        with self.assertRaisesRegex(OSError, "offline"):
            assets.download(self.models, "yunet")
        self.assertEqual(self.request.call_count, 5)
        self.assertFalse(path.exists())

    def test_download_target_must_be_writable(self):
        self.models.mkdir()
        with patch.object(assets, "_lock", side_effect=PermissionError("read only")):
            with self.assertRaises(PermissionError):
                assets.download(self.models, "yunet")
        self.assertFalse((self.models / aux.relative("yunet")).exists())
        self.request.assert_not_called()

    def test_body_loader_handles_shared_and_explicit_folders(self):
        from desktop import body_capture
        self.place("person")
        self.place("pose", self.extra / aux.relative("pose"))
        for key in aux.BODY:
            name = aux.WEIGHTS[key].name
            self.assertEqual(body_capture.weights((self.models, self.extra), name), self.values[key])
            with self.assertRaisesRegex(ValueError, "缺少"):
                body_capture.weights(self.base / "wrong", name)
        self.request.assert_not_called()

    def test_command_line_checks_only_without_download_switch(self):
        core = self.base / "单独 节点/gnmstudio"
        core.mkdir(parents=True)
        for name in ("__init__.py", "assets.py", "assets.json", "aux_assets.py"):
            shutil.copy2(ROOT / "gnmstudio" / name, core / name)
        cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(core / "aux_assets.py"),
               "--models", str(self.models), "--pack", "yunet"]
        result = subprocess.run(cmd, cwd=self.base, capture_output=True, text=True, encoding="utf8")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("缺少YuNet", result.stderr)
        self.assertFalse(self.models.exists())


class IndependentPackage(TestCase):
    def test_relative_import_for_arbitrary_checkout_name_and_bundled_plugin(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            for nested in (True, False):
                with self.subTest(nested=nested):
                    name = "本地 目录-GNM" + ("-checkout" if nested else "-plugin")
                    folder = directory / name
                    package = folder / "ComfyUI_GNM" if nested else folder
                    package.mkdir(parents=True)
                    (folder / "__init__.py").write_text("from .ComfyUI_GNM import host" if nested else "from . import host")
                    if nested:
                        (package / "__init__.py").touch()
                    shutil.copy2(ROOT / "ComfyUI_GNM/host.py", package / "host.py")
                    core = folder / "gnmstudio"
                    core.mkdir()
                    for component in ("__init__", "api", "assets"):
                        (core / (component + ".py")).write_text("OWNED = True")
                    spec = importlib.util.spec_from_file_location(name, folder / "__init__.py")
                    module = importlib.util.module_from_spec(spec)
                    before = list(sys.path)
                    with patch.dict(sys.modules, {name: module, "gnmstudio": types.ModuleType("unrelated")}):
                        spec.loader.exec_module(module)
                        self.assertTrue(module.host.core().OWNED)
                        self.assertTrue(module.host.core_module("assets").OWNED)
                        self.assertEqual(Path(module.host.core().__file__).parent, core)
                        self.assertEqual(sys.path, before)


if __name__ == "__main__":
    unittest.main()
