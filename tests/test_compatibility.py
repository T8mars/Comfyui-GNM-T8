"""Compatibility invariants that do not require a CUDA driver or a GUI."""
import ast
from contextlib import redirect_stdout
import ctypes as ct
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from gnmstudio import _files
from gnmstudio.cuda import _native, _check, _CudaFailure
from gnmstudio.cuda import __main__ as probe
from tools.build_linux_cuda import FP32_TARGETS

ROOT = Path(__file__).resolve().parents[1]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class PythonCompatibility(unittest.TestCase):
    def test_no_newer_python_syntax_in_either_product(self):
        files = [ROOT / f for f in ("__init__.py", "gnm_update.py", "setup_studio.py")]
        for folder in ("ComfyUI_GNM", "desktop", "gnmstudio", "tools"):
            files.extend((ROOT / folder).rglob("*.py"))
        for path in files:
            ast.parse(path.read_text("utf-8-sig"), filename=str(path), feature_version=10)

    def test_compat_helpers_do_not_change_standard_modules(self):
        import enum
        import typing
        before = (getattr(enum, "StrEnum", None), getattr(typing, "override", None))
        from gnmstudio import _compat

        class Choice(_compat.StrEnum):
            CPU = "cpu"

        self.assertEqual(str(Choice.CPU), "cpu")
        self.assertEqual(_compat.override(lambda: "ok")(), "ok")
        self.assertEqual(before, (getattr(enum, "StrEnum", None), getattr(typing, "override", None)))
        if sys.version_info < (3, 11):
            self.assertFalse(hasattr(enum, "StrEnum"))

    def test_file_digest_and_directory_entries(self):
        data = bytes(range(251)) * 9917
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "payload"
            p.write_bytes(data)
            with p.open("rb") as stream:
                self.assertEqual(_files.file_digest(stream, "sha256").hexdigest(), digest(p))
            self.assertFalse(_files.is_junction(p))
            with os.scandir(folder) as rows:
                self.assertFalse(_files.is_junction(next(rows)))


class NativeCuda(unittest.TestCase):
    def test_target_is_per_process_abi(self):
        self.assertEqual(_native.target("linux", "x86_64", 8), ("linux_x86_64", ".so"))
        self.assertEqual(_native.target("win32", "AMD64", 8), ("", ".dll"))
        for target in (("linux", "aarch64", 8), ("darwin", "x86_64", 8), ("win32", "AMD64", 4)):
            with self.subTest(target=target), self.assertRaises(RuntimeError):
                _native.target(*target)

    def test_binary_pair_matches_sources_and_abi(self):
        cuda = ROOT / "gnmstudio/cuda"
        linux = cuda / "linux_x86_64"
        owner = json.loads((linux / "runtime.json").read_text("ascii"))
        extra = json.loads((linux / "tensor_runtime.json").read_text("ascii"))
        self.assertEqual(owner["targets"], list(FP32_TARGETS))
        self.assertEqual(owner["abi"], extra["fp32_abi"])
        self.assertEqual(extra["fp32_sha256"], owner["sha256"])
        self.assertEqual(extra["fp32_graph_sha256"], digest(cuda / "exact_ops.cuh"))
        self.assertEqual(extra["base_source_sha256"], owner["source_sha256"])
        for module, name, src in ((owner, "gnm_cuda", "kernels"), (extra, "gnm_tensor", "tensor_kernels")):
            lib = linux / (name + ".so")
            self.assertEqual(module["source_sha256"], digest(cuda / (src + ".cu")))
            self.assertEqual(module["sha256"], digest(lib))
            with lib.open("rb") as stream:
                header = stream.read(20)
            self.assertEqual(header[:6], b"\x7fELF\x02\x01")
            self.assertEqual(header[16:20], b"\x03\x00\x3e\x00")

    def test_mismatched_libraries_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fp32, tensor = base / "gnm_cuda.so", base / "gnm_tensor.so"
            fp32.write_bytes(b"stock")
            tensor.write_bytes(b"extension")
            spec = dict(abi=2, fp32_graph_abi=1, fp32_abi=4, target="sm_120",
                        fp32_sha256=digest(fp32), sha256=digest(tensor))
            (base / "tensor_runtime.json").write_text(json.dumps(spec), encoding="ascii")
            (base / "runtime.json").write_text(json.dumps(dict(abi=4, sha256=digest(fp32))), encoding="ascii")
            with patch.object(_native, "library_paths", return_value=(fp32, tensor)), patch.object(ct, "CDLL") as load:
                _native.verified_library(tensor=True)
                load.assert_called_once_with(str(tensor))
                load.reset_mock()
                fp32.write_bytes(b"changed")
                for flag in (False, True):
                    with self.assertRaises(RuntimeError):
                        _native.verified_library(tensor=flag)
                load.assert_not_called()

    def test_library_check_does_not_need_a_driver(self):
        with redirect_stdout(io.StringIO()) as output, patch.object(probe, "driver_info") as driver:
            self.assertEqual(probe.main(["--library-only"]), 0)
        driver.assert_not_called()
        report = json.loads(output.getvalue())
        self.assertIsNone(report["inference"])
        self.assertEqual(report["libraries"], [p.name for p in _native.library_paths()])

    def test_no_driver_cannot_report_success(self):
        with patch.object(probe, "driver_info", side_effect=RuntimeError("driver missing")), \
                patch.object(probe, "predict") as predict, redirect_stdout(io.StringIO()) as output:
            self.assertNotEqual(probe.main(["--models", "unused"]), 0)
        self.assertEqual(json.loads(output.getvalue())["error"], "driver missing")
        predict.assert_not_called()
        class Library:
            def gnm_error(self, code):
                return b"unavailable"
        for code, detail in ((35, "NVIDIA"), (100, "NVIDIA"), (209, "计算能力"), (222, "计算能力")):
            with self.assertRaisesRegex(_CudaFailure, detail):
                _check(Library(), code)
