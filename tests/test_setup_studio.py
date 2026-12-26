"""Offline tests for the independent Windows installer. No package installs."""
import contextlib
import io
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import setup_studio as setup


class SetupStudio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.lock = self.root / "requirements-lock.txt"
        self.lock.write_bytes((setup.ROOT / self.lock.name).read_bytes())
        self.args = SimpleNamespace(yes=True, check=False, wheelhouse=None)
        self.pins = setup.locked_packages(self.lock)

    def test_lock_matches_only_pinned_windows_wheels(self):
        self.assertEqual(len(set(self.pins)), len(setup.WHEELS))
        for name in self.pins:
            self.assertRegex(setup.WHEELS[name], r"^[0-9a-f]{64}$")
        original = self.lock.read_text("utf-8")
        for suffix in ("--extra-index-url https://example.invalid", "example @ file:///local",
                       "numpy>=1", "new==1", self.pins[0]):
            self.lock.write_text(original+"\n"+suffix, encoding="utf-8")
            with self.subTest(extra=suffix), self.assertRaises(setup.SetupError):
                setup.locked_packages(self.lock)
        self.lock.write_text("\n".join(self.pins[:-1]), encoding="utf-8")
        with self.assertRaises(setup.SetupError):
            setup.locked_packages(self.lock)

    def test_process_environment_ignores_active_environment_and_pip_options(self):
        dirty = dict(PIP_TARGET="outside", PIP_USER="1", PIP_CONFIG_FILE="global.ini",
                     PIP_EXTRA_INDEX_URL="never", PYTHONPATH="elsewhere", PYTHONHOME="bad",
                     VIRTUAL_ENV="comfy", TCL_LIBRARY="external", TCLLIBPATH="external")
        with patch.dict(os.environ, dirty):
            child = setup.child_env(self.root)
            self.assertEqual(os.environ["PIP_TARGET"], "outside")
        self.assertFalse(set(dirty).difference({"PIP_CONFIG_FILE"}).intersection(child))
        self.assertEqual(child["TEMP"], str(self.root))
        self.assertEqual(child["PIP_CONFIG_FILE"], os.devnull)
        self.assertEqual(child["PIP_DISABLE_PIP_VERSION_CHECK"], "1")
        self.assertEqual(child["DO_NOT_TRACK"], "1")

    def test_pip_only_accepts_verified_wheels(self):
        online = setup.install_args(self.lock, None)
        local = setup.install_args(self.lock, self.root / "本地 wheel")
        for cmd in (local, online):
            for flag in ("--isolated", "--disable-pip-version-check", "--require-hashes",
                         "--only-binary=:all:", "--no-cache-dir", "--no-deps", "--no-input"):
                self.assertIn(flag, cmd)
        self.assertIn("https://pypi.org/simple", online)
        self.assertIn("--no-index", local)
        self.assertNotIn("--index-url", local)
        self.assertIn((self.root / "本地 wheel").as_uri(), local)

    def test_check_and_decline_never_create_environment(self):
        for args in (["--check"], [], ["--yes", "--wheelhouse", str(self.root / "missing")]):
            with patch.object(setup, "ROOT", self.root), patch.object(setup, "check_python"), \
                    patch.object(setup, "execute") as run, patch("builtins.input", return_value=""), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertNotEqual(setup.main(args), 0)
                run.assert_not_called()
            self.assertEqual(list(self.root.iterdir()), [self.lock])

    def test_broken_or_in_progress_environment_is_never_repaired_in_place(self):
        folder = self.root / ".venv"
        folder.mkdir()
        user_data = folder / "用户文件"
        user_data.write_bytes(b"untouched")
        with patch.object(setup, "execute") as run:
            for pending in (False, True):
                if pending:
                    (folder/setup.PENDING).touch()
                with self.assertRaises(setup.SetupError):
                    setup.setup(self.root, self.args)
                self.assertEqual(user_data.read_bytes(), b"untouched")
            run.assert_not_called()

    def test_runtime_has_priority_without_lock_or_new_install(self):
        folder = self.root / "runtime"
        folder.mkdir()
        (self.root / ".venv").mkdir()
        self.lock.unlink()
        for name in ("python.exe", "pythonw.exe", "python312._pth"):
            (folder / name).touch()
        with patch.object(setup, "execute") as run, contextlib.redirect_stdout(io.StringIO()):
            setup.setup(self.root, self.args)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], folder / "python.exe")
        self.assertEqual(run.call_args.kwargs["runtime"], folder)

    def test_existing_environment_must_be_independent(self):
        folder = self.root / ".venv"
        (folder/"Scripts").mkdir(parents=True)
        for name in ("python.exe", "pythonw.exe"):
            (folder/"Scripts"/name).touch()
        cfg = folder / "pyvenv.cfg"
        cfg.write_text("include-system-site-packages = true\n", encoding="utf8")
        with patch.object(setup, "execute") as run, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(setup.SetupError):
                setup.setup(self.root, self.args)
            run.assert_not_called()
            cfg.write_text("include-system-site-packages = false\n", encoding="utf8")
            setup.setup(self.root, self.args)
            run.assert_called_once()
            self.assertEqual(run.call_args.args[1][0], "-c")
            self.assertEqual(set(run.call_args.args[1][3:]), set(self.pins))

    def test_failed_install_preserved_and_path_reusable(self):
        def fail(*args):
            (self.root/".venv"/"preserved").write_bytes(b"sample")
            raise subprocess.CalledProcessError(1, args[1])
        with patch.object(setup, "execute", side_effect=fail), \
                patch.object(setup, "check_python"), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                setup.setup(self.root, self.args)
        self.assertFalse((self.root/".venv").exists())
        failed, = (self.root / "data").glob("setup-failed-*")
        self.assertEqual((failed/"preserved").read_bytes(), b"sample")

    def test_failure_does_not_move_a_different_directory(self):
        folder = self.root / ".venv"
        folder.mkdir()
        setup.preserve_failed(folder, self.root.stat())
        self.assertTrue(folder.is_dir())
        self.assertFalse((self.root/"data").exists())

    def test_install_succeeds_only_after_validation(self):
        def run(executable, args, temp, **kwargs):
            venv = self.root / ".venv"
            self.assertTrue((venv/setup.PENDING).exists())
            if "venv" in args:
                self.assertEqual(args[-1], venv)
                (venv/"Scripts").mkdir()
                for name in ("python.exe", "pythonw.exe"):
                    (venv/"Scripts"/name).touch()
                (venv/"pyvenv.cfg").write_text("include-system-site-packages = false")
            else:
                self.assertEqual(executable, venv/"Scripts/python.exe")
                if "install" in args:
                    lines = args[-1].read_text("ascii").splitlines()
                    self.assertEqual(lines, [p+" --hash=sha256:"+setup.WHEELS[p] for p in self.pins])
        with patch.object(setup, "execute", side_effect=run) as calls, \
                patch.object(setup, "check_python"), contextlib.redirect_stdout(io.StringIO()):
            setup.setup(self.root, self.args)
        self.assertEqual(calls.call_count, 5)
        self.assertFalse((self.root/".venv"/setup.PENDING).exists())

    def test_ffmpeg_is_optional_and_not_started(self):
        output = io.StringIO()
        with patch.object(setup.shutil, "which", return_value=None), \
                patch.object(setup.subprocess, "run") as run, contextlib.redirect_stdout(output):
            setup.instructions(self.root)
            (self.root/"bin").mkdir()
            (self.root/"bin"/"ffmpeg.exe").touch()
            setup.instructions(self.root)
            run.assert_not_called()
        self.assertIn("视频导出需另备", output.getvalue())
        self.assertIn("已找到 FFmpeg", output.getvalue())
