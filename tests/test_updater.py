"""Offline tests of Studio's release protocol and transactional updater."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from queue import SimpleQueue
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import gnm_update as up
from desktop import update_ui as ui


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def program(v):
    data = {name: ("# " + name + "\n").encode() for name in up.REQUIRED}
    for name in ("gnm_update.py", "desktop/app.py", "GNM-Studio.exe"):
        data[name] = f"# updated {v}\n".encode()
    data["desktop/" + ("old.py" if v == 0 else "new.py")] = b"# migration\n"
    return data


def index(v, data):
    raw = {"version": f"1.4.{v}", "format": up.PROTOCOL, "repository": up.REPOSITORY,
           "python": "3.12-x64", "files": {n: sha(b) for n, b in data.items()}}
    return json.dumps(raw, sort_keys=True).encode()


def bundle(v=1, changes=None, extras=None):
    data = program(v)
    data.update(changes or {})
    data[up.INDEX] = index(v, data)
    data.update(extras or {})
    with io.BytesIO() as f:
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name, payload in data.items():
                z.writestr(up.TOP + name, payload)
        raw = f.getvalue()
    return up.Release(f"1.4.{v}", len(raw), sha(raw)), raw


class Updater(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name) / "整合包 空格 !"
        self.user = ("models/v4_0/example.bin", "data/studio.json", "data/projects/First-Take/scene.json",
                     "data/projects/Personal/project.json", "runtime/python.exe", ".venv/pyvenv.cfg")
        data = program(0)
        data[up.INDEX] = index(0, data)
        for name, payload in {**data, **dict.fromkeys(self.user, b"original")}.items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(payload)

    def assertOriginals(self):
        for file in self.user:
            self.assertEqual((self.root / file).read_bytes(), b"original", file)

    def assertInstalled(self, v):
        data = program(v)
        self.assertEqual((self.root / up.INDEX).read_bytes(), index(v, data))
        for name, expected in data.items():
            self.assertEqual((self.root / name).read_bytes(), expected, name)
        self.assertFalse((self.root / "desktop" / ("old.py" if v else "new.py")).exists())
        self.assertOriginals()

    def stage(self, v=1):
        item, raw = bundle(v, extras={"data/projects/First-Take/scene.json": b"new example"})
        with patch.object(up, "_open", return_value=io.BytesIO(raw)):
            up.stage(self.root, item)
        return item

    def upgrade(self, v=1):
        self.stage(v)
        change = up.prepare(self.root)
        self.assertIsNotNone(change, up.last_result(self.root))
        up.confirm(self.root, change)
        self.assertInstalled(v)

    def test_release_origin_digest_and_version(self):
        item, raw = bundle()
        asset = {"state": "uploaded", "size": len(raw), "name": up.ASSET, "digest": "sha256:" + item.sha256,
                 "browser_download_url": item.url}
        feed = {"tag_name": "v1.4.1", "assets": [asset], "draft": False, "prerelease": False}
        with patch.object(up, "_open", return_value=io.BytesIO(json.dumps(feed).encode())) as remote:
            self.assertEqual(up.latest(), item)
            remote.assert_called_once_with(up.FEED, timeout=12)
        for changed in ({"assets": [asset, asset]}, {"draft": True}, {"prerelease": True},
                        {"tag_name": "v1.4.1-beta"}, {"tag_name": "v1.04.1"},
                        *({"assets": [{**asset, **diff}]} for diff in [
                            {"size": True}, {"size": up.MAX_ZIP+1}, {"digest": None}, {"digest": "sha256:bad"},
                            {"state": "open"}, {"browser_download_url": "https://example.invalid/release.zip"}])):
            with self.subTest(changed=changed), self.assertRaises(up.UpdateError):
                up.release_metadata({**feed, **changed})
        for url in ("http://github.com", "https://github.com.example.invalid", "https://x@github.com/test",
                    "file:///tmp/test", "https://github.com:443/test", "https://github.com/a\\test"):
            with self.subTest(url=url), self.assertRaises(up.UpdateError):
                up._official(url)
        with self.assertRaises(up.UpdateError):
            up._parse(b'{"files":{},"files":{}}')

    def test_content_and_archive_limits(self):
        for bad in ("../desktop/x.py", "desktop/../x.py", "C:/a.py", "runtime/lib/a.py",
                    "desktop/CON.py", "desktop/a.py:stream", "desktop/a.py.", "desktop/a/~1.py",
                    "desktop/foo/roadmap.md", "desktop/.a.py", "desktop/app.PY", "gnmstudio/weights.onnx",
                    "gnmstudio/yunet/model.tflite", "data/studio.json", "check.bat", "desktop//z.py",
                    "gnmstudio/sitecustomize.py", "desktop/App.py", "desktop/__pycache__/a.py"):
            with self.subTest(bad=bad), self.assertRaises(up.UpdateError):
                self._inspect(bundle(changes={bad: b"# asset"}))
        with self.assertRaises(up.UpdateError):
            self._inspect(bundle(changes={"requirements-lock.txt": b"new wheels"}))
        with self.assertRaises(up.UpdateError):
            self._inspect(bundle(extras={"desktop/app.py": b"# mismatch"}))
        with self.assertRaises(SyntaxError):
            self._inspect(bundle(changes={"desktop/app.py": b"wrong def "}))
        with self.assertRaises(up.UpdateError):
            self._inspect(bundle(v=0))

    def _inspect(self, pair):
        item, raw = pair
        path = self.root / "test.zip"
        path.write_bytes(raw)
        return up.inspect_archive(path, item, up.installed(self.root))

    def test_python_310_protects_its_own_dependency_lock(self):
        pair = bundle(changes={"desktop/requirements-310.txt": b"new wheels"})
        with patch.object(up.sys, "version_info", (3, 10, 20)):
            with self.assertRaisesRegex(up.UpdateError, "运行环境"):
                self._inspect(pair)
        # Existing Python 3.12 installations can gain the 3.10 installer
        # files without changing their own runtime or pinned requirements.
        with patch.object(up.sys, "version_info", (3, 12, 10)):
            self._inspect(pair)

    def test_rollback_and_protected_content(self):
        self.upgrade()
        self.assertEqual(up.previous(self.root)["version"], "1.4.0")
        up.set_settings(self.root, "auto")
        up.schedule_restore(self.root)
        self.assertIsNone(up.prepare(self.root))
        self.assertInstalled(0)
        self.assertIsNone(up.previous(self.root))
        self.assertEqual(up.settings(self.root), "manual")

    def test_fault_before_confirmation_restores_previous_pointer(self):
        self.upgrade()
        first = up.previous(self.root)
        self.stage(2)
        version = up.prepare(self.root)
        self.assertInstalled(2)
        up._write(up._state(self.root, "last-good.json"), {"backup": version[0]})
        self.assertIsNone(up.prepare(self.root))
        self.assertInstalled(1)
        self.assertEqual(first, up.previous(self.root))
        self.assertIsNone(up.pending(self.root))

    def test_irrelevant_old_backup_is_optional(self):
        self.upgrade()
        up._state(self.root, "last-good.json").write_bytes(b"truncated")
        self.assertIsNone(up.optional_previous(self.root))
        self.upgrade(2)
        self.assertEqual(up.previous(self.root)["version"], "1.4.1")

    def test_pending_zip_and_settings(self):
        self.assertEqual(up.settings(self.root), "manual")
        with self.assertRaises(up.UpdateError):
            up.set_settings(self.root, "unstable")
        item = self.stage()
        with self.assertRaises(up.UpdateError):
            self.stage()
        up.cancel_pending(self.root)
        self.assertFalse(up._bundle(self.root, item).exists())
        self.assertIsNone(up.pending(self.root))
        self.assertInstalled(0)
        # A second ZIP can have a different timestamp and therefore a new
        # digest and filename. Damage the pending file, never the old one.
        item = self.stage()
        self.assertTrue(up._bundle(self.root, item).is_file())
        up._bundle(self.root, item).write_bytes(b"damaged")
        self.assertIsNone(up.prepare(self.root))
        self.assertInstalled(0)
        self.assertFalse(up.pending(self.root))

    def test_cancel_length_and_damaged_digest(self):
        item, raw = bundle()
        cancel = threading.Event()
        for payload in (raw[:-2], raw+b"!", raw[::-1], raw):
            with self.subTest(size=len(payload)), patch.object(up, "_open", return_value=io.BytesIO(payload)):
                if payload == raw:
                    cancel.set()
                with self.assertRaises(up.UpdateError):
                    up.stage(self.root, item, cancel=cancel)
                self.assertIsNone(up.pending(self.root))
                self.assertFalse(list(up.state_dir(self.root).glob("*.part")))
                self.assertInstalled(0)

    def test_local_edits_and_missing_files_block_changes(self):
        path = self.root / "desktop/app.py"
        for value in (b"# custom", program(1)["desktop/app.py"], None):
            self.stage()
            if value is None:
                path.unlink()
            else:
                path.write_bytes(value)
            with self.subTest(value=value):
                self.assertIsNone(up.prepare(self.root))
                self.assertEqual(path.read_bytes() if path.exists() else None, value)
                self.assertFalse(up.pending(self.root))
                self.assertEqual(up.installed(self.root)["version"], "1.4.0")
                self.assertOriginals()
            path.write_bytes(program(0)["desktop/app.py"])

    def test_late_change_prevents_confirmation_and_is_preserved(self):
        self.stage()
        change = up.prepare(self.root)
        edited = self.root / "desktop/workflow.py"
        edited.write_bytes(b"# owner")
        with self.assertRaises(up.UpdateError):
            up.confirm(self.root, change)
        self.assertIsNone(up.prepare(self.root))
        self.assertEqual(edited.read_bytes(), b"# owner")
        self.assertIn("desktop/workflow.py", up.last_result(self.root))
        self.assertEqual(up.installed(self.root)["version"], "1.4.0")
        self.assertEqual(up.settings(self.root), "manual")
        self.assertOriginals()

    def test_changed_unchanged_file_blocks_rollback(self):
        self.upgrade()
        up.schedule_restore(self.root)
        edited = self.root / "desktop/workflow.py"
        edited.write_bytes(b"# custom")
        self.assertIsNone(up.prepare(self.root))
        self.assertIn("desktop/workflow.py", up.last_result(self.root))
        self.assertEqual(up.installed(self.root)["version"], "1.4.1")
        self.assertEqual(edited.read_bytes(), b"# custom")
        self.assertOriginals()

    def test_locked_retries_recheck_old_content(self):
        dest = self.root / "desktop/app.py"
        before = up.digest(dest)
        def locked(_a, _b):
            dest.write_bytes(b"local edits")
            raise PermissionError()
        with patch.object(os, "replace", side_effect=locked) as tries, patch.object(up.time, "sleep"):
            with self.assertRaises(up.UpdateError):
                up._atomic(dest, b"new", sha(b"new"), before=before)
            tries.assert_called_once()
        self.assertEqual(dest.read_bytes(), b"local edits")

    def test_recovery_record_is_last_to_clear(self):
        self.stage()
        change = up.prepare(self.root)
        up.set_settings(self.root, "auto")
        item = change[1]
        up._receipt(self.root, {"action": "upgrade", "version": item.version,
                                "size": item.size, "sha256": item.sha256})
        remove = Path.unlink
        def interrupted(file, *a, **kw):
            if file.name == "pending.json":
                raise SystemExit()
            return remove(file, *a, **kw)
        with patch.object(Path, "unlink", new=interrupted), self.assertRaises(SystemExit):
            up.prepare(self.root)
        self.assertTrue(up._state(self.root, "recover.json").is_file())
        self.assertEqual(up.settings(self.root), "manual")
        self.assertIsNone(up.prepare(self.root))
        self.assertIsNone(up.pending(self.root))
        self.assertInstalled(0)

    def test_exclusive_session_prevents_parallel_updates(self):
        path = up.state_dir(self.root) / "session.lock"
        with up._lock(path, shared=True), up._lock(path, shared=True):
            with self.assertRaises(up.UpdateError), up._lock(path):
                self.fail("must not take a write lock")
        with up._lock(path):
            with self.assertRaises(up.UpdateError), up._lock(path, shared=True):
                self.fail("must not take a read lock")

    def test_ui_manual_auto_cache_and_cancel(self):
        dummy = SimpleNamespace(closing=False)
        with patch.object(ui, "__version__", "1.4.0"), patch.object(ui, "_fetch") as network:
            manager = ui.Updates(dummy, self.root)
            self.assertTrue(manager.supported)
            manager.startup()
            network.assert_not_called()
            up.set_settings(self.root, "notify")
            up._write(up._state(self.root, "checked.json"), {"time": int(ui.time.time()), "latest": "1.4.1"})
            manager = ui.Updates(dummy, self.root)
            manager.startup()
            network.assert_not_called()
            self.assertIn("1.4.1", manager.message)
        item, raw = bundle()
        with patch.object(ui, "__version__", "1.4.0"), patch.object(up, "latest", return_value=item), \
                patch.object(up, "_open", return_value=io.BytesIO(raw)):
            events = SimpleQueue()
            ui._fetch(self.root, "1.4.0", True, None, threading.Event(), events)
            manager.events, manager.running = events, True
            manager.poll()
            self.assertEqual(manager.scheduled["version"], item.version)
            manager._primary()
            self.assertIsNone(up.pending(self.root))
            self.assertInstalled(0)

    def test_bad_index_warning_reaches_interface(self):
        (self.root / up.INDEX).write_bytes(b"{}")
        up.state_dir(self.root)
        up._result(self.root, "请核对 gnm-release.json。自动更新已暂停。")
        studio = SimpleNamespace(update_badge=Mock(), release_btn=Mock())
        manager = ui.Updates(studio, self.root)
        self.assertIn(up.INDEX, manager.message)
        manager.startup()
        studio.update_badge.configure.assert_called_once_with(text="更新已暂停")

    def test_network_failure_never_reports_signed_url(self):
        events = SimpleQueue()
        with patch.object(up, "latest", side_effect=OSError("temporary signed URL")):
            ui._fetch(self.root, "1.4.0", False, None, threading.Event(), events)
        key, message = events.get_nowait()
        self.assertEqual(key, "error")
        self.assertNotIn("signed", message)
        self.assertInstalled(0)


if __name__ == "__main__":
    unittest.main()
