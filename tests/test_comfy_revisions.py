"""Coverage for in-place model replacement and independent change clocks."""
import hashlib
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from gnmstudio import assets


class TestFileRevision(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "v4_0/shape/gnm_head.npz"
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"GNM 0001")
        self.addCleanup(assets.digest.cache_clear)

    def test_in_place_restored_time_invalidates_all_three_caches(self):
        old = self.file.stat()
        token = assets.file_revision(self.file, old)
        self.assertIsInstance(token, int)
        self.assertEqual(token, assets.file_revision(self.file))
        sig = assets.signature(self.file)
        self.assertEqual(sig, assets.signature(self.file))
        digest = assets.digest(sig)
        before = assets.fingerprint(self.root, "shape")
        self.file.write_bytes(b"GNM 0002")
        os.utime(self.file, ns=(old.st_atime_ns, old.st_mtime_ns))
        changed = self.file.stat()
        for key in ("st_mtime_ns", "st_size", "st_ino"):
            self.assertEqual(getattr(old, key), getattr(changed, key))
        self.assertNotEqual(assets.file_revision(self.file), token)
        self.assertNotEqual(assets.signature(self.file), sig)
        self.assertNotEqual(assets.fingerprint(self.root, "shape"), before)
        self.assertNotEqual(assets.digest(assets.signature(self.file)), digest)

    @unittest.skipUnless(os.name == "nt", "Windows FILE_BASIC_INFO")
    def test_rapid_replacements_do_not_reuse_a_coarse_clock_tick(self):
        old = self.file.stat()
        stamps = set()
        for number in range(64):
            payload = number.to_bytes(8, "little")
            self.file.write_bytes(payload)
            os.utime(self.file, ns=(old.st_atime_ns, old.st_mtime_ns))
            signature = assets.signature(self.file)
            self.assertNotIn(signature, stamps)
            stamps.add(signature)
            self.assertEqual(assets.digest(signature), hashlib.sha256(payload).hexdigest())

    def test_cancellation_during_a_revision_probe_is_not_a_clock_failure(self):
        with patch.object(assets.os, "name", "nt"), patch.object(assets, "_windows_clock") as clock:
            clock.return_value.side_effect = InterruptedError("stop")
            with self.assertRaises(InterruptedError), patch.object(assets, "_digest_file") as digest:
                assets.file_revision(self.file)
            digest.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows FILE_BASIC_INFO")
    def test_native_clock_reads_without_copying_data_or_leaking_handles(self):
        with patch.object(assets, "_digest_file", side_effect=AssertionError("read model payload")):
            values = {assets.file_revision(self.file) for _ in range(40)}
            self.assertEqual(len(values), 1)
            self.assertGreater(values.pop(), 0)
        self.file.rename(self.root / "moved.npz")

    @unittest.skipUnless(os.name == "nt", "Windows clock failure")
    def test_unsupported_clock_uses_uncached_interruptible_content(self):
        for clock in (lambda p: None, lambda p: (_ for _ in ()).throw(PermissionError())):
            with self.subTest(query=clock), patch.object(assets, "_windows_clock", return_value=clock):
                digest = hashlib.sha256(self.file.read_bytes()).hexdigest()
                self.assertEqual(assets.file_revision(self.file), -1-int(digest, 16))
                with self.assertRaises(FileNotFoundError):
                    assets.file_revision(self.root / "not-there")
                def stop():
                    raise InterruptedError()
                with assets.verify_interrupt(stop), self.assertRaises(InterruptedError):
                    assets.file_revision(self.file)

    def test_posix_reuses_supplied_stat(self):
        with patch.object(assets.os, "name", "posix"), patch.object(assets, "_windows_clock") as query:
            self.assertEqual(assets.file_revision("x", type("Stat", (), {"st_ctime_ns": 37})), 37)
            query.assert_not_called()
