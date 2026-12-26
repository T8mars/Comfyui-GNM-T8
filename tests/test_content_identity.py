"""Regression coverage for same-size source edits and restored mtime."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np
from PIL import Image

from desktop import workflow as wf
from gnmstudio import api
from test_ui import TkSession


def make_movie(path, change=-1):
    # Raw frames ensure identical headers, packet sizes, indexes and timestamps.
    with av.open(str(path), "w", format="avi") as movie:
        stream = movie.add_stream("rawvideo", rate=10)
        stream.width, stream.height, stream.pix_fmt = 96, 72, "bgr24"
        for i in range(80):
            pixels = np.full((72, 96, 3), 240 if i == change else i+15, np.uint8)
            for p in stream.encode(av.VideoFrame.from_ndarray(pixels, format="bgr24")):
                movie.mux(p)
        for p in stream.encode():
            movie.mux(p)


class TestContent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="GNM 源片验证 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = self.root/"原始.avi"
        self.b = self.root/"修改.avi"
        make_movie(self.a)
        make_movie(self.b, change=15)
        self.assertEqual(self.a.stat().st_size, self.b.stat().st_size)
        self.assertEqual(api.video_sample_hash(self.a), api.video_sample_hash(self.b))
        self.assertNotEqual(self.a.read_bytes(), self.b.read_bytes())

    def opened(self, path):
        m = wf.Media([path])
        self.addCleanup(m.close)
        return m

    def test_unsampled_edit_blocks_relink_and_keeps_legacy_compatibility(self):
        a, b = self.opened(self.a), self.opened(self.b)
        self.assertEqual((a.size, a.fps, len(a)), (b.size, b.fps, len(b)))
        self.assertFalse(np.array_equal(a[15], b[15]))
        track = api.blank(20, *a.size, a.fps, "video")
        track.valid.fill(True)
        a.bind_timing(track, 5)
        take = api.initialize(track, np.eye(3))
        a.bind_timing(take, 5)
        with self.assertRaisesRegex(ValueError, "内容"):
            b.verify_specification(a.specification())
        for result in (track, take):
            with self.assertRaisesRegex(ValueError, "内容"):
                b.verify_timing(result, 5)
        legacy = a.specification()
        digest = legacy.pop("source_content_sha256")
        self.assertEqual(digest, hashlib.sha256(self.a.read_bytes()).hexdigest())
        self.assertEqual(digest, track.source["source_content_sha256"])
        self.assertEqual(digest, take.meta["source_content_sha256"])
        a.verify_specification(legacy)
        clone = self.root/"同一内容.avi"
        shutil.copyfile(self.a, clone)
        self.opened(clone).verify_timing(take, 5)
        self.assertNotIn("source_content_sha256", api.repeat_template(take.slice(0, 1)).meta)

    def test_interrupt_and_change_during_read(self):
        hit = []
        def cancel():
            hit.append(True)
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            api.video_content_hash(self.a, check=cancel)
        self.assertTrue(hit)
        def change():
            if len(hit) == 1:
                hit.append(False)
                self.a.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "改变"):
            api.video_content_hash(self.a, check=change)
        self.a.rename(self.root/"closed.bin")

    def test_hot_checks_skip_full_read_but_relink_does_not(self):
        media = self.opened(self.a)
        with patch.object(api, "video_content_hash", wraps=api.video_content_hash) as checked:
            for _ in range(4):
                media.verify_video_file()
            self.assertEqual(checked.call_count, 0)
            self.opened(self.b)
            self.assertEqual(checked.call_count, 1)

    def test_preview_invalidates_pixels_after_in_place_write(self):
        path = self.root/"静帧.bmp"
        Image.new("RGB", (32, 64), (120, 50, 60)).save(path)
        stamp = path.stat()
        img = self.opened(path)
        self.assertEqual(tuple(img[0][0, 0]), (120, 50, 60))
        Image.new("RGB", (32, 64), (77, 100, 200)).save(path)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(tuple(img[0][0, 0]), (77, 100, 200))

    def test_change_after_import_is_never_saved_as_matching(self):
        media = self.opened(self.a)
        # Reopen the same path after closing the native decoder's read handle.
        stamp = self.a.stat()
        media.close()
        self.a.write_bytes(self.b.read_bytes())
        os.utime(self.a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "变化|改变"):
            media.verify_video_file()


class TestTrackingContent(TkSession):
    def test_tracking_only_cannot_reuse_changed_still_with_same_attributes(self):
        path = self.base/"演员.bmp"
        def draw(color):
            Image.new("RGB", (96, 72), color).save(path)
        draw((10, 20, 30))
        s = self.s
        s.replace(wf.Media([path]))
        self.wait()
        s.analyze(True)
        self.wait()
        self.assertEqual(self.engine.n_track, 1)
        old_digest = s.media.photo_order_hash
        stamp = path.stat()
        draw((170, 90, 30))
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(stamp.st_size, path.stat().st_size)
        s.analyze(True)
        self.wait()
        self.assertEqual(self.engine.n_track, 2)
        self.assertNotEqual(old_digest, s.media.photo_order_hash)
        self.assertEqual(tuple(s.media[0][0, 0]), (170, 90, 30))
        s.analyze(True)
        self.wait()
        self.assertEqual(self.engine.n_track, 2)

    def test_mid_analysis_pixel_change_does_not_replace_results(self):
        path = self.base/"演员.bmp"
        Image.new("RGB", (96, 72), (10, 20, 30)).save(path)
        s = self.s
        s.replace(wf.Media([path]))
        s.analyze()
        self.wait()
        original = s.take
        stamp = path.stat()
        predict = self.engine.predict
        def alter(*args, **kwargs):
            result = predict(*args, **kwargs)
            Image.new("RGB", (96, 72), (170, 90, 30)).save(path)
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            return result
        with patch.object(self.engine, "predict", side_effect=alter):
            s.analyze()
            self.wait()
        self.assertTrue(self.errors)
        self.errors.clear()
        self.assertIs(original, s.take)
