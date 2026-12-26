"""Presentation clock, color and crop checks with locally encoded test patterns."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import av
import numpy as np
from desktop import workflow as wf
from test_orientation import clip


class Clip:
    def __init__(self, media, start, stop):
        self.times = media.timing.segment(start, stop)
        self.meta = dict(source_sample_sha256=media.video_hash, source_first_frame=0,
                         source_start_seconds=float(self.times[0] + media.timing.first_pts_s),
                         source_crop_xywh=None)
        self.times -= self.times[0]

    def __len__(self):
        return len(self.times)


@unittest.skipUnless(hasattr(av.VideoStream, "set_display_rotation"), "requires display matrix writing")
class TestFloatVideo(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"方向 测试.mp4"
        clip(self.path, 1, True, True)

    def load(self, **options):
        media = wf.Media([self.path], **options)
        self.addCleanup(media.close)
        return media

    def test_display_crop_and_clock(self):
        video = self.load(float_rgb=True, crop=(8, 4, 77, 110))
        self.assertEqual(video.size, (77, 110))
        with av.open(str(self.path)) as c:
            expected = []
            for frame in c.decode(video=0):
                rgb = np.rint(np.clip(frame.to_ndarray(format="gbrpf32le"), 0, 1)*255)
                expected.append(np.fliplr(np.rot90(rgb))[4:114, 8:85].astype(np.uint8))
        for i in (11, 0, 3, 5, 1, 10, 7, 9, 8, 4, 6, 2):
            np.testing.assert_array_equal(video[i], expected[i])
        stored = video.specification()
        replay = self.load(**wf.input_options(stored))
        replay.verify_specification(stored)
        np.testing.assert_array_equal(replay[7], expected[7])
        with self.assertRaisesRegex(ValueError, "解码"):
            replay.verify_specification(dict(stored, source_decode="standard"))
        with self.assertRaisesRegex(ValueError, "裁剪"):
            self.load(float_rgb=True, crop=(10, 9, 99, 88))

    def test_relative_clip_must_match_entire_clock(self):
        video = self.load(float_rgb=True)
        item = Clip(video, 4, 10)
        self.assertTrue(wf.input_options(item.meta)["float_rgb"])
        self.assertEqual(video.linked_frame(item, 0), 4)
        video.verify_timing(item, 4)
        with self.assertRaises(ValueError):
            video.verify_timing(item, 0)
        item.times[2] += .001
        with self.assertRaises(ValueError):
            video.verify_timing(item, 4)
        item.times[2] -= .001
        video.bind_timing(item, 4, analysis=False)
        self.assertEqual(item.meta["source_first_frame"], 4)
        self.assertEqual(item.meta["source_decode"], "float_rgb")
        video.verify_timing(item, 4)
        self.assertTrue(item.meta["source_display_mirrored"])
        with self.assertRaisesRegex(ValueError, "解码"):
            self.load().verify_timing(item, 4)

    def test_bad_options_and_non_video(self):
        for bad in ("v1", [0,0,1], [0,0,True,3], [0,-1,1,1], [1,1,0,1]):
            with self.assertRaises(ValueError):
                wf.input_options({"source_crop_xywh": bad})
        with self.assertRaises(ValueError):
            wf.input_options({"source_decode":"unsupported"})
        with self.assertRaises(ValueError):
            wf.Media([Path(__file__)], float_rgb=True)
        media = self.load(float_rgb=True)
        for origin in (float("inf"), "0", True, 10**1000):
            with self.assertRaises(ValueError):
                item = Clip(media, 0, 3)
                item.meta["source_start_seconds"] = origin
                media.linked_frame(item, 0)

if __name__ == "__main__":
    unittest.main()
