"""Quarter-turn and reflection regression on locally encoded MP4 files."""
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
import shutil
import numpy as np
from desktop import workflow as wf
import av

def clip(p,turns,flip,vfr):
    with av.open(str(p),mode='w') as c:
        s=c.add_stream('libx264',rate=10,options={'crf':'8','bf':'0'})
        s.codec_context.width=128
        s.codec_context.height=96
        s.codec_context.pix_fmt='yuv420p'
        s.codec_context.thread_count=1
        s.time_base=s.codec_context.time_base=Fraction(1,1000)
        s.set_display_rotation(turns*90,hflip=bool(flip))
        for n in range(12):
            data=np.full((96,128,3),(25,30,130),np.uint8)
            data[:64,:64]=(211,16,12)
            data[64:,96:]=(20,122,24)
            data[n*4:n*4+8,64:120]=210
            f=av.VideoFrame.from_ndarray(data,format='rgb24')
            f.time_base=Fraction(1,1000)
            f.pts=n*100+(50*(n%2) if vfr else 0)
            for packet in s.encode(f):c.mux(packet)
        for packet in s.encode(None):c.mux(packet)


@unittest.skipUnless(hasattr(av.VideoStream, "set_display_rotation"), "PyAV display matrices required")
class TestVideoOrientation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="GNM 方向 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_seeks_and_conversion_do_not_lose_or_repeat_a_reflection(self):
        for variable in (False, True):
            for turns in range(4):
                for flip in (False, True):
                    with self.subTest(vfr=variable, turns=turns, flip=flip):
                        path = self.root/f"旋转{turns}镜像{flip}变速{variable}.mp4"
                        clip(path, turns, flip, variable)
                        with av.open(str(path)) as c:
                            expected = [np.rot90(f.to_ndarray(format="rgb24"), turns)
                                        for f in c.decode(video=0)]
                            if flip:
                                expected = [np.fliplr(x) for x in expected]
                        media = wf.Media([path])
                        try:
                            self.assertEqual(len(media), 12)
                            self.assertEqual(media.timing.mirrored, flip)
                            for i in (0,11,2,9,6,3,8,10,1,5,7,4):
                                np.testing.assert_allclose(media[i], expected[i], rtol=0, atol=3)
                            if flip:
                                legacy = media.specification()
                                legacy.pop("source_display_mirrored")
                                with self.assertRaisesRegex(ValueError, "镜像"):
                                    media.verify_specification(legacy)
                        finally:
                            media.close()
                        if not (shutil.which("ffmpeg") or (wf.ROOT/"bin/ffmpeg.exe").is_file()):
                            continue
                        out = wf.convert_video(path, self.root/"转换", "20", lambda *a:None)
                        self.assertEqual(list(out.parent.iterdir()), [out])
                        converted = wf.Media([out])
                        try:
                            self.assertFalse(converted.timing.mirrored)
                            self.assertEqual(converted.size, expected[0].shape[1::-1])
                            for y,x in ((16,16),(16,-16),(-16,16),(-16,-16)):
                                np.testing.assert_allclose(converted[0][y,x], expected[0][y,x], rtol=0, atol=8)
                        finally:
                            converted.close()


if __name__ == "__main__":
    unittest.main()
