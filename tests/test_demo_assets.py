"""Keep the demo on one verified job pair when media checks add other outputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.demo import resume_assets


class ResumeAssets(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name).resolve()
        self.out = self.run / "host/output/GNM"
        self.names = ("animation_source_a/take.npz", "resumed_b/take.npz",
                      "animation_c/performance.glb", "live2d_d/performance.motion3.json",
                      "videos/resume_00001_.mp4")
        self.expected = tuple(self.out / n for n in self.names)
        for path in self.expected:
            path.parent.mkdir(parents=True)
            path.touch()

    def write_job(self, name, outputs):
        obj = {"status": {"status_str": "success"}, "outputs": outputs}
        (self.run / (name + ".json")).write_text(json.dumps(obj), "utf8")

    def test_single_folder_and_vfr_queue(self):
        self.assertEqual(resume_assets(self.out), self.expected)
        (self.out / "videos/resume_00002_.mp4").touch()
        (self.out / "resumed_vfr").mkdir()
        (self.out / "resumed_vfr/take.npz").touch()
        with self.assertRaises(ValueError):
            resume_assets(self.out)
        self.write_job("07_animation", {"9": {"text": ["GNM/animation_source_a"]},
                                        "10": {"text": ["GNM/animation_c"]},
                                        "11": {"text": ["GNM/live2d_d"]}})
        with self.assertRaises(ValueError):
            resume_assets(self.out)
        movie = {"type": "output", "subfolder": "GNM\\videos", "filename": "resume_00001_.mp4"}
        output = {"7": {"images": [movie]}, "11": {"text": ["GNM/resumed_b"]}}
        self.write_job("08_resume", output)
        self.assertEqual(resume_assets(self.out), self.expected)
        for bad in ("../resume_00001_.mp4", "wrong.mp4", "resume_missing.mp4", "C:/other.mp4"):
            with self.subTest(file=bad):
                movie["filename"] = bad
                self.write_job("08_resume", output)
                with self.assertRaises(ValueError):
                    resume_assets(self.out)
