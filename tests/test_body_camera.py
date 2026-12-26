"""Reject foreground-only motion. Check real camera solving and cut isolation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from desktop import body_camera as camera, body_stage
from gnmstudio import body
from tools import body_camera_validate as rig


class Background(unittest.TestCase):
    def test_stance_needs_uniform_backdrop_and_both_legs_consistently_still(self):
        n = 72
        times = np.arange(n)/24.
        p = np.ones((n, 33, 3), "f")
        offsets = np.array([[-50, -200], [50, -200], [-31, -22], [31, -22],
                            [-60, 110], [60, 110], [-75, 256], [75, 256],
                            [-75, 273], [75, 273], [-85, 301], [85, 301]])
        p[:, [11, 12, *range(23, 33)], :2] = [270, 480] + offsets*np.linspace(1., 1.18, n)[:, None, None]
        support = np.ones((n, 33), bool)
        shots = np.repeat([0, 1], n//2)
        c = camera.Camera(540, 960, times)
        c.uniform = {i: True for i in (0, 12, 24, 35, 36, 48, 60, 71)}
        c.pairs[36] = np.array([1., 0., 0., 0.])  # actual background information wins
        motion, assumed = c.in_place(None, shots, p, support, 540, 960)
        np.testing.assert_array_equal(assumed, shots == 0)
        np.testing.assert_array_equal(motion[shots == 1, 0], 1.)
        self.assertAlmostEqual(motion[35, 0], 1.+.18*35/71, places=4)
        c.uniform[12] = False
        self.assertEqual(c.in_place(None, shots, p, support, 540, 960), (None, None))
        support[17, 28] = False
        self.assertIsNone(camera._stance_scale(p, support, times, 540, 960))
        support[:] = True
        p[:, 27, 1] += 70*np.sin(7*times)
        self.assertIsNone(camera._stance_scale(p, support, times, 540, 960))

    def test_portrait_mask_preserves_background_despite_outstretched_hand(self):
        p = np.array([[85, 62], [135, 62], [84, 146], [136, 146],
                      [85, 326], [139, 326], [200, 75], [203, 41]], "f")
        mask = camera._mask((416, 234), p, np.ones(len(p)), np.ones(2))
        self.assertTrue(all(mask[int(y), int(x)] == 0 for x, y in p))
        self.assertFalse(mask[174, 115])
        self.assertEqual(mask[306, 205], 255)
        self.assertFalse(mask[0].any())

    def test_sparse_motion_foreground_parallax_nonrigid(self):
        rng = np.random.default_rng(234)
        size = np.array([360, 320])
        a = rng.uniform(-.46, .46, (80, 2)) * size
        self.assertIsNone(camera._fit(a[:13], a[:13], size))
        self.assertIsNone(camera._fit(a*.3, a*.31, size))
        b = a.copy()
        b[:40, 0] += 17.
        self.assertIsNone(camera._fit(a, b, size))
        self.assertIsNone(camera._fit(a, a*[1.04, 1.], size))
        self.assertIsNone(camera._fit(a, a*1.5, size))
        self.assertIsNone(camera._fit(a, a+[60., 76.], size))
        b = camera._rotate(a, np.cos(.024), np.sin(.024))*1.027 + [4., -1.]
        b[:10] += [55, 5]
        scale, shift, angle = camera._fit(a, b, size)
        self.assertAlmostEqual(angle, .024, places=7)
        self.assertAlmostEqual(scale, 1.027, places=7)
        np.testing.assert_allclose(shift, [4., -1.])

    def test_vfr_hole_disables_only_affected_shot(self):
        t = np.linspace(0., 2.1, 33)
        t[4] += .04
        shots = np.repeat(np.arange(3), 11)
        c = camera.Camera(1000, 600, t)
        ids = [0, 2, 3, 5, 7, 10, 11, 12, 13, 14, 20, 21, 22, 24, 26, 27, 28, 30, 32]
        c.pairs = {i: np.array([1.+.12*t[i], 10.*t[i], 5., .04*t[i]]) for i in ids}
        c.pairs[24] = None
        out = c.finish(shots)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out[4, 0], 1.+.12*t[4], places=6)
        self.assertAlmostEqual(out[4, 1], 10.*t[4], places=6)
        self.assertAlmostEqual(c.roll[4], .04*t[4], places=6)
        np.testing.assert_array_equal(out[11:, 0], 1.)
        np.testing.assert_array_equal(out[11:, 1:], 0.)
        np.testing.assert_array_equal(c.roll[11:], 0.)

    def test_only_reacquired_continuous_background_may_span_an_occluder(self):
        t = np.arange(30) / 5.
        shots = np.zeros(len(t), int)

        def camera_with_gap(t, start=7, end=13):
            c = camera.Camera(720, 1280, t)
            c.pairs = {i: np.array([1.+.022*s, 5.*s, -3.*s, .007*s])
                       for i, s in enumerate(t) if i <= start or i >= end}
            c.bridges[end] = start
            return c

        c = camera_with_gap(t)
        result = c.finish(shots)
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result[:, 0], 1.+.022*t, atol=1.e-6)
        np.testing.assert_allclose(result[:, 1], 5.*t, atol=1.e-6)
        np.testing.assert_allclose(c.roll, .007*t, atol=1.e-6)
        c.bridges.clear()
        self.assertIsNone(c.finish(shots))
        c = camera_with_gap(t)
        for i in range(13, len(t)):
            c.pairs[i][0] += .035  # inconsistent movement beyond the occluder
        self.assertIsNone(c.finish(shots))
        self.assertIsNone(camera_with_gap(t, 7, 14).finish(shots))
        self.assertIsNone(camera_with_gap(t, 1, 5).finish(shots))
        self.assertIsNone(camera_with_gap(t, 24, 28).finish(shots))
        hole = t.copy()
        hole[10:] += .25
        self.assertIsNone(camera_with_gap(hole, 8, 11).finish(shots))

    def test_camera_cut_drops_even_the_previous_clean_reference(self):
        t = np.arange(10) / 5.
        c = camera.Camera(300, 300, t)
        image = np.random.default_rng(17).integers(0, 255, (300, 300, 3), np.uint8)
        c.observe(0, image, None, True)
        self.assertIsNotNone(c.anchor)
        c.reserve = (0, *c.anchor[1:3], c.anchor[4])
        c.gap = 0
        c.observe(1, np.full_like(image, 100), None, True)
        self.assertIsNone(c.reserve)
        self.assertIsNone(c.gap)
        self.assertIsNone(c.anchor)
        self.assertNotIn(1, c.pairs)

    def test_small_zoom_needs_sustained_background_evidence(self):
        import cv2 as cv
        times = np.arange(48)/24.
        shots = np.zeros(len(times), int)
        rng = np.random.default_rng(41)
        base = rng.integers(0, 255, (240, 384, 3), np.uint8)
        for strength in (.018, .003):
            observed = camera.Camera(384, 240, times)
            for i, scale in enumerate(1. + strength*times/times[-1]):
                mapping = cv.getRotationMatrix2D((191.5, 119.5), 0, scale)
                observed.observe(i, cv.warpAffine(base, mapping, (384, 240)), None, i == 0)
            result = observed.finish(shots)
            if strength < .01:
                self.assertIsNone(result)
            else:
                self.assertIsNotNone(result)
                np.testing.assert_allclose(result[:, 0], 1.+strength*times/times[-1], atol=.001)

    def test_untextured_and_static_shots(self):
        c = camera.Camera(1280, 720, np.arange(40)/24.)
        black = np.zeros((720, 1280, 3), np.uint8)
        for i in range(40):
            c.observe(i, black, None, i == 20)
        self.assertIsNone(c.finish(np.repeat([0, 1], 20)))
        self.assertIsNone(c.roll)
        points = np.zeros((5, 33, 3), "f")
        self.assertIs(camera.rectify(points, None, 1280, 720), points)

    def test_roll_zoom_inverse_at_chunk_boundary(self):
        n = 2051
        rng = np.random.default_rng(1234)
        source = rng.uniform(.1, .8, (n, 33, 3)).astype("f")
        xy = source.copy()
        center = [400, 320]
        xy[..., :2] = center + (source[..., :2]-.5)*600.
        geom = xy.copy()
        world = source.copy()
        motion = np.zeros((n, 3), "f")
        motion[:, 0] = 1.
        motion[1010:, 0] += .06
        motion[1020:, 1:] = [4., 6.]
        roll = np.linspace(0., .122, n, dtype="f")
        roll[:1020] = 0.
        co, si = np.cos(roll[:, None]), np.sin(roll[:, None])
        geom[..., :2] = center + motion[:, None, 1:] + motion[:, None, :1] * camera._rotate(
            xy[..., :2]-center, co, si)
        world[..., :2] = camera._rotate(source[..., :2], co, si)
        original = geom.copy()
        corrected = camera.rectify(geom, motion, 800, 640, roll=roll, world=world)
        np.testing.assert_array_equal(geom, original)
        np.testing.assert_array_equal(geom[..., 2], corrected[..., 2])
        np.testing.assert_allclose(corrected, xy, atol=1e-4)
        np.testing.assert_allclose(world, source, atol=2.e-7)


MODEL = Path(__file__).resolve().parents[1]/"models/v4_0/shape/gnm_body.npz"


@unittest.skipUnless(body_stage.MOVIE.is_file() and MODEL.is_file(), "Optional body assets unavailable")
class CameraVideo(unittest.TestCase):
    def test_blank_studio_backdrop_obeys_stabilization_and_calibration(self):
        from tools import body_portrait_validate as phone
        from gnmstudio.body_motion import Motion
        model = rig.GNM.from_custom_file(str(MODEL))
        base = body.Pose.neutral(model)
        with TemporaryDirectory() as folder:
            src = Path(folder)/"纯色推镜.mp4"
            phone.clip(src, "plainzoom")
            motion = rig.body_capture.analyze(src, model, base)
            self.assertTrue(motion.stance_zoom.all())
            self.assertTrue(motion.locked.all())
            self.assertLess(np.percentile(abs(motion.translation[:, 2]), 95), .04)
            self.assertAlmostEqual(float(motion.camera_motion[-1, 0]), 1.16, delta=.025)
            clip = Motion.load(motion.segment(5, 68).save(Path(folder)/"节选.npz"))
            self.assertTrue(clip.stance_zoom.all())
            np.testing.assert_array_equal(clip.camera_motion, motion.camera_motion[5:69])
            for option in (dict(stabilize=False), dict(focal_px=960.)):
                free = rig.body_capture.analyze(src, model, base, **option)
                self.assertIsNone(free.stance_zoom)
                self.assertIsNone(free.camera_motion)
                self.assertGreater(float(free.translation[-1, 2]), .20)
                np.testing.assert_array_equal(free.points, motion.points)

    def test_portrait_occluded_shins_and_forearm(self):
        from tools import body_portrait_validate as phone
        model = rig.GNM.from_custom_file(str(MODEL))
        base = body.Pose.neutral(model)
        with TemporaryDirectory() as folder:
            src = Path(folder)/"竖版变焦.mp4"
            phone.clip(src, "zoom")
            for part, edge, first, end in (("bottom", 625, 14, 39), ("bottom", 720, 20, 31),
                                            ("arm", 425, 40, 53)):
                with self.subTest(part=part, edge=edge):
                    path = src.with_name(str(edge)+".mp4")
                    phone.obstruct(src, path, part, edge, first, end)
                    motion = rig.body_capture.analyze(path, model, base)
                    self.assertIsNotNone(motion.camera_motion)
                    self.assertAlmostEqual(float(motion.camera_motion[-1, 0]), 1.16, delta=.008)
                    self.assertLess(np.percentile(abs(motion.translation[:, 2]), 95), .04)
                    group = [13, 15] if part == "arm" else [27, 28]
                    repaired = motion.joint_source[first:end, group]
                    self.assertLessEqual(np.sum(repaired == 0), 2)
                    self.assertTrue(np.all(motion.joint_source[end+2, group] == 0))

    def test_observed_retreat_hidden_by_real_video_zoom(self):
        model = rig.GNM.from_custom_file(str(MODEL))
        with TemporaryDirectory() as d:
            row, estimates = rig.measure(model, body.Pose.neutral(model), Path(d)/"推镜.mp4", "retreat_zoom")
        self.assertEqual(rig.verify({"retreat_zoom": row}), {"retreat_zoom": True})
        self.assertLess(row["before"]["z_range_cm"], 12.)
        self.assertLess(float(np.corrcoef(estimates, np.arange(72))[0, 1]), -.94)
