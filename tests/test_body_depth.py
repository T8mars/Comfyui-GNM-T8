"""Offline depth, partial tracking and manual marker regression tests."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from desktop import body_capture
from desktop.body_stage import MOVIE
from gnmstudio import body, body_ik, body_recovery
from gnmstudio.body_motion import Motion
from tools.body_depth_validate import forward_case, measure
from tools.body_focal_validate import fixture


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/v4_0/shape/gnm_body.npz"
ASSETS = MOVIE.is_file() and all((body_capture.BUNDLED / f).is_file() for f in body_capture.MODELS)


def sample():
    t = np.array([.5, .54, .65, .75, 1., 1.2, 1.3, 1.5, 2.], dtype="<f8")
    shots = np.array([0, 0, 0, 0, 1, 2, 2, 2, 2], dtype="<i4")
    n = len(t)
    position = np.zeros((n, 3), "f")
    position[:, 2] = np.linspace(0, .12, n)
    return Motion(np.zeros((n, 64, 3), "f"), np.zeros(352, "f"), np.zeros(383, "f"),
                  position, t, shots, np.ones(n, bool), np.zeros(n, bool), np.zeros(n, bool),
                  np.zeros(n, bool), np.ones(n, "f"), np.zeros((n, 33, 3), "f"),
                  800, 600, 10, 2, 24., 1/24).validate()


class DepthFileTests(unittest.TestCase):
    def test_pins_vfr_cuts_and_cropped_endpoints(self):
        m = sample()
        base = m.translation[:, 2].copy()
        m.set_depth_keys({2: .3, 4: -.6, 5: .8, 8: 0.})
        np.testing.assert_allclose(m.translation[:, 2]-base,
                                   [0., .08, .3, 0., -.6, .8, .7, .5, 0.], atol=1.e-6)
        clip = m.segment(1, 6)
        np.testing.assert_array_equal(clip.translation, m.translation[1:7])
        self.assertAlmostEqual(clip.depth_keys[0], .08)
        self.assertAlmostEqual(clip.depth_keys[5], .7)
        clip.set_depth_keys({})
        np.testing.assert_array_equal(clip.translation[:, 2], base[1:7])
        self.assertAlmostEqual(m.translation[2, 2], base[2]+.3)
        m.set_depth_keys({2: .3})
        self.assertAlmostEqual(m.translation[2, 2], base[2]+.3)
        np.testing.assert_array_equal(m.translation[4:, 2], base[4:])
        m.set_depth_keys({})
        np.testing.assert_array_equal(m.translation[:, 2], base)

    def test_invalid_pins_leave_prior_edit_unchanged(self):
        m = sample()
        m.set_depth_keys({0: -.5, 2: .33})
        previous = m.translation.copy()
        for bad in ({-1: 0.}, {9: 0.}, {"1": 0.}, {False: .1}, {1: True}, {1: 100.1},
                    {1: -.1, 2: -np.inf}, {1: float("nan")}, {1: "x"}, [0., .2]):
            with self.subTest(keys=bad):
                with self.assertRaises(ValueError):
                    m.set_depth_keys(bad)
                np.testing.assert_array_equal(m.translation, previous)
                self.assertEqual(m.depth_keys, {0: -.5, 2: .33})

    def test_legacy_optional_roundtrip_and_sparse_zero_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"全身.npz"
            legacy = Motion.load(sample().save(path))
            self.assertEqual(legacy.meta, {})
            self.assertIsNone(legacy.depth_base)
            self.assertIsNone(legacy.joint_source)
            legacy.set_depth_keys({0: .2, 1: 0.})
            legacy.meta = dict(depth_mode="auto", focal_px=None, effective_focal_px=800.,
                               source_content_sha256="09"*32)
            legacy.joint_source = np.arange(len(legacy)*33, dtype=np.uint8).reshape(-1, 33) % 4
            legacy.depth_confidence = np.linspace(0., 1., len(legacy), dtype="f")
            again = Motion.load(legacy.save(path))
            self.assertEqual(again.meta, legacy.meta)
            self.assertEqual(again.depth_keys, legacy.depth_keys)
            for name in ("joint_source", "depth_base", "depth_confidence", "translation"):
                np.testing.assert_array_equal(getattr(again, name), getattr(legacy, name))

    def test_reject_tampered_depth_and_untrusted_fields(self):
        m = sample()
        m.meta = dict(depth_mode="fixed", focal_px=700., effective_focal_px=700.)
        m.set_depth_keys({1: .2})
        n = len(m)
        with tempfile.TemporaryDirectory() as temp:
            file = m.save(Path(temp)/"take.npz")
            with np.load(file, allow_pickle=False) as archive:
                original = dict(archive)
            for name, bad in (("depth_base", np.zeros(n, "f")),
                              ("depth_keys", np.full((n, 2), np.nan)),
                              ("depth_keys", np.full((n, 2), .5)),
                              ("depth_keys", np.array([[0., 1.]]*n)),
                              ("depth_settings", np.array([2., 700., 700.])),
                              ("depth_settings", np.array([1., 700., 710.])),
                              ("depth_settings", np.array([0., np.nan, 700.])),
                              ("source_content_sha256", np.zeros(33, np.uint8)),
                              ("joint_source", np.full((n, 33), 4, np.uint8)),
                              ("depth_confidence", np.full(n, 1.01, "f"))):
                with self.subTest(name=name):
                    np.savez(file, **{**original, name: bad})
                    with self.assertRaises(ValueError):
                        Motion.load(file)
            for bad in ("g"*64, "A"*64, b"00", "a"):
                m.meta["source_content_sha256"] = bad
                with self.assertRaises(ValueError):
                    m.validate()

    def test_reject_inconsistent_in_place_assumptions(self):
        m = sample()
        m.meta = dict(depth_mode="auto", focal_px=None, effective_focal_px=800.)
        m.stance_zoom = np.ones(len(m), bool)
        with self.assertRaises(ValueError):
            m.validate()
        m.camera_motion = np.tile(np.array([1., 0., 0.], "f"), (len(m), 1))
        m.validate()
        m.stance_zoom[1] = False
        with self.assertRaises(ValueError):
            m.validate()
        m.stance_zoom[:] = True
        m.camera_motion[1, 1] = 1.
        with self.assertRaises(ValueError):
            m.validate()
        m.camera_motion[1, 1] = 0.
        m.meta["focal_px"] = 800.
        with self.assertRaises(ValueError):
            m.validate()

    def test_camera_motion_is_optional_bounded_and_cropped_without_rebasing(self):
        m = sample()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"camera.npz"
            self.assertIsNone(Motion.load(m.save(path)).camera_motion)
            transform = np.tile(np.array([1., 0., 0.], "f"), (len(m), 1))
            transform[1] = [.25, -3200., 3200.]
            transform[2] = [4., 3200., -3200.]
            m.camera_roll = np.linspace(-np.pi, np.pi, len(m), dtype="f")
            with self.assertRaises(ValueError):
                m.validate()
            m.camera_motion = transform
            m.set_depth_keys({2: .1})
            loaded = Motion.load(m.save(path))
            np.testing.assert_array_equal(loaded.camera_motion, transform)
            np.testing.assert_array_equal(loaded.camera_roll, m.camera_roll)
            clip = loaded.segment(1, 5)
            np.testing.assert_array_equal(clip.camera_motion, transform[1:6])
            np.testing.assert_array_equal(clip.camera_roll, m.camera_roll[1:6])
            np.testing.assert_array_equal(Motion.load(clip.save(path)).camera_motion, transform[1:6])
            with np.load(path, allow_pickle=False) as z:
                content = dict(z)
            for bad in ([.24, 0, 0], [4.01, 0, 0], [1, np.inf, 0], [1, -3201, 0], [1, 0, 3201]):
                invalid = np.tile(np.array(bad, "f"), (len(clip), 1))
                np.savez(path, **{**content, "camera_motion": invalid})
                with self.assertRaises(ValueError):
                    Motion.load(path)
            for bad in (transform.astype(float), transform[:, :2], transform[:-1]):
                m.camera_motion = bad
                with self.assertRaises(ValueError):
                    m.validate()
            m.camera_motion = transform
            for bad in (3.15, -3.15, np.nan):
                m.camera_roll[0] = bad
                with self.assertRaises(ValueError):
                    m.validate()

    def test_auxiliary_heatmap_and_silhouette_need_corroboration(self):
        # A lone weak elbow or limb crossing an image edge is not decisive.
        seg = np.full((256, 256), 20., "f")
        heat = np.full((64, 64, 39), 2., "f")
        xyv = np.full((39, 5), 128., "f")
        outputs = {65536: seg, 159744: heat}
        conf = np.full(33, .8, "f")
        heat[:, :, 13] = -.5
        flags = body_capture._landmark_support(outputs, xyv, conf)
        self.assertTrue(flags.all())
        heat[:, :, 15] = 0.
        flags = body_capture._landmark_support(outputs, xyv, conf)
        self.assertFalse(flags[[13, 15, 17, 19, 21]].any())
        self.assertTrue(flags[[14, 16, 18, 20, 22]].all())
        conf[[13, 15]] = .99
        self.assertTrue(body_capture._landmark_support(outputs, xyv, conf).all())
        seg[:] = -60
        heat[:, :, 25] = .1
        flags = body_capture._landmark_support(outputs, xyv, conf)
        self.assertFalse(flags[25])
        self.assertTrue(flags[27])

    def test_estimated_focal_length_requires_matching_mode_and_shot(self):
        m = sample()
        m.meta = dict(depth_mode="auto", focal_px=None, effective_focal_px=800.)
        m.focal_estimate = np.array([600.]*4+[0.]+[950.]*4, "f")
        m.validate()
        for bad in (610., -3., np.inf, 800000.):
            m.focal_estimate[1] = bad
            with self.assertRaises(ValueError):
                m.validate()
        m.focal_estimate[1] = 600.
        m.meta["focal_px"] = 800.
        with self.assertRaises(ValueError):
            m.validate()

    def test_offline_occlusion_cannot_bridge_a_cut_or_fast_measured_swing(self):
        n = 12
        points = np.ones((n, 33, 3), "f")
        points[:, [11, 12, 23, 24], :2] = [[140, 100], [60, 100], [120, 200], [80, 200]]
        points[:, [13, 15], :2] = [[190, 110], [195, 55]]
        points[3:8, [13, 15], :2] = [[110, 130], [70, 120]]
        original = points.copy()
        signals = np.full((n, 6), 1.4, "f")
        signals[3:8, [0, 2]] = -.15
        times = np.arange(n)/24.
        def run(cut=False):
            support = np.ones((n, 33), bool)
            shots = (np.arange(n) >= (6 if cut else n)).astype(int)
            body_capture._motion_support(points, signals, times, shots, support)
            return support
        result = run()
        self.assertFalse(result[3:8, 13:23:2].any())
        self.assertTrue(result[:, 14:23:2].all())
        self.assertTrue(run(True).all())
        signals[5, 0] = 1.5
        self.assertTrue(run().all())
        signals[5, 0] = np.nan
        self.assertTrue(run().all())
        np.testing.assert_array_equal(points, original)

    def test_occluded_parent_must_collapse_on_both_axes_and_return(self):
        n = 18
        points = np.ones((n, 33, 3), "f")
        points[:, [11, 12, 23, 24], :2] = [[140, 100], [60, 100], [120, 200], [80, 200]]
        points[:, [13, 15], :2] = [[190, 110], [195, 55]]
        points[4:12, [13, 15], :2] = [[50, 120], [15, 115]]
        points[4:12, [11, 12], :2] = [[104, 100], [96, 100]]
        heat = np.full((n, 6), 1.3, "f")
        heat[4:12, [0, 2]] = -.5
        def run():
            support = np.ones((n, 33), bool)
            body_capture._motion_support(points, heat, np.arange(n)/24., np.zeros(n, int), support)
            return support
        self.assertTrue(run()[:, [11, 23]].all())  # stable hips
        points[4:12, [23, 24], :2] = [[97, 200], [103, 200]]
        fixed = run()
        self.assertFalse(fixed[4:12, [11, 13, 15, 23]].any())
        self.assertTrue(fixed[:, [12, 14, 16, 24]].all())
        self.assertTrue(fixed[[3, 12]].all())

    def test_sustained_bilateral_foot_loss_needs_a_good_shot_reference(self):
        n = 15
        points = np.ones((n, 33, 3), "f")
        signals = np.full((n, 6), 1., "f")
        signals[[2, 5, 6, 9, 10, 13, 14], 4:] = -.35
        points[:, 27:33, 2] = .72
        points[[0, 1], 27:33, 2] = .95
        points[:, 25, 2] = .7
        times = np.arange(n)/30.
        times[10:] += .5
        shots = (np.arange(n) >= 12).astype(int)
        support = np.ones((n, 33), bool)
        body_capture._motion_support(points, signals, times, shots, support)
        self.assertFalse(support[5:7, 27:].any())
        self.assertFalse(support[5:7, 25].any())
        self.assertTrue(support[:, 26].all())
        self.assertTrue(support[np.r_[0:5, 7:n]].all())

    def test_weak_foot_evidence_at_five_hz_is_independent_of_timestamp_roundoff(self):
        times = np.arange(30, dtype=float) / 5.
        i = int(np.flatnonzero(np.diff(times) > .20)[-2])
        points = np.ones((len(times), 33, 3), "f")
        signals = np.ones((len(times), 6), "f")
        shots = np.zeros(len(times), int)
        points[i:i+2, 27:, 2] = .70
        signals[i:i+2, 4:] = -.25
        for wait in [0., .001]:
            clock = times.copy()
            clock[i+1:] += wait
            support = np.ones((len(times), 33), bool)
            body_capture._motion_support(points, signals, clock, shots, support)
            self.assertEqual(support[i:i+2, 27:].sum(), 0 if wait == 0. else 12)
            self.assertTrue(support[:i].all() and support[i+2:].all())

    def test_low_rate_two_missing_samples_use_actual_time_only_on_a_continuous_track(self):
        t = np.array([0., .2, .39, .61, .8, 1.])
        mask = np.array([1, 1, 0, 0, 1, 1], bool)
        m, a, b, ratio = body_recovery._plan(mask, t, 5., np.zeros(len(t)))
        np.testing.assert_allclose(ratio, (t[m]-t[a])/(t[b]-t[a]))
        missing = body_recovery._plan(mask, t, 5., np.cumsum(~mask))
        self.assertEqual(missing[-1][0], 0.)
        t[2] = .24
        hole = body_recovery._plan(mask, t, 5., np.zeros(len(t)))
        self.assertEqual(hole[-1][0], 0.)
        for edge in (0, -1):
            mask.fill(False)
            mask[edge] = True
            self.assertFalse(body_recovery._plan(mask, t, 5., np.zeros(len(t)))[-1].any())

    def test_weak_arm_pull_needs_both_sides_and_cannot_replace_a_measured_gesture(self):
        n = 10
        times = np.arange(n)/5.
        local = np.zeros((n, 2, 2))
        local[3:5, :, 0] = -.23
        confidence = np.full((n, 2), .92)
        confidence[3:5] = .65
        heat = np.full((n, 2), 1.4)
        heat[3:5] = .3
        adjacent = np.ones(n-1, bool)

        def check():
            return body_capture._brief_arm_loss(local, heat, confidence, np.ones(n, bool), times, adjacent)

        np.testing.assert_array_equal(np.flatnonzero(check()), [3, 4])
        adjacent[3] = False
        self.assertFalse(check().any())
        adjacent[3] = True
        confidence[3:5] = .95
        self.assertFalse(check().any())
        confidence[3:5] = .65
        heat[4, 0] = 1.
        self.assertFalse(check().any())
        heat[4, 0] = .3
        local[3:5, 0, 0] = .23
        self.assertFalse(check().any())
        local[3:5, 0, 0] = -.23
        local[5, 1, 0] = -.5
        self.assertFalse(check().any())

    def test_shin_and_torso_must_correlate_for_marginal_depth(self):
        traces = np.zeros((60, 12))
        traces[:, :2] = np.linspace(.1, -.1, 60)[:, None]
        traces[:, 6:8] = traces[:, :2]
        traces[:, 2:4] = traces[:, :2]
        valid = np.ones(60, bool)
        self.assertTrue(body_recovery._coherent_motion(traces, valid))
        # In a squat, both vertical segments can shrink as body width
        # increases. This does not prove motion towards the camera.
        traces[:, 2:4] *= -1
        self.assertFalse(body_recovery._coherent_motion(traces, valid))
        traces[:, 2:4] *= -1
        traces[:, 6:8] *= -1
        self.assertFalse(body_recovery._coherent_motion(traces, valid))
        traces[:, 6:8] = np.nan
        self.assertFalse(body_recovery._coherent_motion(traces, valid))

    def test_arm_relocation_needs_a_jump_and_two_weak_peaks(self):
        p = np.zeros((33, 2), "f")
        p[[11, 12, 23, 24]] = [[140, 100], [60, 100], [120, 200], [80, 200]]
        p[[13, 15]] = [[190, 110], [195, 55]]
        d = SimpleNamespace(points=p, support=np.ones(33, bool), confidence=np.full(33, .97, "f"),
                            score=.995, heat=np.full(33, 1.5, "f"))
        anchors = [None, None]
        body_capture._check_arm_jumps(d, anchors)
        initial = anchors[0].copy()
        # An abrupt 90-degree camera roll, translation and scale preserve
        # torso-relative arm positions, even with locally weak peaks.
        d.heat[[13, 15]] = [.15, .5]
        d.points = (p @ np.array([[0., -1.3], [1.3, 0.]])) + [60., 400.]
        body_capture._check_arm_jumps(d, anchors)
        self.assertTrue(d.support.all())
        np.testing.assert_allclose(anchors[0], initial, atol=1.e-5)
        d.points = p.copy()
        d.points[[13, 15]] = [[110, 130], [70, 120]]
        body_capture._check_arm_jumps(d, anchors)
        self.assertFalse(d.support[[13, 15]].any())
        self.assertTrue(d.support[[14, 16]].all())
        d.support[:] = True
        d.heat[13] = 1.6
        body_capture._check_arm_jumps(d, anchors)
        self.assertTrue(d.support.all())
        self.assertGreater(np.linalg.norm(anchors[0]-initial), .9)

    def test_independent_projection_rejects_ambiguous_or_biased_camera(self):
        good = body_recovery.estimate_focal(*fixture(961., 913))
        self.assertLess(abs(good/961.-1.), .05)
        for variant in ("long_loss", "static_pose", "planar", "zoom", "lens_cut", "bad_arm",
                        "severe_noise", "principal_offset", "axis_bias", "z_bias", "z_drift"):
            with self.subTest(variant=variant):
                self.assertEqual(body_recovery.estimate_focal(*fixture(961., 913, variant)), 0.)
        self.assertEqual(body_recovery.estimate_focal(*fixture(961., 913, count=30)), 0.)


@unittest.skipUnless(MODEL.is_file(), "Optional Body model unavailable")
class DepthRigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gnmstudio._google.shape.gnm_numpy import GNM
        cls.model = GNM.from_custom_file(str(MODEL))
        cls.base = body.Pose.neutral(cls.model)

    def case(self, **kwargs):
        return forward_case(self.model, self.base, **kwargs)

    def solve(self, d, **kwargs):
        return body_ik.solve(self.model, self.base, **d, stabilize=False, **kwargs)

    def test_small_depth_requires_lateral_and_vertical_evidence(self):
        data, _, _, _ = self.case(mode="stand", noise=False, count=96, fps=24., vfr=True)
        t = data["times"]
        z = .03*np.sin(2*np.pi*t/t[-1])
        center = np.array([450., 650.])
        raw = data["points"][:, :, :2].copy()
        scale = (3.45/(3.45-z))[:, None, None]
        data["points"][:, :, :2] = center + (raw-center)*scale
        motion = self.solve(data, focal_px=1200.)
        self.assertGreater(np.min(motion.depth_confidence), .3)
        self.assertLess(np.max(motion.depth_confidence), .7)
        np.testing.assert_allclose(motion.translation[:, 2], z, atol=.004)
        self.assertFalse(self.solve(data, depth_mode="fixed").translation[:, 2].any())
        # A bounding box stretched only in height can never prove motion.
        data["points"][:, :, 0] = raw[:, :, 0]
        self.assertFalse(self.solve(data).depth_confidence.any())
        data["points"][:, :, :2] = center + (raw-center)*scale
        data["points"][:10, 27:29, 2] = .3
        self.assertFalse(self.solve(data).depth_confidence.any())

    def test_small_measured_slide_releases_stance_but_a_squat_does_not(self):
        data, _, _, _ = self.case(mode="stand", noise=True, seed=484, count=96, fps=24.)
        p = data["points"]
        raw = p.copy()
        phase = 2.*np.pi*data["times"]/data["times"][-1]
        mask = np.ones((len(p), 33), bool)
        mask[20:26, 25:] = False
        for axis in (0, 1):
            p[:] = raw
            p[:, :, axis] += (1200.*.015/3.45*np.sin(phase))[:, None]
            m = body_ik.solve(self.model, self.base, **data, support=mask)
            self.assertFalse(m.locked.any())
            self.assertGreater(np.ptp(m.translation[:, axis]), .016)
        p[:] = raw
        p[:, 23:25, 1] += (35.*np.sin(phase))[:, None]
        m = body_ik.solve(self.model, self.base, **data, support=mask)
        self.assertTrue(m.locked.all())

    def test_calibrated_root_sign_and_fixed_mode(self):
        d, gt, root, lost = self.case(noise=False)
        t = self.solve(d, focal_px=1200.)
        error = np.abs(t.translation[:, 2]-root[:, 2])
        self.assertLess(np.quantile(error, .95), .01)
        self.assertGreater(np.mean(t.depth_confidence), .8)
        self.assertEqual(t.meta["effective_focal_px"], 1200.)
        self.assertIsNone(t.focal_estimate)
        fixed = self.solve(d, depth_mode="fixed")
        self.assertEqual(fixed.meta["effective_focal_px"], d["height"])
        self.assertFalse(fixed.depth_confidence.any())
        self.assertFalse(fixed.translation[:, 2].any())
        self.assertIsNone(fixed.focal_estimate)
        np.testing.assert_array_equal(t.depth_base, t.translation[:, 2])

    def test_focal_fit_isolated_per_lens_and_saved_with_mixed_fallback(self):
        d, _, _, _ = self.case(focal=800., vfr=True, seed=19)
        other, _, _, _ = self.case(focal=1600., vfr=True, seed=997)
        still, _, _, _ = self.case(mode="stand", noise=False)
        for key in ("times", "points", "world", "confidence"):
            if key == "times":
                d[key] = np.r_[d[key], 7.+still[key], 14.+other[key]]
            else:
                d[key] = np.concatenate((d[key], still[key], other[key]))
        d["shots"] = np.repeat(np.arange(3, dtype="i"), 180)
        t = self.solve(d)
        self.assertIsNotNone(t.focal_estimate)
        self.assertLess(abs(t.focal_estimate[0]/800.-1.), .05)
        self.assertLess(abs(t.focal_estimate[-1]/1600.-1.), .05)
        self.assertFalse(t.focal_estimate[180:360].any())
        self.assertFalse(t.translation[[0, 180, 360], 2].any())
        with tempfile.TemporaryDirectory() as tmp:
            restored = Motion.load(t.save(Path(tmp)/"多镜头.npz"))
            cropped = restored.segment(160, 375)
            np.testing.assert_array_equal(cropped.focal_estimate, t.focal_estimate[160:376])
        manual = self.solve(d, focal_px=950.)
        self.assertEqual(manual.meta["focal_px"], 950.)
        self.assertIsNone(manual.focal_estimate)

    def test_vfr_noise_missing_and_reentry(self):
        d, gt, root, lost = self.case(vfr=True, occlusion=True, seed=887)
        points = d["points"].copy()
        t = self.solve(d, focal_px=1200.)
        stats = measure(self.model, self.base, t, gt, root, lost)
        self.assertLess(stats["root_z_m"]["p95"], .09)
        self.assertLess(stats["missing_m"]["p95"], .08)
        self.assertLess(stats["recovery_delta_m"]["p95"], .05)
        np.testing.assert_array_equal(t.points, points)
        self.assertTrue((t.joint_source[lost] != 0).all())
        self.assertFalse((t.depth_confidence[~t.valid] > 0).any())
        self.assertFalse((t.valid & t.filled).any())
        self.assertFalse(t.locked.any())

    def test_fast_and_turn_do_not_invent_depth_or_hide_measurements(self):
        for mode in ("fast", "spin", "stand"):
            d, gt, root, lost = self.case(mode=mode)
            t = self.solve(d, focal_px=1200.)
            self.assertFalse(t.depth_confidence.any())
            self.assertFalse(t.translation[:, 2].any())
            self.assertFalse(t.joint_source.any())
            stats = measure(self.model, self.base, t, gt, root, lost)
            self.assertLess(stats["relative_m"]["p95"], .06)

    def test_both_missing_legs_compensate_pelvis_noise_only_below_hips(self):
        # A short bilateral gap can leave a high confidence but tilted
        # hip line. The two hidden feet must not inherit all that tilt.
        from unittest.mock import patch
        d, gt, root, lost = self.case(mode="stand", vfr=True, count=96, seed=887)
        lost[27:39, 25:] = True
        d["points"][lost, 2] = 0.
        disturbance = np.sin(np.linspace(0, np.pi, 14)[1:-1])
        for joint, side in ((23, 1.), (24, -1.)):
            d["world"][27:39, joint, 1] += side * .025 * disturbance
            d["world"][27:39, joint, 2] += side * .023 * disturbance
            d["points"][27:39, joint, 1] += side * 9. * disturbance
        with patch.object(body_recovery, "_bridge_hidden_legs"):
            raw = self.solve(d, focal_px=1200.)
        result = self.solve(d, focal_px=1200.)
        self.assertGreater(measure(self.model, self.base, raw, gt, root, lost)["missing_m"]["p95"], .15)
        self.assertLess(measure(self.model, self.base, result, gt, root, lost)["missing_m"]["p95"], .05)
        keep = np.ones(64, bool)
        for name in ("left_leg", "right_leg"):
            keep[self.model.joint_names.index(name)] = False
        np.testing.assert_array_equal(raw.degrees[:, keep], result.degrees[:, keep])
        np.testing.assert_array_equal(raw.degrees[~lost[:, 25]], result.degrees[~lost[:, 25]])
        for field in ("points", "joint_source", "translation", "valid", "filled", "locked", "depth_confidence"):
            np.testing.assert_array_equal(getattr(raw, field), getattr(result, field))

    def test_leg_parent_guard_respects_turn_cut_unbounded_and_visible_limb(self):
        for reason in ("one_knee", "boundary", "missing_hip", "turn", "fast", "long", "lost"):
            with self.subTest(reason=reason):
                obs = np.ones((25, 33), bool)
                valid = np.ones(25, bool)
                t = np.arange(25, dtype=float) / 24.
                obs[5:17, 25:] = False
                angles = np.zeros((25, 64, 3), np.float32)
                angles[5:17, 0, 2] = 14.
                if reason == "one_knee":
                    obs[:, 25] = True
                elif reason == "boundary":
                    obs[:5, 25:] = False
                elif reason == "missing_hip":
                    obs[4, 23] = False
                elif reason == "turn":
                    angles[17:, 0, 1] = 88.
                elif reason == "fast":
                    angles[11, 0, 1] = 80.
                elif reason == "long":
                    t *= 2.
                elif reason == "lost":
                    obs[10] = False
                    valid[10] = False
                before = angles.copy()
                body_recovery._bridge_hidden_legs(self.model, obs, angles, t, valid, 24., np.cumsum(~valid))
                np.testing.assert_array_equal(angles, before)

    def test_corrupt_torso_does_not_rotate_other_limbs_or_change_pixels(self):
        d, gt, root, lost = self.case(occlusion="torso", vfr=True, seed=302)
        before = d["points"].copy()
        t = self.solve(d, focal_px=1200.)
        result = measure(self.model, self.base, t, gt, root, lost)
        self.assertLess(result["missing_m"]["p95"], .07)
        self.assertLess(result["delta_m"]["max"], .06)
        self.assertTrue((t.joint_source[lost] > 0).all())
        np.testing.assert_array_equal(t.points, before)

    def test_complete_loss_partial_loss_scene_and_unknown_markers(self):
        d, _, _, _ = self.case(mode="fast", count=96)
        d["points"][20:48, :, 2] = 0.
        d["points"][52:59, 15, 2] = 0.
        d["points"][65:, 15, 2] = 0.
        d["shots"][65:] = 1
        d["shots"][71:] = 2
        d["confidence"][65:71] = 0.
        t = self.solve(d)
        self.assertFalse(t.valid[20:48].any())
        self.assertFalse(t.filled[20:48].any())
        self.assertTrue((t.joint_source[20:40] == 2).all())
        self.assertTrue((t.joint_source[52:59, 15] == 1).all())
        self.assertTrue((t.joint_source[65:71] == 3).all())
        self.assertTrue((t.joint_source[71:, 15] == 3).all())
        self.assertFalse(t.translation[65:71].any())
        np.testing.assert_array_equal(t.degrees[66], self.base.degrees)
        np.testing.assert_array_equal(t.degrees[30], t.degrees[19])

    def test_vfr_batch_halo_and_depth_reversal(self):
        d, _, _, _ = self.case(mode="fast", count=1036, noise=False, vfr=True)
        t0 = self.solve(d, focal_px=1200.)
        support = np.ones((1036, 33), bool)
        support[510:515, 15] = False
        d["world"][510:515, 15] += .5
        # Deliberate one-sample sign swap on the most depth-oriented arm.
        frames = np.arange(900, 1032)
        delta = d["world"][frames, 16, 2]-d["world"][frames, 14, 2]
        pos = int(frames[np.argmax(abs(delta))])
        d["world"][pos, 16, 2] = 2*d["world"][pos, 14, 2]-d["world"][pos, 16, 2]
        t = self.solve(d, support=support, focal_px=1200.)
        self.assertTrue((t.joint_source[510:515, 15] == 1).all())
        self.assertEqual(t.joint_source[pos, 16], 1)
        np.testing.assert_allclose(t.degrees[:505], t0.degrees[:505], atol=1.e-5)
        self.assertFalse(t.joint_source[515:520].any())

    def test_bad_settings_and_cancel(self):
        d, _, _, _ = self.case(count=20)
        for kwargs in (dict(depth_mode="z"), dict(focal_px=0.), dict(focal_px=float("nan")),
                       dict(focal_px=True), dict(support=np.zeros((20, 33), "f"))):
            with self.assertRaises(ValueError):
                self.solve(d, **kwargs)

        def cancel(i, n, msg):
            if "相对深度" in msg:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.solve(d, progress=cancel)

    @unittest.skipUnless(ASSETS, "Optional motion components unavailable")
    def test_decoder_full_digest_and_partial_tracking(self):
        from desktop.workflow import Media
        t = body_capture.analyze(MOVIE, self.model, self.base, first=1, last=4)
        with MOVIE.open("rb") as f:
            self.assertEqual(t.meta["source_content_sha256"], hashlib.file_digest(f, "sha256").hexdigest())
        tracker = body_capture.Tracker()
        clip = Media([MOVIE])
        try:
            accepted = 0
            for i in range(20):
                frame = clip[i].copy()
                if i >= 12:
                    frame[round(.61*len(frame)):] = frame[-1, 0]
                det, cut = tracker(frame)
                if i >= 12 and det is not None and not cut:
                    accepted += 1
                    self.assertLessEqual(int(det.support[25:29].sum()), 1)
            self.assertGreaterEqual(accepted, 6)
            self.assertIsNone(tracker(np.zeros_like(frame))[0])
        finally:
            clip.close()

    @unittest.skipUnless(ASSETS and MOVIE.with_name("Body-Occlusion.mp4").is_file(),
                         "Optional occlusion exercise unavailable")
    def test_actual_encoded_occlusion_rejects_confident_false_arm(self):
        path = MOVIE.with_name("Body-Occlusion.mp4")
        t = body_capture.analyze(path, self.model, self.base)
        self.assertTrue(t.valid.all())
        self.assertTrue((t.joint_source[12:22, 25:29] == 1).all())
        self.assertTrue((t.joint_source[48:58][:, [13, 15]] == 1).all())
        self.assertGreater(float(t.points[48:58][:, [13, 15], 2].mean()), .8)
        self.assertFalse(t.joint_source[58, [13, 15]].any())
        self.assertFalse(t.joint_source[:, [14, 16]].any())
