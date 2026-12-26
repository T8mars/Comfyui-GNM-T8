"""Local tests and a repeatable real-frame JAX accuracy/timing report.

From the project root in the fit-enabled Python environment:
    python -B -m unittest discover -s tests -p test_fitter.py -v

The measured test uses work/test.npz and models/v4_0/shape/gnm_head.npz if
present. Override GNM_TEST_TAKE and GNM_TEST_HEAD for other local test files.
It reports reprojection against the same GLR observations used in fitting,
not an independent measurement of the subject's true 3D shape.
"""
from copy import deepcopy
from importlib.util import find_spec
import json
import os
from pathlib import Path
from time import perf_counter
import unittest

import numpy as np

from gnmstudio.fitter import _segments, _schedule, refine
from gnmstudio.takes import blank, initialize, load_take


ROOT = Path(__file__).resolve().parents[1]
TAKE = Path(os.environ.get("GNM_TEST_TAKE", ROOT / "work" / "test.npz"))
HEAD = Path(os.environ.get("GNM_TEST_HEAD", ROOT / "models" / "v4_0" / "shape" / "gnm_head.npz"))
HAS_FIT = find_spec("jax") is not None and find_spec("optax") is not None


def _track(count=9):
    t = initialize(blank(count, 400, 600, mode="video"), np.eye(3))
    t.valid[:] = True
    t.points[:] = np.arange(729*2).reshape(729, 2) % [300, 500]
    t.sigmas[:] = 1.0
    return t


def _error(head, take):
    ids = np.array(take.meta["landmark_indices"])
    v = head(take.identity, take.expression, take.rotations, take.translation)[:, ids]
    p = v @ take.K.transpose(0, 2, 1)
    delta = p[..., :2] / p[..., 2:] - take.points
    distance = np.linalg.norm(delta, axis=-1)
    return dict(median_px=float(np.median(distance)), mean_px=float(distance.mean()),
                p95_px=float(np.percentile(distance, 95)))


class FitterTests(unittest.TestCase):
    @unittest.skipUnless(HAS_FIT and TAKE.is_file() and HEAD.is_file() and
                         os.environ.get("GNM_TEST_JIT") == "1",
                         "set GNM_TEST_JIT=1 to check session reuse with real observations")
    def test_reuses_compiled_steps_but_never_observations(self):
        from gnmstudio.api import Engine
        full = load_take(TAKE)
        if len(full) < 3:
            self.skipTest("requires at least three frames, e.g. First-Take/original.npz")
        engine = Engine(HEAD.parents[2])
        self.addCleanup(engine.close)
        a, b = full.slice(0, 1), full.slice(2, 3)
        a.mode = b.mode = "batch"
        fitted_a = engine.refine(a)
        session = engine._fit_session
        fitted_b = engine.refine(b)
        self.assertGreater(session.hits, 0)
        self.assertLessEqual(len(session.steps), 4)
        reference = refine(engine._get("head"), b)
        self.assertFalse(np.array_equal(fitted_a.expression, fitted_b.expression))
        for field in ("identity", "expression", "rotations", "translation", "K"):
            np.testing.assert_allclose(getattr(fitted_b, field), getattr(reference, field),
                                       atol=1e-5, rtol=1e-6)
        def cancel(i, n, status):
            if i > 0:
                raise InterruptedError("stop")
        self.assertRaises(InterruptedError, engine.refine, b, 250, cancel)
        self.assertFalse(session.steps)
        self.assertIsNone(session.model)
        self.assertIsNone(engine._fit_session)
        self.assertNotIn("head", engine._models)

    def test_shots_gaps_and_interpolated_frames(self):
        t = _track()
        t.shots[2:] = 1
        t.valid[4] = False
        t.interpolated[6] = True
        t.points[7] = 0
        self.assertEqual([ids.tolist() for ids in _segments(t)], [[0, 1], [2, 3], [5], [8]])
        t.mode = "multi"
        self.assertEqual([ids.tolist() for ids in _segments(t)], [[0, 1, 2, 3, 5, 8]])
        t = _track(33)
        t.mode = "batch"
        self.assertEqual([len(group) for group in _segments(t)], [16, 16, 1])

    def test_reject_empty_and_cancel_without_loading_models(self):
        t = _track(1)
        self.assertRaises(ValueError, refine, None, t, steps=0)
        self.assertRaisesRegex(ValueError, "729", refine, None, t)
        t.sigmas[:] = 0
        self.assertRaisesRegex(ValueError, "GLR", refine, None, t)
        t.sigmas[:] = 1
        t.meta["landmark_indices"] = list(range(729))
        snapshot = deepcopy(t)

        def cancel(*args):
            raise InterruptedError("cancel")

        head = type("Head", (), {"num_vertices": 729})()
        self.assertRaises(InterruptedError, refine, head, t, progress=cancel)
        np.testing.assert_array_equal(snapshot.identity, t.identity)
        self.assertEqual(snapshot.meta, t.meta)

    @unittest.skipUnless(HAS_FIT, "Optional JAX / Optax dependencies unavailable")
    def test_stage_lengths_overlap_and_short_windows(self):
        for mode, count, expected in (("batch", 1, [250]), ("batch", 3, [25, 225]),
                                      ("multi", 4, [250]), ("video", 2, [250, 250]),
                                      ("video", 65, [250, 250]), ("video", 66, [250, 500]),
                                      ("video", 449, [250, 1750]), ("video", 450, [250, 2000])):
            with self.subTest(mode=mode, count=count):
                _, stages = _schedule(mode, count, 250)
                self.assertEqual([s.sampler.setup(count).resolve_num_steps(s.num_steps)
                                  for s in stages], expected)
                if mode == "video":
                    self.assertEqual(stages[-1].sampler.chunk_size, min(65, count))
                    self.assertTrue(stages[-1].sampler.freeze_overlap)
                    self.assertFalse(stages[-1].overrides["gnm.identity.optimize"])

    @unittest.skipUnless(HAS_FIT and TAKE.is_file() and HEAD.is_file(),
                         "Real-frame benchmark requires JAX and local Head / Take files")
    def test_measured_single_frame(self):
        from gnmstudio._google.shape import gnm_numpy
        head = gnm_numpy.GNM.from_custom_file(str(HEAD))
        take = load_take(TAKE)
        idx = int(np.flatnonzero(take.valid)[0])
        take = take.slice(idx, idx + 1)
        original = deepcopy(take)
        before = _error(head, take)
        events = []
        start = perf_counter()
        fit = refine(head, take, 250, lambda done, total, msg: events.append((done, total, msg)))
        elapsed = perf_counter() - start
        after = _error(head, fit)
        report = fit.meta["refinement"]
        print(json.dumps(dict(width=take.width, height=take.height, landmarks=729,
                              elapsed_seconds=elapsed, backend=report["backend"],
                              steps=report["executed_steps"], before=before, after=after)))
        self.assertEqual(report["executed_steps"], 250)
        self.assertEqual(events[-1][:2], (250, 250))
        self.assertTrue(all(a[0] <= b[0] for a, b in zip(events, events[1:])))
        self.assertLess(after["median_px"], before["median_px"])
        for field in ("identity", "expression", "rotations", "translation", "K"):
            np.testing.assert_array_equal(getattr(take, field), getattr(original, field))
            self.assertTrue(np.isfinite(getattr(fit, field)).all())


if __name__ == "__main__":
    unittest.main()
