"""Numerical contracts of the optional v4 video solver."""
import os
from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

from gnmstudio import api,fit_video


ROOT=Path(__file__).resolve().parents[1]
MODELS=Path(os.environ.get('GNM_TEST_MODELS',ROOT/'models'))
TAKE=Path(os.environ.get('GNM_TEST_TAKE',ROOT/'examples/First-Take/original.npz'))
READY=TAKE.is_file() and (MODELS/'v4_0/shape/gnm_head.npz').is_file()
JIT=os.environ.get('GNM_TEST_JIT')=='1' and all(find_spec(x) for x in ('jax','optax'))


@unittest.skipUnless(READY,'local verified head and video parameters required')
class TestVideoFitting(unittest.TestCase):
    def setUp(self):
        self.engine=api.Engine(MODELS)
        self.addCleanup(self.engine.close)
        self.t=api.load_take(TAKE)

    def test_velocity_acceleration_match_all_vertices_and_gradients(self):
        head=self.engine._get('head')
        factor=fit_video.temporal_factor(head).astype('d')
        basis=head.expression_basis.reshape(383,-1).astype('d')
        rng=np.random.default_rng(771)
        x=rng.standard_normal((8,383))
        for order in (1,2):
            d=np.diff(x,n=order,axis=0)[[0,1,4,5]]
            def energy_grad(mat):
                values=d@mat
                return np.mean(values**2,axis=1),2*(values@mat.T)/mat.shape[1]
            for a,b in zip(energy_grad(basis),energy_grad(factor)):
                np.testing.assert_allclose(a,b,rtol=2e-5,atol=1e-12)

    @unittest.skipUnless(JIT,'set GNM_TEST_JIT=1 and install optional refinement dependencies')
    def test_loss_terms_and_autodiff(self):
        from tools.benchmark_fit_terms import compare
        if len(self.t)<100 or self.t.shots[0]!=self.t.shots[99]:
            self.skipTest('requires the default shared video fixture')
        report=compare(self.engine,self.t)
        self.assertEqual(report['reduced'],2466)
        self.assertLess(report['projected_landmarks']['max_abs'],.001)
        self.assertLess(report['total_loss']['relative_l2'],1.e-4)
        for k,term in report['terms'].items():
            with self.subTest(loss=k):
                self.assertLess(term['abs_delta'],max(1.e-5,abs(term['full'])*1.e-4))
        for k,metric in report['gradient'].items():
            with self.subTest(derivative=k):
                self.assertLess(metric['relative_l2'],5.e-4)

    @unittest.skipUnless(JIT,'set GNM_TEST_JIT=1 and install optional refinement dependencies')
    def test_mixed_fallback_cancel_and_fresh_data(self):
        if len(self.t)<6:
            self.skipTest('requires video with six valid frames')
        e=self.engine
        t=self.t.slice(0,4)
        t.shots[3]=t.shots[2]+1
        out=e.refine(t,250,fast_video=True)
        detail=out.meta['refinement']
        self.assertEqual(detail['executed_steps'],750)
        self.assertEqual([r['solver'] for r in detail['segments']],['compact_video','full'])
        self.assertTrue(detail['fast_video'])
        self.assertNotIn('refinement',t.meta)
        session=e._fit_session
        self.assertIsNotNone(session.model)
        self.assertIsNotNone(session.compact)
        another=self.t.slice(3,6)
        changed=e.refine(another,250,fast_video=True)
        self.assertGreaterEqual(session.hits,2)
        standard=e.refine(another,250)
        self.assertFalse(standard.meta['refinement']['fast_video'])
        self.assertFalse(np.array_equal(out.expression[:3],changed.expression))
        for i in range(3):
            grid=[e.mesh(x,i)[0] for x in (standard,changed)]
            self.assertLess(np.max(np.linalg.norm(grid[0]-grid[1],axis=1)),.0005)
        def cancel(i,n,message):
            if i>0:
                raise InterruptedError('cancelled')
        self.assertRaises(InterruptedError,e.refine,another,250,cancel,fast_video=True)
        self.assertFalse(session.steps)
        self.assertIsNone(session.compact)
        self.assertIsNone(session.model)
        self.assertIsNone(e._fit_session)
        self.assertNotIn('head',e._models)
