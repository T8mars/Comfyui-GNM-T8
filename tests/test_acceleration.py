"""Output parity and cancellation exercises. CUDA tests require GNM_TEST_CUDA=1."""
import os
import unittest
import tempfile
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
from desktop import workflow as wf
from gnmstudio import api, render, takes

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get('GNM_TEST_MODELS', ROOT/'models'))
SAMPLE = ROOT/'examples/First-Take'
CUDA = os.environ.get('GNM_TEST_CUDA') == '1'


class FastPaint(unittest.TestCase):
    @unittest.skipUnless(find_spec('numba') is not None and os.environ.get('GNM_TEST_MODELS'),
                         'set GNM_TEST_MODELS for real render session tests')
    def test_shape_session_workers_reuse_release_and_isolation(self):
        motion=api.load_take(SAMPLE/'take.npz')
        first=api.Engine(MODELS,threads=2)
        second=api.Engine(MODELS,threads=2)
        low=api.Engine(MODELS,low_memory=True)
        for engine in (first,second,low):
            self.addCleanup(engine.close)
        params=dict(index=12,width=384,height=480,backend='numba')
        expected=low.render(motion,**params)
        self.assertIsNone(low._render_pool)
        for engine in (first,second):
            for got,want in zip(engine.render(motion,**params),expected):
                np.testing.assert_array_equal(got,want)
        a,b=first._render_pool,second._render_pool
        self.assertIsNot(a,b)
        first.render(motion,mode='depth',**params)
        self.assertIs(a,first._render_pool)
        first.release('shape')
        self.assertIsNone(first._render_pool)
        with self.assertRaises(RuntimeError):
            a.submit(int)
        self.assertEqual(b.submit(int,1).result(timeout=5),1)
        second.close()
        with self.assertRaises(RuntimeError):
            b.submit(int)
        first.render(motion,mode='wire',**params)
        self.assertIsNot(first._render_pool,a)

    @unittest.skipUnless(find_spec('numba') is not None, 'optional Numba backend')
    def test_clipped_triangle_layers_masks_and_supersampling(self):
        # Includes near-plane crossings plus a triangle partly behind another.
        vertices = np.array([[-1., -1., .09], [1., -1., 2.2], [1., 1., 2.3],
                             [-1., 1., 2.1], [-.2, .3, .75]], 'f')
        faces = np.array([[0, 2, 1], [0, 3, 2], [4, 1, 3]], 'i')
        k = np.array([[20., 0., 24.], [0., 20., 20.], [0., 0., 1.]])
        for layer in render.MODES:
            for region in ('head','left_eye'):
                opts = dict(mode=layer, near=.2, flip_y=True, region=region, supersample=2,
                            groups={'left_eye':[.1, .9, .1, .6, 1.]}, feather=1, line_width=1.2)
                a,m = render.render(vertices,faces,k,48,40,backend='numpy',**opts)
                b,n = render.render(vertices,faces,k,48,40,backend='numba',**opts)
                with self.subTest(layer=layer,region=region):
                    np.testing.assert_array_equal(a,b)
                    np.testing.assert_allclose(m,n,atol=1e-7)

    def test_auto_fallback(self):
        v=np.array([[1.,1.,1.],[5.,1.,1.],[1.,5.,1.]])
        f=np.tile([[0,1,2]],(501,1))
        with patch.object(render,'_fast_paint',side_effect=ImportError()), patch.object(render,'_compiled',False):
            a=render.render(v,f,np.eye(3),6,6,'normal')
        b=render.render(v,f,np.eye(3),6,6,'normal',backend='numpy')
        np.testing.assert_array_equal(a[0],b[0])


@unittest.skipUnless(CUDA, 'set GNM_TEST_CUDA=1 on a supported Windows NVIDIA machine')
class CudaSession(unittest.TestCase):
    def setUp(self):
        self.source=wf.Media([SAMPLE/'source.mp4'])
        self.addCleanup(self.source.close)
        self.cuda=api.Engine(MODELS,device='cuda')
        self.addCleanup(self.cuda.close)

    def test_streamed_and_two_pass_video_exact(self):
        # A short cross-cut range is long enough to exercise actual pipelining.
        selected=self.source[97:104]
        k=api.parse_camera('512,513,192,240')
        track,take=self.cuda.analyze(selected,fps=10,camera=k)
        self.assertEqual(take.meta['pipeline'],'cpu_tracking_cuda_prediction')
        self.assertEqual(list(take.shots),[0,0,0,1,1,1,1])
        self.assertTrue(take.valid.all())
        self.assertFalse(np.shares_memory(take.points,track.points))
        original=self.cuda.predict(selected,track,camera=k)
        for field in takes.SHAPES:
            np.testing.assert_array_equal(getattr(take,field),getattr(original,field))
        self.assertEqual(take.meta['camera_source'],'provided')

    def test_dual_face_video_bidirectional_anchored_repair(self):
        # Two synthetic actors trade sides at a hard cut. The initial box
        # selects the left half in each shot. Correct just the last shot.
        src=[self.source[i].copy() for i in range(95,105)]
        dual=[np.concatenate((a,b),axis=1) for a,b in zip(src,src[::-1])]
        _,before=self.cuda.analyze(dual,fps=10.,box=[64,58,336,478])
        self.assertTrue(before.valid.all())
        self.assertEqual(before.shots.tolist(),[0]*5+[1]*5)
        frozen={key:getattr(before,key).copy() for key in takes.SHAPES}
        after,_=self.cuda.repair_shot(dual,before,7,[448,58,720,478])
        self.assertTrue(after.valid.all())
        self.assertTrue((before.boxes[:,[0,2]].mean(axis=1)<384).all())
        self.assertTrue((after.boxes[5:,[0,2]].mean(axis=1)>384).all())
        for key in takes.SHAPES:
            np.testing.assert_array_equal(frozen[key],getattr(before,key))
            np.testing.assert_array_equal(frozen[key][:5],getattr(after,key)[:5])

    def test_raw_signatures_and_camera(self):
        image=wf.read_image(SAMPLE/'portrait.jpg')
        track=self.cuda.track([image])
        cpu=api.Engine(MODELS, device='cpu',low_memory=True)
        self.addCleanup(cpu.close)
        net=self.cuda._get('gmr').backend
        contexts=[]
        for signature,cam in [('inference_with_camera_to_image','560,575,192,240'),
                              ('inference',None),('inference_with_camera_to_image',None)]:
            kwargs=dict(camera=cam,signature=signature)
            ref=cpu.predict([image],track,**kwargs)
            out=self.cuda.predict([image],track,**kwargs)
            contexts.append(net.ctx.value)
            self.assertFalse(cpu._models)
            self.assertTrue(out.valid.all())
            for name in ('identity','expression','rotations','translation','K'):
                delta=float(np.max(abs(getattr(out,name)-getattr(ref,name))))
                print('CUDA',signature,cam,name,delta,flush=True)
                self.assertLess(delta,1e-3)
            if cam:
                np.testing.assert_array_equal(out.K[0],api.parse_camera(cam))
        self.assertTrue(all(contexts))
        self.assertEqual(len(set(contexts)),1)
        self.assertEqual(set(net.plans),set(net.signature_names))
        self.assertEqual({slot for slot,plan in net.plans.values()},{0,1})
        self.assertLessEqual(net.capacity,max(plan.capacity for _,plan in net.plans.values())+8192)
        self.cuda.release('predict')
        self.assertFalse(net.ctx)
        self.assertFalse(net.plans)
        self.assertEqual(net.capacity,0)

    def test_cancel_reload_and_empty_frame(self):
        def cancellation(i,n,msg):
            if i==3:
                raise wf.Cancelled('integration test cancellation')
        self.assertRaises(wf.Cancelled,self.cuda.analyze,self.source[:6],fps=10.,progress=cancellation)
        self.assertFalse(self.cuda._models)
        frames=[self.source[0],self.source[1],np.zeros_like(self.source[2]),self.source[3]]
        t,q=self.cuda.analyze(frames,fps=10.)
        self.assertEqual(q.valid.tolist(),[True,True,False,True])
        np.testing.assert_array_equal(t.valid,q.valid)
        self.assertTrue(q.meta['pipeline'])
        self.assertFalse(q.expression[2].any())
        self.cuda.close()
        self.assertFalse(self.cuda._models)
        self.cuda.low_memory=True
        _,out=self.cuda.analyze(self.source[:4],fps=10.)
        self.assertNotIn('pipeline',out.meta)
        self.assertTrue(out.valid.all())
        self.assertFalse(self.cuda._models)

    def test_multi_image_shared_independent_and_masked(self):
        ims=[self.source[i] for i in (3,30,100)]
        multi=self.cuda.track(ims,mode='multi')
        batch=self.cuda.track(ims,mode='batch')
        a=self.cuda.predict(ims,multi)
        b=self.cuda.predict(ims,batch)
        self.assertTrue(a.valid.all() and b.valid.all())
        self.assertEqual(float(np.ptp(a.identity,axis=0).max()),0.)
        self.assertGreater(float(np.ptp(b.identity,axis=0).max()),.1)
        np.testing.assert_array_equal(np.median(b.identity,axis=0),a.identity[0])
        np.testing.assert_array_equal(b.expression,a.expression)
        both=np.hstack([ims[0],ims[0]])
        with self.assertRaisesRegex(ValueError,'多张人脸'):
            self.cuda.track([both])
        mask=np.zeros(both.shape[:2],np.float32)
        mask[:,both.shape[1]//2:]=1
        right=self.cuda.track([both],masks=mask)
        self.assertTrue(right.valid[0])
        self.assertGreater(float(right.boxes[0,::2].mean()),both.shape[1]/2)
