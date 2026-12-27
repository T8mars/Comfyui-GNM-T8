"""Fixed-crop review, model selection, cache lifetime and raster band equivalence."""
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
import shutil

import numpy as np
from gnmstudio import api, assets, render, takes
from desktop import workflow as wf

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get('GNM_TEST_MODELS', ROOT/'models'))
SAMPLE = ROOT/'examples/First-Take'
REAL = (MODELS/'v4_0/shape/gnm_head.npz').is_file() and (SAMPLE/'original.npz').is_file()


def observation(x=30., shift=0., sigma=1.):
    return (np.array([x, 30., x+40., 70.], 'f'),
            np.full((729, 2), 50.+shift, 'f'), np.full((729, 1), sigma, 'f'))


class TrackingChecks(TestCase):
    def test_crop_grid_is_idempotent_and_fixed_manual_box_stays_exact(self):
        coords = np.array([-2.5, 1.5, 23.5, 54.5], 'f') / 32
        raw = coords.copy()
        aligned = api._crop_grid(coords)
        np.testing.assert_array_equal(aligned * 32, [-3, 1, 23, 54])
        np.testing.assert_array_equal(api._crop_grid(aligned), aligned)
        np.testing.assert_array_equal(raw, coords)
        self.assertLessEqual(np.max(np.abs(raw-aligned)), 1 / 64)
        engine = api.Engine('missing', portable_crops=True)
        self.addCleanup(engine.close)
        box = np.array([1.291, 3.012, 57.113, 48.905], 'f')
        t = engine.track([np.zeros((64, 64, 3), np.uint8)], box=box, manual=True)
        np.testing.assert_array_equal(t.boxes[0], box)
        self.assertNotIn('portable_crops', t.source)

    def test_review_keeps_anchor_and_rejects_implausible_observations(self):
        t = api.blank(1, 128, 128)
        t.boxes[0], t.points[0], t.sigmas[0] = observation()
        for bad in (None, observation(x=48.), observation(shift=9.), observation(sigma=1.8)):
            self.assertFalse(api._accept_review(t, 0, bad))
            np.testing.assert_array_equal(t.points, 50.)
            np.testing.assert_array_equal(t.sigmas, 1.)
        self.assertTrue(api._accept_review(t, 0, observation(x=31., shift=1., sigma=.8)))
        np.testing.assert_array_equal(t.boxes[0], observation()[0])
        np.testing.assert_array_equal(t.points, 51.)
        np.testing.assert_allclose(t.sigmas, .8)

    def test_second_face_near_edge_cannot_steal_track(self):
        # On frame two only one YuNet centre falls inside the previous box.
        # A measurement near the other face used to pass the 0.7 gate.
        e = api.Engine(MODELS)
        self.addCleanup(e.close)
        im = np.random.default_rng(3).integers(0,256,(128,128,3),dtype=np.uint8)
        faces = [np.array([30,30,70,70]), np.array([55,30,95,70])]
        for threads in (1, 4):
            e.threads = threads
            model = type('Dummy', (), {})()
            detected = type('Face', (), dict(xyxy=faces[0]))()
            with patch.object(e, '_get', return_value=model), \
                 patch.object(e, '_faces', side_effect=[faces[:1], faces, faces]), \
                 patch('gnmstudio._google.prediction.predictors.detectors.iterative_detector.IterativeDetector.predict_from_image',
                       return_value=[detected]), \
                 patch.object(api, '_measure', side_effect=[observation(), observation(x=53.)]):
                if not REAL:
                    self.skipTest('requires GLR metadata')
                t = e.track([im]*3, mode='video')
                self.assertEqual(t.valid.tolist(), [True, False, False])

    @skipUnless(REAL, 'local GLR metadata required')
    def test_explicit_target_survives_adjacent_face_guard_and_restarts_at_cut(self):
        im=np.random.default_rng(4).integers(0,256,(128,128,3),dtype=np.uint8)
        faces=[np.array([30,30,70,70]),np.array([55,30,95,70])]
        for threads in (1,4):
            e=api.Engine(MODELS,threads=threads)
            self.addCleanup(e.close)
            with patch.object(e,'_get',return_value=object()), \
                 patch.object(e,'_faces',return_value=faces), \
                 patch.object(api,'_measure',side_effect=[observation(), observation(x=53.), observation()]):
                # The adjacent face is closer on frame two. Do not reapply
                # the starting box in the middle of a two-person crossing.
                t=e.track([im]*4,box=faces[0],mode='video',cuts=[3])
                self.assertEqual(t.valid.tolist(),[True,False,False,True])
                self.assertEqual(t.shots.tolist(),[0,0,0,1])

    def test_bad_masks_rejected_before_manual_prediction(self):
        e=api.Engine('missing')
        self.addCleanup(e.close)
        im=np.zeros((64,64,3),np.uint8)
        for bad in (np.zeros((1,0,32)),np.full((4,4),np.nan),np.full((4,4),'0')):
            with self.assertRaisesRegex(ValueError,'遮罩'):
                e.track([im],masks=bad,mode='manual')

    def test_manual_review_never_opens_models(self):
        e = api.Engine('missing', quality='review')
        im = np.zeros((64,64,3), np.uint8)
        with patch.object(e, '_get', side_effect=AssertionError('model')):
            q = e.track([im], mode='manual', box=[1,2,60,50])
            self.assertTrue(q.valid.all())
            self.assertNotIn('glr_review', q.source)
        e.close()


@skipUnless(REAL, 'local verified v4 weights and sample required')
class ModelChecks(TestCase):
    def setUp(self):
        self.engine = api.Engine(MODELS)
        self.addCleanup(self.engine.close)
        self.t = api.load_take(SAMPLE/'original.npz').slice(0,6)

    def test_portable_crops_persist_without_quantizing_landmarks(self):
        self.assertFalse(self.engine.portable_crops)
        frame = wf.read_image(SAMPLE / 'portrait.jpg')
        engine = api.Engine(MODELS, device='cpu', portable_crops=True, threads=2)
        self.addCleanup(engine.close)
        track = engine.track([frame, frame], mode='video')
        self.assertTrue(track.valid.all())
        self.assertIs(track.source['portable_crops'], True)
        np.testing.assert_array_equal(track.boxes, api._crop_grid(track.boxes))
        self.assertFalse(np.array_equal(track.points, api._crop_grid(track.points)))
        direct = api._measure(engine._get('small'), frame, track.boxes[0])
        np.testing.assert_array_equal(direct[1], track.points[1])
        np.testing.assert_array_equal(api._crop_grid(direct[0]), track.boxes[1])
        result = engine.predict([frame, frame], track)
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'portable.npz'
            api.save_take(path, result)
            reopened = api.load_take(path)
            self.assertIs(reopened.meta['portable_crops'], True)
            np.testing.assert_array_equal(reopened.points, result.points)

    def test_use_explicit_verified_model_in_mixed_version_directory(self):
        image = wf.read_image(SAMPLE/'portrait.jpg')
        control = self.engine.track([image])
        self.assertTrue(control.valid[0])
        with TemporaryDirectory() as root:
            base = Path(root)/'模型 多版本'/'edge_xxs'
            base.mkdir(parents=True)
            for name in assets.files_for('small'):
                shutil.copyfile(assets.resolve(MODELS, 'small')/name, base/name)
            extra = base/'alternate.tflite'
            extra.write_bytes(b'unrelated')
            e = api.Engine(base)
            try:
                actual = e.track([image])
                np.testing.assert_array_equal(actual.points, control.points)
                model = e._get('small')
                extra.write_bytes(b'other unrelated data')
                self.assertIs(e._get('small'), model)
                (base/'model.tflite').write_bytes(b'damaged')
                self.assertRaisesRegex(ValueError, '校验失败', e._get, 'small')
                self.assertNotIn('small', e._models)
            finally:
                e.close()

    def test_shared_identity_matches_direct_and_cache_isolation(self):
        e, t = self.engine, self.t
        model = e._get('head')
        for i in (0, 2, 1, 0, 3, 0):
            if i == 1:
                t.identity[i, 0] += .03
                t.expression[0, 1] += .04
            if i == 3:
                t.translation[0, 1] += .01
            direct = model(**{k:getattr(t,k)[i] for k in ('identity','expression','rotations','translation')})
            out, faces = e.mesh(t, i)
            np.testing.assert_array_equal(out, direct.astype('f'))
            out.fill(0)
            faces.fill(0)
        self.assertIsNotNone(e._neutral)
        self.assertTrue(e._geometry)
        e.release('shape')
        self.assertIsNone(e._neutral)
        self.assertFalse(e._geometry)

    def test_mapping_cache_does_not_capture_eyes_or_missing_frames(self):
        e, t = self.engine, self.t
        t.expression[:] = t.expression[0]
        a = e.curves(t)
        self.assertEqual(len(e._mapped),1)
        t.rotations[1,2,0] += .12
        t.expression[2,1] += .4
        t.valid[3] = False
        b = e.curves(t)
        self.assertEqual(len(e._mapped),2)
        self.assertNotEqual(a['values'][1], b['values'][1])
        self.assertEqual(b['values'][3], [0.]*68)
        e.release('mapper')
        self.assertFalse(e._mapped)
        e.low_memory = True
        self.assertEqual(b, e.curves(t))
        self.assertFalse(e._mapped)
        self.assertNotIn('mapper', e._models)

    def test_visible_reprojection_in_pixels_and_unobserved_frames(self):
        e, t = self.engine, self.t
        t.mode = 'multi'
        t.valid[1] = False
        t.interpolated[2] = True
        t.sigmas[3] = 0
        t.points[4,:,0] = -1
        ids = np.asarray(t.meta['landmark_indices'])
        with patch.object(e,'track', side_effect=AssertionError('unneeded tracking')), \
             patch.object(e,'predict', side_effect=AssertionError('unneeded prediction')):
            errors = e.reprojection_errors(t)
        self.assertTrue(np.isnan(errors[1:5]).all())
        for i in (0,5):
            q = e.mesh(t,i)[0][ids]@t.K[i].T
            p = t.points[i]
            keep = ((t.sigmas[i,:,0]>0)&(p[:,0]>=0)&(p[:,0]<t.width)&(p[:,1]>=0)&(p[:,1]<t.height))
            expected = np.median(np.linalg.norm(q[keep,:2]/q[keep,2:]-p[keep],axis=1))
            self.assertAlmostEqual(errors[i], expected, delta=.0002)
        del t.meta['landmark_indices']
        self.assertTrue(np.isnan(e.reprojection_errors(t)).all())

    @skipUnless(os.environ.get('GNM_TEST_CUDA')=='1', 'requires Windows CUDA')
    def test_review_pipeline_fixed_crops_and_cancel(self):
        video = wf.Media([SAMPLE/'source.mp4'])
        self.addCleanup(video.close)
        frames = video[98:103]
        e = api.Engine(MODELS, device='cuda', quality='review')
        self.addCleanup(e.close)
        track, take = e.analyze(frames, fps=video.fps)
        self.assertEqual(take.meta['glr_review'], track.source['glr_review'])
        self.assertEqual(take.meta['glr_review']['accepted'], 5)
        self.assertIn(track.source['tracking'],('LiteRT CPU','CUDA FP32 + LiteRT CPU'))
        if 'CUDA' in track.source['tracking']:
            self.assertEqual(track.source['tracking_acceleration'], dict(
                encoder='CUDA FP32', operators=73, decoder='LiteRT CPU', exact_checks=3))
            self.assertEqual(take.meta['tracking_acceleration'], track.source['tracking_acceleration'])
        if os.environ.get('GNM_TEST_SPLIT')=='1':
            self.assertEqual(track.source['tracking'],'CUDA FP32 + LiteRT CPU')
        e.quality = 'fast'
        tr, raw = e.analyze(frames, fps=video.fps)
        self.assertFalse(np.array_equal(tr.points, track.points))
        for name in set(takes.SHAPES)-{'points','sigmas'}:
            np.testing.assert_array_equal(getattr(take,name), getattr(raw,name))
        e.quality = 'review'
        e.low_memory = True
        slow = e.track(frames, fps=video.fps, mode='video')
        self.assertEqual(slow.source['tracking'],'LiteRT CPU')
        self.assertNotIn('tracking_acceleration',slow.source)
        for name in takes.TRACK_SHAPES:
            np.testing.assert_array_equal(getattr(track,name),getattr(slow,name))
        self.assertFalse(e._models)
        cpu = self.engine._get('large')
        for i in (0, 2):
            _, pts, sig = api._measure(cpu, frames[i], tr.boxes[i])
            np.testing.assert_allclose(pts, track.points[i], atol=.005, rtol=0)
            np.testing.assert_allclose(sig, track.sigmas[i], atol=.001, rtol=0)
        e.low_memory = False
        def cancel(i, n, message):
            if i == 2:
                raise InterruptedError()
        self.assertRaises(InterruptedError, e.analyze, frames, fps=video.fps, progress=cancel)
        self.assertFalse(e._models)


@skipUnless(find_spec('numba') is not None and not os.environ.get('NUMBA_DISABLE_JIT'), 'Numba required')
class RasterChecks(TestCase):
    def test_multiband_edges_occlusion_and_empty(self):
        from gnmstudio import fastpaint
        v = np.array([[-1.,-1.,2.],[1.,-1.,2.],[0.,1.,1.8],[.1,-.75,2.5]])
        k = np.array([[500.,0.,320.],[0.,500.,240.],[0.,0.,1.]])
        proj = v@k[:2].T/v[:,2:]-.5
        for f in (np.array([[0,1,2],[3,2,0],[0,1,2]],'i'), np.empty((0,3),'i')):
            with patch.object(fastpaint.os,'cpu_count',return_value=1):
                a = fastpaint.scan(v,f,proj,640,480)
            with patch.object(fastpaint.os,'cpu_count',return_value=8):
                b = fastpaint.scan(v,f,proj,640,480)
            for x,y in zip(a[:2],b[:2]):
                np.testing.assert_array_equal(x,y)
            if not len(f):
                np.testing.assert_array_equal(b[1],-1)
            else:
                for mode in ('wire','clay','depth','overlay','normal','mask'):
                    aa = render.render(v,f,k,640,480,mode,backend='numpy')
                    bb = render.render(v,f,k,640,480,mode,backend='numba')
                    for x,y in zip(aa,bb):
                        np.testing.assert_array_equal(x,y)

    def test_gamma_overlay_and_normal_accumulation(self):
        from gnmstudio import fastpaint
        rng = np.random.default_rng(5)
        v,f = rng.random((80,3)),rng.integers(0,80,(700,3),dtype=np.int32)
        for dtype in ('f','d'):
            x = v.astype(dtype)
            np.testing.assert_array_equal(render._normals(x,f),render._normals(x,f,compiled=False))
        a,b = rng.integers(0,256,(2,28,37,3),dtype=np.uint8)
        mask = (rng.integers(0,10,(28,37))/9.).astype('f')
        for op in (0.,.1,.35,.5,.62,.66,1.):
            ref = np.rint(b*(1-op*mask[...,None])+a*op).clip(0,255).astype('u1')
            np.testing.assert_array_equal(fastpaint.overlay(a.copy(),b,mask,op),ref)
