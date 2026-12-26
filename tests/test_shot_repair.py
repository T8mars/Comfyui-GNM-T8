"""Spot corrections must never modify a different shot or the input objects."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from gnmstudio import api, takes, repair
from desktop.workflow import Media


ROOT=Path(__file__).resolve().parents[1]
SAMPLE=ROOT/'examples/First-Take'
MODELS=Path(os.environ.get('GNM_TEST_MODELS',ROOT/'models'))


def toy():
    t=takes.initialize(api.blank(13,32,24,30.,'video'),np.eye(3))
    t.K[:,0,0]=t.K[:,1,1]=40.
    t.valid[:]=True
    t.shots[:]=[0]*3+[1]*7+[2]*3
    t.times[:]=np.cumsum(np.resize([.022,.067,.05],len(t)))
    t.meta.update(camera_calibrated=True,source_first_frame=42,source_sample_sha256='ab'*32)
    t.expression[:,0]=np.arange(len(t))
    return t


class ReadOnly:
    def __init__(self,t):
        self.take=t
        self.seen=[]
    def __len__(self):
        return len(self.take)
    def __getitem__(self,i):
        if not 3<=i<10: raise AssertionError('decoded a neighbouring shot')
        self.seen.append(i)
        return np.full((self.take.height,self.take.width,3),i,np.uint8)


class SimpleEngine:
    low_memory=False
    def __init__(self):
        self.original_size=0
        self.track_orders=[]
        self.logs=[]
    def _log(self,text):
        self.logs.append(text)
    def track(self,frames,fps,box,mode,progress):
        self.track_orders.append([])
        t=api.blank(len(frames),32,24,fps,mode)
        t.valid[:]=True
        t.source.update(glr='test',tracking='CPU',landmark_indices=list(range(729)))
        failures=[]
        for i,im in enumerate(frames):
            progress(i,len(frames),'tracking')
            v=int(im[0,0,0])
            self.track_orders[-1].append(v)
            t.points[i]=v
            t.sigmas[i]=1
            t.boxes[i]=box
            if v in (3,6,9): failures.append(i)
        t.source['glr_review']=dict(accepted=len(t)-len(failures),fallback=len(failures),
                                    fallback_frames=failures)
        progress(len(frames),len(frames),'done')
        return t
    def predict(self,frames,track,progress,camera,signature):
        assert camera[0,0]==40
        t=takes.initialize(track,camera)
        t.meta.update(prediction='CUDA FP32',gmr='test')
        for i,im in enumerate(frames):
            progress(i,len(frames),'predict')
            assert im[0,0,0]==t.points[i,0,0]
            t.expression[i,0]=im[0,0,0]+100.
        self.original_size=len(track)
        return t
    def refine(self,rough,steps,progress,fast_video):
        assert steps==250 and fast_video and len(rough)==7
        t=deepcopy(rough)
        progress(0,500,'fit')
        t.expression[:,0]+=100.
        t.meta.update(refinement=dict(steps=steps,executed_steps=500,fast_video=True,
            fast_video_requested=True,unchanged_frames=[],
            segments=[dict(first=0,last=6,executed_steps=500,solver='compact_video')]))
        return t


def outside(a,b,mask):
    for k in takes.SHAPES:
        np.testing.assert_array_equal(getattr(a,k)[mask],getattr(b,k)[mask],err_msg=k)


class NonDestructive(unittest.TestCase):
    def test_both_directions_exact_and_local_anchors(self):
        t=toy()
        for idx in (3,6,9):
            for low in (False,True):
                e=SimpleEngine()
                e.low_memory=low
                events=[]
                source=ReadOnly(t)
                q,orig=repair.repair_shot(e,source,t,idx,[1,2,30,20],
                    progress=lambda i,n,s:events.append(i))
                self.assertIsNone(orig)
                self.assertEqual(e.original_size,7)
                expected=[list(range(idx,10))]
                if idx>3: expected.append(list(range(idx,2,-1)))
                self.assertEqual(e.track_orders,expected)
                self.assertEqual(events,sorted(events))
                self.assertEqual(events[-1],1000)
                outside(t,q,t.shots!=1)
                np.testing.assert_array_equal(t.times,q.times)
                np.testing.assert_array_equal(t.shots,q.shots)
                np.testing.assert_array_equal(q.expression[3:10,0],np.arange(103.,110.))
                self.assertNotIn('shot_repairs',t.meta)
                record=q.meta['shot_repairs'][-1]
                self.assertEqual(record['anchor'],idx)
                self.assertEqual(record['glr_review']['fallback_frames'],[0,3,6])
                self.assertEqual(record['glr_review']['accepted'],4)
                self.assertEqual(q.first_frame,42)
                self.assertEqual(q.meta['source_sample_sha256'],t.meta['source_sample_sha256'])
                self.assertEqual(q.meta['landmark_indices'],list(range(729)))
                card=q.slice(5,6)
                self.assertEqual(card.meta['shot_repairs'][0]['first'],0)
                self.assertNotIn('source_sample_sha256',api.repeat_template(card).meta)

    def test_repair_after_refine_rebuilds_original_and_report(self):
        orig=toy()
        t=deepcopy(orig)
        t.meta['refinement']=dict(steps=250,executed_steps=1500,fast_video_requested=True,
            unchanged_frames=[2,3,10],segments=[dict(first=a,last=b,scenario='single_person_video')
                                              for a,b in ((0,2),(3,9),(10,12))])
        e=SimpleEngine()
        q,c=repair.repair_shot(e,ReadOnly(t),t,6,[1,2,31,23],original=orig)
        outside(t,q,t.shots!=1)
        outside(orig,c,orig.shots!=1)
        for k in takes.TRACK_SHAPES:
            np.testing.assert_array_equal(getattr(q,k),getattr(c,k))
        np.testing.assert_array_equal(q.expression[3:10,0],np.arange(203.,210.))
        np.testing.assert_array_equal(c.expression[3:10,0],np.arange(103.,110.))
        self.assertNotIn('refinement',c.meta)
        self.assertEqual(q.meta['refinement']['executed_steps'],1500)
        self.assertEqual(q.meta['refinement']['unchanged_frames'],[2,10])
        self.assertEqual(q.meta['shot_repairs'][0]['refit_steps'],500)
        clipped=q.slice(3,10)
        report=clipped.meta['refinement']
        self.assertEqual(report['executed_steps'],500)
        self.assertFalse(report['unchanged_frames'])
        self.assertEqual(report['segments'][0]['first'],0)
        self.assertEqual(clipped.meta['shot_repairs'][0]['anchor'],3)
        with TemporaryDirectory() as root:
            path=Path(root)/'修正测试.npz'
            api.save_take(path,q)
            self.assertEqual(q.meta,api.load_take(path).meta)

    def test_cancellation_and_mismatches_leave_inputs_untouched(self):
        t=toy()
        box=[2,2,24,19]
        e=SimpleEngine()
        current=deepcopy(t)
        def interrupt(i,n,msg):
            if i>500: raise InterruptedError('cancel')
        self.assertRaises(InterruptedError,repair.repair_shot,e,ReadOnly(t),t,6,box,progress=interrupt)
        outside(t,current,np.s_[:])
        self.assertEqual(t.meta,current.meta)
        for idx in (-1,13,False,.5):
            self.assertRaises(ValueError,api.shot_bounds,t,idx)
        self.assertRaises(ValueError,repair.repair_shot,e,ReadOnly(t),t,6,None)
        self.assertRaises(ValueError,repair.repair_shot,e,[],t,6,box)
        for key in ('edited','retargeted','generated_timeline'):
            edited=deepcopy(t)
            edited.meta[key]=True
            self.assertRaises(ValueError,repair.repair_shot,e,ReadOnly(t),edited,6,box)
        t.K[4,0,0]+=1
        self.assertRaisesRegex(ValueError,'相机',repair.repair_shot,e,ReadOnly(t),t,6,box)

    def test_file_sample_detects_replacement_but_allows_relocation(self):
        with TemporaryDirectory() as root:
            a,b=Path(root)/'原片.mp4',Path(root)/'同名 副本.mp4'
            data=bytearray(700000)
            a.write_bytes(data)
            ref=api.video_sample_hash(a)
            b.write_bytes(data)
            self.assertEqual(ref,api.video_sample_hash(b))
            for i in (0,len(data)//2,len(data)-1):
                data[i]=1
                b.write_bytes(data)
                self.assertNotEqual(ref,api.video_sample_hash(b))
                data[i]=0
            b.write_bytes(b'')
            self.assertRaises(ValueError,api.video_sample_hash,b)


@unittest.skipUnless(os.environ.get('GNM_TEST_CUDA')=='1','requires real CUDA models')
class RealShot(unittest.TestCase):
    def test_recover_wrong_target_without_touching_other_shot(self):
        e=api.Engine(MODELS,device='cuda')
        self.addCleanup(e.close)
        media=Media([SAMPLE/'source.mp4'])
        self.addCleanup(media.close)
        clip=media[96:106]
        _,q=e.analyze(clip,fps=media.fps)
        self.assertEqual(api.shot_bounds(q,7),(4,10))
        box=q.boxes[7].copy()
        q.expression[4:]=0
        q.valid[4:]=False
        with patch.object(e,'_predict_frame',wraps=e._predict_frame) as fn:
            out,_=e.repair_shot(clip,q,7,box)
            self.assertEqual(fn.call_count,6)
        self.assertTrue(out.valid.all())
        self.assertFalse(q.valid[4:].any())
        self.assertTrue(np.all(out.expression[4:].any(1)))
        self.assertEqual(out.meta['shot_repairs'][-1]['valid'],6)
        outside(q,out,q.shots==0)
        np.testing.assert_array_equal(out.times,q.times)
        updated=e.predict(clip,out)
        for k in takes.SHAPES:
            np.testing.assert_array_equal(getattr(out,k)[4:],getattr(updated,k)[4:])
