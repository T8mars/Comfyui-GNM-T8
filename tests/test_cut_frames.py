"""Explicit video shot boundaries are local to each selected range."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from gnmstudio import api,takes
from desktop.workflow import Media


ROOT=Path(__file__).resolve().parents[1]
MODELS=Path(os.environ.get('GNM_TEST_MODELS',ROOT/'models'))


class CutList(unittest.TestCase):
    def setUp(self):
        self.frames=[np.full((24,32,3),c,np.uint8) for c in [0,255,255,0,0,0]]
        self.e=api.Engine(MODELS)
        self.addCleanup(self.e.close)

    def manual(self,**kw):
        return self.e.track(self.frames,box=[2,4,23,20],mode='video',manual=True,**kw)

    def test_automatic_ignore_flash_and_cut_on_identical_frames(self):
        auto=self.manual()
        self.assertNotIn('cut_frames',auto.source)
        np.testing.assert_array_equal(auto.shots,[0,1,1,2,2,2])
        with patch.object(api,'_is_cut',side_effect=AssertionError):
            for value in ('none',[],()):
                track=self.manual(cuts=value)
                np.testing.assert_array_equal(track.shots,np.zeros(6))
                self.assertEqual(track.source['cut_frames'],[])
            for value in ('2， 5',[2,np.int32(5)],np.array([2,5]),(2,5)):
                t=self.manual(cuts=value)
                self.assertEqual(t.source['cut_frames'],[2,5])
                np.testing.assert_array_equal(t.shots,[0,0,1,1,1,2])

    def test_validate_syntax_ranges_and_types(self):
        for v in ('',' AUTO ',None):
            self.assertIsNone(api.parse_cuts(v,5))
        for v in (0,1,True,[1.2],[True],[False],[np.bool_(1)],np.array(1),{},[2,2],[1,0],
                  [0,1],[5],[6],[-1],'1 2','1,',' 1 ,,4','0','1.5','none,1',np.array([[1]])):
            with self.subTest(value=repr(v)):
                with self.assertRaises(ValueError):
                    api.parse_cuts(v,5)
        self.assertRaisesRegex(ValueError,'视频',self.e.track,self.frames,cuts=[],mode='multi')

    def test_selection_rebases_never_creates_a_cut_at_zero(self):
        track=self.manual(cuts=[1,3,5])
        t=api.initialize(track,np.eye(3))
        t.meta['source_first_frame']=901
        t.times[:]=[1.,1.02,1.05,1.11,1.12,1.21]
        part=t.slice(1,5)
        self.assertEqual(part.meta['cut_frames'],[2])
        self.assertEqual(part.source['cut_frames'],[2])
        self.assertEqual(part.first_frame,902)
        self.assertEqual(api.shot_bounds(part,2),(2,4))
        self.assertEqual(part.slice(-2,None).meta['cut_frames'],[])
        self.assertNotIn('cut_frames',api.repeat_template(part.slice(0,1)).meta)
        self.assertEqual(t.meta['cut_frames'],[1,3,5])
        self.assertEqual(track.source['cut_frames'],[1,3,5])
        with TemporaryDirectory() as d:
            path=Path(d)/'镜头.npz'
            for v in (track,self.manual(cuts=[])):
                api.save_track(path,v)
                self.assertEqual(api.load_track(path).source,v.source)
            api.save_take(path,part)
            self.assertEqual(api.load_take(path).meta['cut_frames'],[2])
            part.meta['cut_frames']=[1]
            self.assertRaisesRegex(ValueError,'镜头',api.save_take,path,part)
            self.assertEqual(api.load_take(path).meta['cut_frames'],[2])

    def test_camera_holes_and_filter_do_not_cross_user_boundary(self):
        t=api.initialize(self.manual(cuts=[3]),api.parse_camera('90,91,16,12'))
        t.K[1]=np.eye(3)
        t.valid[[1,3]]=False
        t.expression[3:]=3.
        q=api.edit(t,gap=2,smooth=3)
        self.assertTrue(q.interpolated[1])
        self.assertFalse(q.interpolated[3])
        np.testing.assert_array_equal(q.K[1],t.K[0])
        np.testing.assert_array_equal(q.expression[:3],0.)
        np.testing.assert_array_equal(q.expression[4:],3.)

    def test_batch_has_no_manual_identity_leak(self):
        t=api.initialize(self.manual(cuts=[2,4]),np.eye(3))
        t.identity[:,0]=[0,2,6,20,30,31]
        self.e._pool_identity(t)
        np.testing.assert_array_equal(t.identity[:,0],[1,1,13,13,30.5,30.5])


@unittest.skipUnless(os.environ.get('GNM_TEST_CUDA')=='1','requires real CUDA models')
class ActualCut(unittest.TestCase):
    def test_explicit_cuts_pipeline_serial_and_repair_use_same_boundaries(self):
        e=api.Engine(MODELS,device='cuda')
        self.addCleanup(e.close)
        media=Media([ROOT/'examples/First-Take/source.mp4'])
        self.addCleanup(media.close)
        frames=media[92:100]
        t,q=e.analyze(frames,fps=media.fps,cuts='3,6')
        self.assertEqual(t.source['cut_frames'],[3,6])
        self.assertEqual(q.meta['cut_frames'],[3,6])
        self.assertTrue(q.valid.all())
        self.assertEqual(api.shot_bounds(q,5),(3,6))
        serial=e.predict(frames,t)
        for k in takes.SHAPES:
            np.testing.assert_array_equal(getattr(q,k),getattr(serial,k),err_msg=k)
        with patch.object(api,'_is_cut',side_effect=AssertionError),patch.object(e,'_predict_frame',wraps=e._predict_frame) as fn:
            fixed,_=e.repair_shot(frames,q,4,q.boxes[4])
        self.assertEqual(fn.call_count,3)
        self.assertEqual(fixed.meta['cut_frames'],[3,6])
        for k in takes.SHAPES:
            np.testing.assert_array_equal(getattr(q,k)[t.shots!=1],getattr(fixed,k)[t.shots!=1],err_msg=k)
        self.assertEqual(fixed.meta['shot_repairs'][0]['first'],3)
        self.assertEqual(fixed.meta['shot_repairs'][0]['last'],5)
