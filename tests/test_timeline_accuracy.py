"""Frame-local timing, mirror correspondence and bounded, non-destructive filtering."""
from __future__ import annotations
from pathlib import Path
from scipy.spatial.transform import Rotation
import io
import unittest
from unittest.mock import patch
import tempfile
import zipfile

import numpy as np
from gnmstudio import api, takes

ROOT=Path(__file__).resolve().parents[1]


def sample(n):
    track=api.blank(n,160,120,10.,'video')
    track.valid[:]=True
    track.boxes[:]=[25,20,110,100]
    return api.initialize(track,api.parse_camera('120,125,70,61'))


class TimelineTests(unittest.TestCase):
    def test_fill_uses_media_time_and_shortest_rotation(self):
        t=sample(5)
        t.times[:]=[.32,.35,.47,.62,.71]
        t.valid[1:3]=False
        t.valid[4]=False
        t.expression[3,0]=1.
        t.translation[3,0]=4.
        t.K[3,0,0]=180.
        t.points[1]=12.
        t.sigmas[1]=1.
        t.rotations[0,0,0]=np.deg2rad(170.)
        t.rotations[3,0,0]=np.deg2rad(-170.)
        a=api.edit(t,gap=2)
        np.testing.assert_allclose(a.expression[:4,0],[0,.1,.5,1])
        np.testing.assert_allclose(a.translation[:4,0],[0,.4,2,4])
        np.testing.assert_allclose(a.K[:4,0,0],[120,126,150,180])
        np.testing.assert_allclose(np.rad2deg(np.abs(a.rotations[:4,0,0])),[170,172,180,170],atol=1e-4)
        self.assertEqual(a.interpolated.tolist(),[False,True,True,False,False])
        self.assertFalse(a.valid[-1])
        self.assertFalse(a.points[1].any() or a.sigmas[1].any())
        self.assertFalse(t.valid[1])
        self.assertTrue((t.points[1]==12).all())

    def test_zero_observations_stay_empty_and_mirror_vertex_order_follows_points(self):
        t=api.load_take(ROOT/'examples/First-Take/original.npz').slice(0,4)
        t.K[:,0,1]=.25
        t.valid[1]=False
        t.points[1:3]=0
        t.boxes[1]=0
        t.sigmas[1:3]=0
        t.source['landmark_indices']=t.meta['landmark_indices']
        a=api.edit(t,mirror=True)
        ids=np.array(t.meta['landmark_indices'])
        np.testing.assert_array_equal(a.meta['landmark_indices'],takes._mirror_vertices()[ids])
        self.assertEqual(a.source['landmark_indices'],a.meta['landmark_indices'])
        self.assertTrue((a.K[:,0,1]==-.25).all())
        self.assertFalse(a.boxes[1].any() or a.points[1:3].any())
        self.assertEqual(a.boxes[2,0],t.width-t.boxes[2,2])
        self.assertFalse(np.shares_memory(t.sigmas,a.sigmas))
        twice=api.edit(a,mirror=True)
        self.assertEqual(twice.meta['landmark_indices'],t.meta['landmark_indices'])
        for key in ('points','boxes','sigmas','K','translation','rotations'):
            np.testing.assert_allclose(getattr(twice,key),getattr(t,key),atol=4e-5)
        empty=api.edit(sample(2),mirror=True)
        self.assertFalse(empty.points.any())

    def test_filter_matches_chordal_average_around_chunk_boundaries(self):
        rng=np.random.default_rng(146)
        t=sample(420)
        t.rotations[:]=rng.normal(0,.2,t.rotations.shape)
        t.rotations[:,0,0]=np.where(np.arange(len(t))%2,3.1,-3.12)
        t.expression[:]=rng.normal(0,.42,t.expression.shape)
        t.translation[:]=rng.normal(0,.4,t.translation.shape)
        t.valid[[2,290]]=False
        t.shots[337:]=1
        r=83
        a=api.edit(t,smooth=r)
        for start,end in ((0,2),(3,290),(291,337),(337,len(t))):
            for i in {start,end-1,min(end-1,start+127),min(end-1,start+128),min(end-1,start+256)}:
                sl=np.arange(max(start,i-r),min(end,i+r+1))
                w=np.exp(-.5*((sl-i)/(r/2))**2)
                w/=w.sum()
                avg=w@t.expression[sl]
                d=avg-t.expression[i]
                np.testing.assert_allclose(a.expression[i],t.expression[i]+d/(1+(d/.25)**2),atol=2e-7)
                np.testing.assert_allclose(a.translation[i],w@t.translation[sl],atol=2e-7)
                for joint in range(4):
                    ref=Rotation.from_rotvec(t.rotations[sl,joint]).mean(weights=w)
                    pred=Rotation.from_rotvec(a.rotations[i,joint])
                    self.assertLess((ref.inv()*pred).magnitude(),2e-7)
        np.testing.assert_array_equal(t.expression[~t.valid],a.expression[~t.valid])

    def test_filter_vfr_neighbors_and_singletons(self):
        t=sample(4)
        t.times[:]=[0,.01,.31,.32]
        t.translation[:,0]=[1,0,-1,8]
        t.shots[-1]=1
        a=api.edit(t,smooth=1)
        self.assertGreater(a.translation[1,0],.48)
        self.assertEqual(a.translation[-1,0],8.)
        t.valid[:]=False
        self.assertFalse(api.edit(t,smooth=4).valid.any())


class NumericArchiveTests(unittest.TestCase):
    def test_header_shape_payload_and_dtype_are_checked_before_loading_tensors(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'片段.npz'
            api.save_take(p,sample(4))
            with zipfile.ZipFile(p) as z:
                contents={name:z.read(name) for name in z.namelist()}
            for shape,kind in [((5,729,2),'<f4'),((4,729,2),'<i4'),((4,729,2),'<f4')]:
                data=io.BytesIO()
                np.lib.format.write_array_header_1_0(data,dict(shape=shape,descr=kind,fortran_order=False))
                data.write(bytes(17))
                bad=io.BytesIO()
                with zipfile.ZipFile(bad,'w') as z:
                    for name,body in contents.items():
                        z.writestr(name,body if name!='points.npy' else data.getvalue())
                bad.seek(0)
                with patch('numpy.load',side_effect=AssertionError('late allocation')):
                    with self.assertRaisesRegex(ValueError,'points'):
                        api.load_take(bad)
            self.assertEqual(len(api.load_take(io.BytesIO(p.read_bytes()))),4)

    def test_duplicate_video_pts_dont_replace_valid_file(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'片段.npz'
            t=sample(4)
            api.save_take(p,t)
            original=p.read_bytes()
            t.times[2]=t.times[1]
            self.assertRaisesRegex(ValueError,'时间',api.save_take,p,t)
            self.assertEqual(p.read_bytes(),original)


if __name__=='__main__':
    unittest.main()
