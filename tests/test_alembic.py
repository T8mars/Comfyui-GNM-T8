"""Exercise the real, offline x64 writer, not a Blender/Python replacement."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from desktop import alembic_export as abc, workflow
from gnmstudio import api
from test_animation import MeshEngine, take


@unittest.skipUnless(os.name=="nt" and ctypes.sizeof(ctypes.c_void_p)==8, "Windows x64 writer")
class TestAlembic(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="ABC 选段 ")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.e = MeshEngine()
        self.t = take(9)

    def test_component_sha_probe_and_incomplete_component(self):
        self.assertEqual(abc.self_test(self.folder), 6)
        self.assertFalse(list(self.folder.iterdir()))
        lib = abc._DIR/abc._NAME
        self.assertEqual(json.loads((abc._DIR/"runtime.json").read_text("ascii"))["sha256"],
                         hashlib.sha256(lib.read_bytes()).hexdigest())
        with self.assertRaises(RuntimeError):
            abc._load(self.folder)
        (self.folder/abc._NAME).write_bytes(b"Damaged")
        (self.folder/"runtime.json").write_text(json.dumps({"abi":1,"sha256":"00"*32}))
        with patch.object(abc.ct, "CDLL", side_effect=AssertionError("bad DLL executed")):
            with self.assertRaises(RuntimeError):
                abc._load(self.folder)

    def test_variable_and_repeated_samples(self):
        t = self.t
        t.times = np.r_[0.,np.cumsum(np.arange(1,9)/100)] + 20
        t.shots[:] = np.arange(len(t))//2
        t.meta["source_last_duration_seconds"] = np.float64(.055)
        events = []
        report,clock,order = abc._clock(t,41)
        np.testing.assert_array_equal(order, [0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8])
        self.assertTrue(np.all(np.diff(clock)>0))
        path = abc.save_alembic(self.folder,self.e,t, progress=lambda i,n,_:events.append((i,n)),
                               first_frame=np.int32(41))
        obj = json.loads((self.folder/"replay.json").read_text("utf-8"))
        self.assertEqual(obj["extra_cut_samples"],8)
        self.assertEqual(obj["cut_frames_1based"],[43,45,47,49])
        self.assertEqual(obj["source_timing"],"VFR")
        self.assertAlmostEqual(obj["duration_s"],.415)
        self.assertEqual(obj["verified_samples"],17)
        self.assertEqual(obj["sample_type"],"acyclic")
        self.assertEqual(events,sorted(events))
        self.assertEqual(events[-1],(34,34))
        with path.open("rb") as fp:
            self.assertEqual(fp.read(6),b"Ogawa\xff")
        self.assertEqual(len(list(self.folder.iterdir())),2)
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            abc.save_alembic(self.folder,self.e,t)
        self.assertEqual(path.read_bytes(),before)

    def test_units_axes_and_uniform_single(self):
        xyz,tri = abc._sample(self.e,self.t,3)
        self.assertEqual(xyz.dtype,np.float32)
        np.testing.assert_array_equal(xyz,[[0,0,-1],[1,0,-1],[0,-1,-1.75]])
        np.testing.assert_array_equal(tri,[[2,1,0]])
        for n in (1,9):
            t = self.t.slice(0,n)
            t.times = np.arange(n)/29.97+10.
            t.fps = 29.97
            folder = self.folder/str(n)
            abc.save_alembic(folder,self.e,t)
            info = json.loads((folder/"replay.json").read_text("utf-8"))
            self.assertEqual((info["verified_samples"],info["source_timing"],info["sample_type"]),(n,"CFR","uniform"))
            self.assertEqual((info["units"],info["up_axis"]),("metres","Y"))
            self.assertAlmostEqual(info["duration_s"],n/29.97)

    def test_failures_and_cancel_at_each_stage(self):
        for count in (0,5,9,16,18):
            def interrupt(i,n,_):
                if i==count:
                    raise workflow.Cancelled()
            with self.subTest(i=count), self.assertRaises(workflow.Cancelled):
                abc.save_alembic(self.folder,self.e,self.t,progress=interrupt)
            self.assertFalse(list(self.folder.iterdir()))
        origin = self.e.mesh
        def change(t,index):
            v,f = origin(t,index)
            return v,f[:,::-1] if index==4 else f
        self.e.mesh = change
        with self.assertRaisesRegex(ValueError,"拓扑"):
            abc.save_alembic(self.folder,self.e,self.t)
        self.assertFalse(list(self.folder.iterdir()))

    def test_native_create_failure_and_readback_mismatch(self):
        # Exercise a real Win32 CREATE_NEW failure on an existing file.
        path = self.folder/"keep.abc"
        path.write_bytes(b"keep")
        info,clock,order = abc._clock(self.t,1)
        with self.assertRaises(RuntimeError):
            abc._write(path,self.e,self.t,info,clock,order,lambda *_: None)
        self.assertEqual(path.read_bytes(),b"keep")
        lib = abc._library()
        original = lib.gnm_abc_read
        def alter(ptr,i,n,t,addr):
            result = original(ptr,i,n,t,addr)
            if i==3:
                ctypes.c_float.from_address(addr).value = .123
            return result
        with patch.object(lib, "gnm_abc_read", side_effect=alter):
            with self.assertRaisesRegex(ValueError,"回读"):
                abc.save_alembic(self.folder,self.e,self.t)
        self.assertEqual(list(self.folder.iterdir()),[path])

    def test_unsafe_coordinates_and_topology(self):
        base,faces = self.e.mesh(self.t,0)
        for v,f in ((base.astype("complex"),faces),(base*np.nan,faces),(base.astype(float)*1.e120,faces),
                    (base[:,:2],faces),(base,np.array([[0,1,-1]])),(base,faces.astype(float)),
                    (base,np.empty((0,3),int)),(np.empty((0,3)),faces)):
            self.e.mesh = lambda t,i:(v,f)
            with self.subTest(dtype=str(v.dtype)),self.assertRaises(ValueError):
                abc.save_alembic(self.folder,self.e,self.t)
        self.assertFalse(list(self.folder.iterdir()))

    def test_malformed_timing_gaps_and_non_video(self):
        for field,value in (("fps",0),("fps",True),("fps",np.inf),("fps",1.e-300),("fps",10**400),
                            ("valid",[True,False,True]),("shots",[0,3,2]),("mode","photos"),
                            ("times",[0,.1,.09]),("times",[0,np.inf,1.]),("times",[0,1.,1.e15]),
                            ("times",[-1.e308,0,1.e308]),("times",["0","1","2"]),
                            ("meta",dict(source_last_duration_seconds=10**500)),
                            ("meta",dict(source_last_duration_seconds=True)),
                            ("meta",dict(source_last_duration_seconds=-1))):
            t = self.t.slice(0,3)
            setattr(t,field,value)
            with self.subTest(key=field),self.assertRaises(ValueError):
                abc.save_alembic(self.folder,self.e,t)
        for value in (0,-1,True,2**53,.1):
            with self.assertRaises(ValueError):
                abc.save_alembic(self.folder,self.e,self.t,first_frame=value)
        self.assertFalse(list(self.folder.iterdir()))

    def test_studio_export_selection_vfr_and_cancel(self):
        t = self.t
        t.times = np.array([0,.06,.09,.13,.20,.28,.35,.4,.48])
        t.meta.update(source_last_duration_seconds=.06,source_first_frame=13)
        state = dict(motion=False,yaw=0,pitch=0,roll=0,zoom=1.)
        job = workflow.Export(self.e,api,t,state,None,13,1,4,2,workflow.ALEMBIC,
                              self.folder,"测试")
        def cancel(i,n,_):
            if i > n//2: raise workflow.Cancelled()
        with self.assertRaises(workflow.Cancelled):
            job.run(cancel)
        self.assertFalse(list(self.folder.iterdir()))
        dest = job.run(lambda *a:None)
        report = json.loads((dest/"replay.json").read_text("utf-8"))
        self.assertEqual(report["first_frame_1based"],15)
        self.assertEqual(report["last_frame_1based"],18)
        self.assertEqual(report["verified_samples"],4)
        self.assertAlmostEqual(report["duration_s"],.22)
        self.assertAlmostEqual(report["last_hold_s"],.08)
