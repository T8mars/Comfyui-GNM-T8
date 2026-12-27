"""Offline path tracer and export transaction regressions."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from desktop import workflow as wf, quality as q
from gnmstudio import api

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT/"examples/First-Take"
MODELS = Path(os.environ.get("GNM_TEST_MODELS", ROOT/"models"))
REAL = (SAMPLE/"take.npz").is_file() and (MODELS/"v4_0/shape/gnm_head.npz").is_file()
TRACE = REAL and (q.runtime()/"manifest.json").is_file()


def progress(*args):
    pass


def export(folder, engine, take, mode, **opts):
    state = dict(view="原图", size="原始画幅", quality_render=q.options(opts),
                 yaw=0, pitch=0, roll=0, zoom=1, light=-42, motion=False)
    return wf.Export(engine, api, take, state, None, 3, 0, 1, 0, mode, str(folder), "离线 精渲")


class QualityLogic(unittest.TestCase):
    def test_gap_summary_matches_actual_edited_validity(self):
        tr = api.blank(21,80,64,24.,"video")
        tr.valid[[0,1,3,5,8,10,13,17,18]] = True
        tr.shots[10:] = 1
        take = api.initialize(tr,np.eye(3))
        for gap in (0,1,2,3,4,12):
            edited = api.edit(take,gap=gap)
            for i in range(len(take)):
                for j in range(i,len(take)):
                    self.assertEqual(q.valid_range(take,i,j,gap),edited.valid[i:j+1].all(),(i,j,gap))
                    holes = np.flatnonzero(~edited.valid[i:j+1])
                    expected = i + int(holes[0]) if len(holes) else None
                    self.assertEqual(q.unresolved_frame(take,i,j,gap),expected,(i,j,gap))
        take.mode="batch"
        self.assertFalse(q.valid_range(take,2,2,2))

    def test_safe_settings(self):
        for wrong in (True, {"spp":1.}, {"spp":True}, {"spp":2**24}, {"backend":"local.dll"},
                      {"exr":"no"}, {"material":[]}, {"cache":"."}, [1], "bad"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                q.options(wrong)
        self.assertEqual(q.options({"material":"celadon"})["spp"],64)
        self.assertEqual(q.DEFAULT["material"],"porcelain")

    def test_transparency_divides_premultiplied_linear_light(self):
        full = np.array([.25,.5,.75,1],np.float32)
        img = np.array([[full,full/4,full*0]],np.float32)
        rgba = q.display(img,True)
        np.testing.assert_array_equal(rgba[0,0,:3],rgba[0,1,:3])
        np.testing.assert_array_equal(rgba[0,:,3],[255,64,0])
        np.testing.assert_array_equal(rgba[0,2],[0,0,0,0])
        preview = q.display(img)
        np.testing.assert_array_equal(rgba[0,0,:3],preview[0,0])
        self.assertTrue(np.all(preview[0,2] > 0))

    def test_projected_principal_point_and_skew_with_letterbox(self):
        take = api.blank(1,200,100)
        take.K = np.array([[[123.,8.,89.],[0.,190.,48.],[0.,0.,1.]]])
        a = q.projection(take,0,400,400)
        np.testing.assert_allclose(a, [[246,16,178],[0,380,196],[0,0,1]])

    def test_missing_component_does_not_leave_partial_outputs(self):
        tr = api.blank(2,80,64)
        tr.valid[:] = True
        with TemporaryDirectory() as tmp, patch.object(q, "runtime",return_value=Path(tmp)):
            for mode in q.MODES:
                with self.assertRaisesRegex(q.RenderError,"缺少"):
                    export(tmp,None,tr,mode).run(progress)
            tr.valid[1] = False
            with self.assertRaisesRegex(ValueError,"无效帧"):
                export(tmp,None,tr,q.MOVIE).run(progress)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_altered_renderer_manifest_rejected(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"manifest.json").write_text('{"files":{}}')
            with self.assertRaisesRegex(q.RenderError,"清单"):
                q.verify(path)


@unittest.skipUnless(TRACE, "requires optional renderer and local validation models")
class QualityReal(unittest.TestCase):
    def setUp(self):
        self.engine=api.Engine(MODELS,device="cpu",threads=6)
        self.addCleanup(self.engine.close)
        tmp=TemporaryDirectory(prefix="GNM 作品 ")
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.take=api.load_take(SAMPLE/"take.npz").slice(15,17)

    def test_llvm_auto_fallback_and_premultiplied_exr(self):
        original=q.Session.__enter__
        def simulated(session):
            if session.config["backend"]=="cuda":
                raise q.RenderError("test: unavailable device")
            return original(session)
        with patch.object(q.Session,"__enter__",simulated):
            result=export(self.folder,self.engine,self.take,q.STILL,spp=16,exr=True).run(progress)
        meta=json.loads((result/"manifest.json").read_text("utf8"))
        self.assertEqual(meta["quality_render"]["actual"],"llvm")
        self.assertEqual(meta["quality_render"]["fallback"],"CUDA → LLVM")
        self.assertNotIn("view",meta["controls"])
        self.assertEqual((result/"beauty.exr").read_bytes()[:4],bytes.fromhex("762f3101"))
        self.assertEqual({p.name for p in result.iterdir()},
                         {"preview.png","transparent.png","beauty.exr","manifest.json"})
        with Image.open(result/"transparent.png") as im:
            alpha=np.asarray(im)[:,:,3]
        m=alpha>=128
        _,mask=self.engine.render(self.take,0,mode="mask")
        self.assertGreater(np.count_nonzero(m & (mask>.5))/np.count_nonzero(m | (mask>.5)),.998)

    def test_child_cancellation_closes_and_removes_work(self):
        children=[]
        original=q.Session.__enter__
        def start(session):
            result=original(session)
            children.append(session)
            return result
        def stop(i,n,label):
            if children and i>0:
                raise wf.Cancelled("test")
        with patch.object(q.Session,"__enter__",start),self.assertRaises(wf.Cancelled):
            export(self.folder,self.engine,self.take,q.SEQUENCE,backend="llvm",spp=16).run(stop)
        self.assertEqual(len(children),1)
        self.assertIsNotNone(children[0].proc.poll())
        self.assertIsNone(children[0].block)
        self.assertFalse(children[0].reader.is_alive())
        self.assertFalse(list(self.folder.iterdir()))

    @unittest.skipUnless(os.environ.get("GNM_TEST_CUDA")=="1","requires Windows CUDA")
    def test_cuda_llvm_same_seed_and_sequence(self):
        device=[]
        for backend in ("llvm","cuda"):
            path=export(self.folder,self.engine,self.take,q.SEQUENCE,backend=backend,spp=16).run(progress)
            self.assertEqual([i.name for i in sorted(path.glob("*.png"))],["frame_000004.png","frame_000005.png"])
            with Image.open(path/"frame_000004.png") as im:
                device.append(np.asarray(im).astype(np.int16))
        error=np.abs(device[0]-device[1])
        self.assertLess(float(error.mean()),.02)
        self.assertEqual(float(np.percentile(error,99)),0.)
