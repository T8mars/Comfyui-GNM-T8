"""Independent shot refit, quality diagnostics, and Studio navigation."""
import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import Canvas,ttk
from unittest import TestCase
from unittest.mock import Mock,patch

import numpy as np

from desktop import fit_review as fr, shot_fit as sf, workflow as wf
from gnmstudio import api, takes
from test_ui import TkSession, take, invoke, descendants


def simulated(item, steps=250, fast_video=False, progress=None):
    output=copy.deepcopy(item)
    output.expression[:,0]+=steps
    result=dict(solver="compact_video" if fast_video else "full", first=0,last=len(item)-1,
                optimized=len(item),executed_steps=steps*2,scenario="single_person_video")
    output.meta["refinement"]=dict(steps=steps,executed_steps=steps*2,backend="test",segments=[result],
                                   unchanged_frames=[],fast_video=fast_video,fast_video_requested=fast_video)
    return output


class FitShot(TestCase):
    def test_runs_against_reference_preserves_other_shot_and_local_budget(self):
        t=take()
        engine=Mock()
        engine.refine.side_effect=simulated
        original=copy.deepcopy(t)
        x,bounds=sf.run(engine,t,None,5,250,True,Mock())
        self.assertEqual(bounds,(4,8,4))
        self.assertEqual(x.meta["refinement"]["unchanged_frames"],[0,1,2,3])
        y,_=sf.run(engine,x,t,1,500,False,Mock())
        z,_=sf.run(engine,y,t,6,1000,True,Mock())
        for name in takes.SHAPES:
            np.testing.assert_array_equal(getattr(t,name),getattr(original,name))
            np.testing.assert_array_equal(getattr(x,name)[4:],getattr(y,name)[4:])
        np.testing.assert_array_equal(z.expression[:,0],np.array([500,501,502,503,1004,1005,1006,1007]))
        detail=z.meta["refinement"]
        self.assertEqual(detail["executed_steps"],3000)
        self.assertEqual(detail["last_executed_steps"],2000)
        self.assertFalse(detail["unchanged_frames"])
        self.assertEqual(z.slice(3,4).meta["refinement"]["executed_steps"],1000)
        repair=sf.for_repair(z,0,4)
        self.assertEqual(repair.meta["refinement"]["steps"],500)
        self.assertFalse(repair.meta["refinement"]["fast_video_requested"])
        self.assertEqual(z.meta["refinement"]["steps"],1000)
        with TemporaryDirectory() as directory:
            f=Path(directory)/"review.npz"
            api.save_take(f,z)
            self.assertEqual(api.load_take(f).meta["refinement"], detail)
        engine.track.assert_not_called()
        engine.predict.assert_not_called()

    def test_cancel_reject_unaligned_or_overlapping_record(self):
        t=take()
        e=Mock()
        e.refine.side_effect=simulated
        def cancel(i,n,label):
            if i==n:
                raise wf.Cancelled()
        with self.assertRaises(wf.Cancelled):
            sf.run(e,t,None,3,250,True,cancel)
        self.assertNotIn("refinement",t.meta)
        x=copy.deepcopy(t)
        x.points[2,3,1]+=1
        with self.assertRaises(ValueError):
            sf.run(e,t,x,2,250,False,Mock())
        x=simulated(t)
        with self.assertRaisesRegex(ValueError,"跨越"):
            sf.run(e,x,t,5,250,False,Mock())

    def test_reprojection_errors_and_csv_preserve_missing_values(self):
        a=take()
        b=copy.deepcopy(a)
        a.valid[4]=b.valid[4]=False
        a.interpolated[6]=True
        engine=Mock()
        engine.reprojection_errors.side_effect=(np.array([1,3,2,1,np.nan,3,np.nan,5]),
                                                np.array([3,1,6,3,np.nan,3,2,6]))
        data=fr.measure(engine,a,b,8,Mock())
        self.assertEqual(data.summary()["comparable"],6)
        self.assertEqual(data.summary()["increased"],1)
        self.assertEqual(data.order("误差最大").tolist()[:3],[7,1,5])
        self.assertEqual(data.order("误差增幅").tolist(),[1])
        self.assertEqual(data.order("缺失与无观测").tolist(),[4,6])
        self.assertEqual(fr.stats(np.array([np.nan]))["median_px"],None)
        with TemporaryDirectory() as directory:
            root=Path(directory)
            path=data.export(root,"sample",Mock())
            rows=list(csv.reader((path/"quality.csv").read_text("utf-8-sig").splitlines()))
            self.assertEqual(rows[5][:2],["13","2"])
            self.assertEqual(rows[5][3:],["未检测","","",""])
            self.assertEqual(rows[7][3],"插值帧")
            report=json.loads((path/"quality.json").read_text("utf8"))
            self.assertEqual(report["timeline_frames_1based"],[9,16])
            with self.assertRaises(wf.Cancelled):
                data.export(root,"sample",Mock(side_effect=wf.Cancelled()))
            self.assertEqual(list(root.iterdir()),[path])
        b.shots[-1]=2
        with self.assertRaises(ValueError):
            fr.measure(engine,a,b,8,Mock())


class FitPanel(TkSession):
    def test_refine_inspect_seek_export_revert(self):
        s=self.s
        t=take()
        s.replace(None,t)
        s.seek(6)
        self.wait()
        with patch.object(self.engine,"refine",side_effect=simulated):
            s.buttons["只精修本镜"].invoke()
            self.wait()
        self.assertIs(s.original_take,t)
        self.assertEqual(s.take.meta["refinement"]["unchanged_frames"],[0,1,2,3])
        self.assertIn("按镜头精修",s.analysis_summary())
        with patch.object(self.engine,"reprojection_errors",create=True,return_value=np.array([1,2,9,4,5,6,7,8.])):
            s.buttons["逐帧质检"].invoke()
            self.wait()
            pop=self.popup()
            tree=next(iter(descendants(pop,ttk.Treeview)))
            self.assertEqual(tree.selection(),("2",))
            chart = next(iter(descendants(pop, Canvas)))
            toggle = next(c for c in descendants(pop,ttk.Checkbutton) if c["text"]=="叠加初始解")
            before = len(chart.find_all())
            toggle.invoke()
            self.assertGreater(len(chart.find_all()),before)
            toggle.invoke()
            chart.event_generate("<Button-1>",x=1,y=2)
            self.root.update()
            self.assertEqual(tree.selection(),("0",))
            chart.event_generate("<B1-Motion>",x=chart.winfo_width()*5//16,y=5)
            self.root.update()
            self.assertEqual(tree.selection(),("2",))
            invoke(pop,"定位到所选帧")
            self.wait()
            self.assertEqual(s.frame,2)
            s.buttons["逐帧质检"].invoke()
            self.wait()
            invoke(self.popup(),"导出 CSV 与 JSON")
            self.wait()
        self.assertTrue((s.last_export/"quality.json").exists())
        s.buttons["退回初始解"].invoke()
        self.wait()
        self.assertIs(s.take,t)
