"""Portable Live2D timer companion and Studio export integration."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from desktop.live_clock import MotionClock,write_clocks
from tools.validate_formats_live2d import read_clock
from desktop import workflow
from gnmstudio import api
from test_animation import curves,take


def rows(path):
    with path.open(encoding='utf8',newline='') as fp:
        return list(csv.DictReader(fp))


class MotionClockTests(unittest.TestCase):
    def test_reject_bad_or_reversed_intervals_and_seek_forward(self):
        clk=MotionClock()
        self.assertEqual(clk.step(0),0.)
        self.assertAlmostEqual(clk.step(.31),.31)
        self.assertEqual(clk.step(.31),0.)
        for bad in (-1,.30,float('inf'),float('nan'),1.e40):
            with self.assertRaises(ValueError):
                clk.step(bad)
        clk.step(9.125)
        self.assertEqual(clk.seconds,9.125)

    def test_clock_follows_variable_frame_times_and_part_boundaries(self):
        n=2050
        c=curves(n)
        c['times']=1.5+np.r_[0.,np.cumsum(np.resize([.04,.05,.041,.037,.029,.032],n-1))]
        c['source_last_duration_seconds']=.069
        c['shots'][450:]=1
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            api.save_live2d(folder/'performance.motion3.json',c,split_long=True)
            stats=write_clocks(folder,c,51)
            parts=folder/'performance_segments'
            index=json.loads((parts/'index.json').read_text('utf8'))
            self.assertEqual(stats['segments'],5)
            self.assertEqual(stats['frame_rows'],2050)
            self.assertAlmostEqual(stats['end_s'],78.289)
            def check(path,start,stop):
                ticks=rows(path)
                self.assertEqual(ticks[-1]['event'],'end')
                self.assertEqual(ticks[-1]['frame_1based'],'')
                self.assertEqual([int(r['frame_1based']) for r in ticks[:-1]],list(range(start+51,stop+51)))
                self.assertTrue(all(r['event']=='frame' for r in ticks[:-1]))
                positions=np.array([r['elapsed_s'] for r in ticks],np.float64)
                dt=np.array([r['delta_s_float32'] for r in ticks],np.float32)
                np.testing.assert_array_equal(np.cumsum(dt,dtype=np.float32),positions.astype(np.float32))
                np.testing.assert_array_equal(np.array([r['clock_s_float32'] for r in ticks],np.float32),
                                              positions.astype(np.float32))
                self.assertEqual(dt[0],0.)
                self.assertTrue((dt[1:]>0).all())
                self.assertAlmostEqual(positions[-1]-positions[-2],.069 if stop==n else c['times'][stop]-c['times'][stop-1])
                return positions
            times=check(folder/stats['file'],0,n)
            motion=folder/'performance.motion3.json'
            info=json.loads(motion.read_text('utf8'))
            knots=np.array(info['Curves'][0]['Segments'][0::3])
            corrected,extra=read_clock(motion,knots)
            self.assertEqual(len(corrected),n+1)
            self.assertEqual(len(extra),1)
            with self.assertRaises(ValueError):
                read_clock(motion,knots[:-1])
            broken=(folder/stats['file']).read_text('utf8').replace('frame,51,0,0,0','frame,51,0,1,0')
            (folder/stats['file']).write_text(broken,'utf8')
            with self.assertRaises(ValueError):
                read_clock(motion,knots)
            naive=np.cumsum(np.diff(times).astype('f'),dtype='f')
            self.assertGreater(np.max(abs(naive-times[1:])),.00001)
            for i,p in enumerate(index['segments'],1):
                start,stop=p['first_frame_1based']-1,p['last_frame_1based']
                clip=check(parts/f'part_{i:04d}.clock.csv',start,stop)
                np.testing.assert_allclose(clip+p['start_s'],times[start:stop+1],rtol=0,atol=1.e-10)

    def test_export_and_cancelling_companion_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip=take(10)
            state=dict(yaw=0,pitch=0,roll=0,zoom=1.,motion=False)
            job=workflow.Export(None,api,clip,state,None,40,1,6,2,'Live2D 动作 · 实验',Path(tmp),'clock',curves(6))
            def cancel(i,n,message):
                if '播放时钟' in message:raise workflow.Cancelled()
            with self.assertRaises(workflow.Cancelled):
                job.run(cancel)
            self.assertFalse(list(Path(tmp).iterdir()))
            final=job.run(lambda *a: None)
            manifest=json.loads((final/'manifest.json').read_text('utf8'))
            data=rows(final/manifest['live2d_clock']['file'])
            self.assertEqual(len(data),7)
            self.assertEqual(int(data[0]['frame_1based']),42)
            self.assertEqual(int(data[-2]['frame_1based']),47)
            self.assertFalse((final/'performance_segments').exists())
