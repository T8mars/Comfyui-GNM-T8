"""Device recommendation is explicit, repeatable, and cannot swallow cancellation."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from gnmstudio import api,device_benchmark


ROOT=Path(__file__).resolve().parents[1]


class Fake:
    created=[]
    fail=False
    delta=0.
    def __init__(self,roots,device,threads,**kwargs):
        self.device=device
        self.closed=False
        self.threads=threads or 8
        self.created.append(self)

    def close(self):
        self.closed=True

    def analyze(self,images,mode,fps,progress):
        n=len(images)
        progress(0,n,'开始')
        if self.device=='cuda' and self.fail:
            raise RuntimeError('driver unavailable')
        t=api.blank(n,32,32,fps,mode)
        t.valid[:]=True
        t.shots[3:]=1
        q=api.initialize(t,np.eye(3))
        if self.device=='cuda':
            q.translation[:,0]+=self.delta
        progress(n,n,'三维预测')
        return t,q

    def curves(self,t):
        x=np.arange(len(t))
        return dict(names=['eyes_closed_l','eyes_closed_r','jaw_drop','lips_toward'],
                    values=np.column_stack((x*x,x,1-x,np.ones(len(t))))*.01)

    def mesh(self,t,i):
        return np.tile(t.translation[i],(20,1)),None


class BenchContracts(unittest.TestCase):
    def setUp(self):
        Fake.created=[]
        Fake.fail=False
        Fake.delta=.0001
        p=patch('gnmstudio.api.Engine',Fake)
        p.start()
        self.addCleanup(p.stop)
        self.frames=[None]*6

    def run_with_clocks(self, t):
        with patch.object(device_benchmark,'perf_counter',side_effect=sum(([0,x] for x in [12,10,9,100,13,*t]),[])):
            return api.benchmark_device('.',self.frames,threads=4)

    def test_median_gate_and_finally(self):
        result=self.run_with_clocks([8,9,5])
        self.assertEqual(result['recommended'],'cuda')
        self.assertEqual(result['cpu_hot_s'],10)
        self.assertEqual(result['speedup'],1.25)
        self.assertAlmostEqual(result['vertex_max_mm'],.1,6)
        self.assertEqual(result['peaks_checked'],6)
        self.assertEqual(result['threads'],4)
        self.assertTrue(all(x.closed for x in Fake.created))
        self.assertEqual([x.device for x in Fake.created],['cpu','cuda','cpu'])
        self.assertEqual(self.run_with_clocks([9,9,6])['recommended'],'cpu')
        Fake.delta=.00051
        self.assertEqual(self.run_with_clocks([3,3,3])['recommended'],'cpu')
        self.assertTrue(all(x.closed for x in Fake.created))

    def test_broken_gpu_still_reports_cpu(self):
        Fake.fail=True
        r=api.benchmark_device('.',self.frames)
        self.assertEqual(r['recommended'],'cpu')
        self.assertIn('driver unavailable',r['reason'])
        self.assertIsNotNone(r['cpu_hot_s'])
        self.assertIsNone(r['cuda_hot_s'])
        self.assertTrue(all(x.closed for x in Fake.created))

    def test_cancellation_propagates_in_both_engines_and_checks(self):
        class UserCancel(Exception): pass
        seen=[]
        def stop(i,n,msg):
            seen.append(i)
            if i>=trigger: raise UserCancel()
        for trigger in (0,8*len(self.frames),8*len(self.frames)+1,16*len(self.frames)+1,17*len(self.frames)):
            seen.clear()
            with self.assertRaises(UserCancel):
                api.benchmark_device('.',self.frames,progress=stop)
            self.assertEqual(seen,sorted(seen))
            self.assertTrue(all(x.closed for x in Fake.created))

    def test_quality_and_repeatability_have_priority(self):
        r=self.run_with_clocks([1,1,1])
        for key,value in dict(observations_match=False,repeatable=False,valid=2,openxr_max=.006,
                              peak_shift=2,vertex_max_mm=.501).items():
            self.assertEqual(device_benchmark._decision(dict(r,**{key:value}))[0],'cpu')


@unittest.skipUnless(os.environ.get('GNM_TEST_DEVICE_BENCH')=='1','slow, real CPU and CUDA')
class BenchLive(unittest.TestCase):
    def test_real_local_sample(self):
        from desktop.workflow import Media
        m=Media([ROOT/'examples/First-Take/source.mp4'])
        self.addCleanup(m.close)
        seen=[]
        row=api.benchmark_device(os.environ.get('GNM_TEST_MODELS',ROOT/'models'),
                                 list(m[96:104]),m.fps,progress=lambda i,n,s:seen.append((i,n)))
        self.assertEqual(row['valid'],8)
        self.assertEqual(row['aligned'],8)
        self.assertTrue(row['repeatable'])
        self.assertTrue(row['observations_match'])
        self.assertLessEqual(row['vertex_max_mm'],.5)
        self.assertLessEqual(row['openxr_max'],.005)
        self.assertLessEqual(row['peak_shift'],1)
        self.assertEqual(row['recommended'],'cuda' if row['speedup']>=1.25 else 'cpu')
        self.assertEqual(seen,sorted(seen))
        self.assertEqual(seen[-1],(8*17,8*17))
