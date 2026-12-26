"""Shot-wise checks for the calibration report, no models required."""
from types import SimpleNamespace
import unittest

import numpy as np

from gnmstudio.takes import blank, initialize
from tools.compare_curves import compare


class CurveComparison(unittest.TestCase):
    def setUp(self):
        self.a, self.b = (initialize(blank(8,320,320,25),np.eye(3)) for _ in range(2))
        for take in (self.a,self.b):
            take.valid[:] = True
            take.shots[4:] = 1
            take.times[6:] += .017
            take.meta['source_first_frame'] = 135
        self.x = np.zeros((8,68))
        self.y = self.x.copy()
        names = list(map(str,range(68)))
        self.one = dict(values=self.x,names=names)
        self.two = dict(values=self.y,names=names.copy())
        self.engine = SimpleNamespace(curves=lambda take:self.one if take is self.a else self.two)

    def measure(self,threshold=.001):
        return compare(self.engine,self.a,self.b,threshold)

    def test_two_shots_variable_times_tied_peaks_and_flat_curves(self):
        self.x[[1,6],0] = 1
        self.y[[2,3,5],0] = .5
        self.y[3,1] = .0001
        result = self.measure()
        self.assertEqual(result['intervals'],[0,4,8])
        self.assertEqual(result['first_frame'],135)
        row = result['channels']['0']
        self.assertEqual(row['worst_frame'],1)
        self.assertAlmostEqual(row['rmse'],(2.75/8)**.5)
        self.assertAlmostEqual(row['mean_abs'],3.5/8)
        first,last = row['peaks']
        self.assertEqual((first['shift_frames'],last['shift_frames']),(1,-1))
        self.assertAlmostEqual(first['shift_ms'],40)
        self.assertAlmostEqual(last['shift_ms'],-57)
        self.assertEqual(first['value_difference_at_reference_peak'],-1)
        self.assertEqual(result['channels']['1']['peaks'],[None,None])

    def test_disjoint_missing_frames_and_mismatching_shots(self):
        self.a.valid[[2,3,5]] = False
        self.b.valid[[1,6]] = False
        self.b.shots[3] = 1
        self.y[5,1] = 42
        self.x[[0,4],1] = .1
        self.y[[0,7],1] = .2
        result = self.measure()
        self.assertEqual((result['compared'],result['valid_mismatches'],result['shot_mismatches']),(3,5,1))
        row = result['channels']['1']
        self.assertAlmostEqual(row['max_abs'],.2)
        self.assertEqual(row['worst_frame'],7)
        self.assertIsNone(row['peaks'][0])
        self.assertEqual(row['peaks'][1]['shift_frames'],3)
        self.b.valid[:] = False
        with self.assertRaises(ValueError):
            self.measure()

    def test_reject_timing_errors_and_bad_threshold(self):
        for bad in (0,-.1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                self.measure(bad)
        self.b.meta['source_first_frame'] += 1
        with self.assertRaises(ValueError):
            self.measure()
        self.b.meta['source_first_frame'] -= 1
        self.b.times[3] += .002
        with self.assertRaises(ValueError):
            self.measure()

    def test_reject_disordered_or_nonfinite_channels(self):
        self.two['names'].reverse()
        with self.assertRaises(ValueError):
            self.measure()
        self.two['names'].reverse()
        self.y[4,2] = np.nan
        with self.assertRaises(ValueError):
            self.measure()
        self.two['values'] = self.x[:,1:]
        with self.assertRaises(ValueError):
            self.measure()
