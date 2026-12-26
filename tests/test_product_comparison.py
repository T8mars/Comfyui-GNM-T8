"""Numerical audit checks shared by the dual-interpreter test."""
import unittest
import numpy as np
from tools.compare_products import differences


class ProductComparison(unittest.TestCase):
    def test_names_indices_and_bytes(self):
        a={'names':['left','right'],'rgb':np.array([0,240,255],dtype='uint8'),'mesh':np.array([12,14],np.int32)}
        b={**a,'rgb':np.array([255,240,0],dtype='uint8'),'mesh':np.array([12,14],np.int64)}
        result=differences(a,b)
        self.assertEqual(set(result),{'rgb','mesh'})
        self.assertEqual(result['rgb']['maximum'],255)
        self.assertEqual(result['rgb']['count'],2)
        self.assertEqual(result['mesh']['count'],0)

    def test_fail_on_misalignment(self):
        a={'x':[0,1],'names':['a','b']}
        for b in ({'x':[0,1]}, {**a,'x':[0]}, {**a,'x':[0,np.nan]}, {**a,'names':['b','a']}):
            with self.assertRaises(ValueError):
                differences(a,b)
