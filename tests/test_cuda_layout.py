"""CUDA model upload alignment and byte preservation. No device needed."""
from importlib.util import find_spec
import mmap
import os
from pathlib import Path
import unittest

import numpy as np


HAS_LITERT=find_spec('ai_edge_litert') is not None
ROOT=Path(__file__).resolve().parents[1]
MODELS=Path(os.environ.get('GNM_TEST_MODELS',ROOT/'models'))


@unittest.skipUnless(HAS_LITERT,'requires LiteRT schema bindings')
class Weights(unittest.TestCase):
    def test_padding_changes_addresses_only_after_a_complete_tensor(self):
        from gnmstudio.cuda.graph import upload_layout
        raw=bytes(range(248))
        constants=[(4,8,2,False),(12,68,3,True),(68,76,4,False),(88,144,6,True),
                   (100,120,7,True),(172,216,8,True),(172,216,11,True)]
        for align in (4,16,128):
            table,addresses,cap=upload_layout(len(raw),list(reversed(constants)),align)
            self.assertTrue(table.flags.c_contiguous)
            self.assertEqual(table.dtype,np.uint64)
            self.assertEqual(table.shape[1],3)
            dest=bytearray(cap)
            pos=end=0
            for row in table:
                src,target,size=map(int,row)
                self.assertEqual(src,pos)
                self.assertGreaterEqual(target,end)
                dest[target:target+size]=raw[src:src+size]
                end=target+size
                pos+=size
            self.assertEqual(end,cap)
            self.assertEqual(pos,len(raw))
            self.assertEqual(addresses[8],addresses[11])
            for a,b,i,needs in constants:
                j=4*addresses[i]
                self.assertEqual(dest[j:j+(b-a)],raw[a:b])
                if needs and i!=7:
                    self.assertEqual(j%align,0)
            if align==4:
                self.assertEqual(dest,raw)
                self.assertEqual(table.tolist(),[[0,0,len(raw)]])

    def test_invalid_constants_are_rejected(self):
        from gnmstudio.cuda.graph import upload_layout
        for start,stop in ((-4,8),(1,8),(4,4),(16,8),(8,17)):
            self.assertRaises(ValueError,upload_layout,16,[(start,stop,0,True)])
        self.assertRaises(ValueError,upload_layout,16,[],3)

    @unittest.skipUnless(os.environ.get('GNM_TEST_CUDA')=='1','verified local models required')
    def test_all_large_v4_transformer_weights_reach_the_vector_path(self):
        from gnmstudio import assets
        from gnmstudio.cuda.graph import Plan,signatures,schema
        for name,expected in (('large',207),('gmr',239)):
            path=assets.resolve(MODELS,name)/'model.tflite'
            with path.open('rb') as src,mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ) as data:
                model=schema.Model.GetRootAs(data,0)
                for signature in signatures(model).values():
                    plan=Plan(model,data,signature)
                    self.assertEqual(int(plan.upload[:,2].sum()),len(data))
                    self.assertLess(int(plan.upload[-1,1])-int(plan.upload[-1,0]),65536)
                    cmd=plan.commands
                    dense=cmd[(cmd[:,0]==26)&(cmd[:,7]>=1024)&(cmd[:,8]>=1024)&(cmd[:,4]>=0)]
                    self.assertEqual(len(dense),expected)
                    self.assertTrue((dense[:,2:4]%4==0).all())
                    self.assertTrue((dense[:,7]%64==0).all())
                    self.assertTrue((dense[:,8]%32==0).all())
                    self.assertTrue((dense[:,9]==1).all())
                    self.assertTrue((dense[:,12]==0).all())
                    self.assertTrue((dense[:,13]==1).all())
                    self.assertTrue((dense[:,14]==0).all())
