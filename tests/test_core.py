import json,struct,tempfile,unittest
from pathlib import Path
import numpy as np
from gnmstudio import api, assets
from gnmstudio.takes import blank,initialize

ROOT=Path(__file__).resolve().parents[1]

def fake(n=7):
    t=initialize(blank(n,320,256,30,'video'),api._camera(320,256))
    t.valid[:]=True
    t.identity[:,0]=np.arange(n)
    t.expression[:,2]=np.arange(n)*.1
    t.rotations[:,0,0]=np.pi
    t.translation[:,2]=.64
    return t

class CoreTests(unittest.TestCase):
    def test_atomic_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'表演 01.npz'
            t=fake()
            api.save_take(p,t)
            b=api.load_take(p)
            np.testing.assert_array_equal(t.expression,b.expression)
            self.assertEqual(t.meta,b.meta)
            invalid=fake()
            invalid.identity[0,0]=float("nan")
            with self.assertRaises(ValueError):api.save_take(p,invalid)
            self.assertEqual(len(api.load_take(p)),7)
    def test_mirror_retarget(self):
        t=fake()
        t.rotations[2,2]=[.3,.4,-.5]
        tgt=t.slice(2,3)
        a=api.edit(tgt,t,mirror=True)
        self.assertFalse(np.shares_memory(a.identity,t.identity))
        self.assertTrue((a.identity[:,0]==2).all())
        np.testing.assert_allclose(a.rotations[2,3],[.3,-.4,.5])
        b=api.edit(a,mirror=True)
        np.testing.assert_allclose(b.expression,t.expression,atol=2e-5)
    def test_fill_respects_cuts(self):
        t=fake()
        t.valid[[1,4]]=False
        t.shots[4:]=1
        t.rotations[0,0,0]=3.13
        t.rotations[2,0,0]=-3.13
        v=api.edit(t,gap=2,smooth=1)
        self.assertTrue(v.valid[1] and v.interpolated[1])
        self.assertFalse(v.valid[4])
        self.assertGreater(abs(v.rotations[1,0,0]),3.)
        self.assertFalse(t.valid[1])
    def test_missing_files_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'模型 A/v4_0/shape/gnm_head.npz'
            p.parent.mkdir(parents=True)
            a=api.fingerprint(p.parents[2],'shape')
            p.write_bytes(b'bad')
            b=api.fingerprint(p.parents[2],'shape')
            self.assertNotEqual(a,b)
            with self.assertRaises(ValueError): assets.resolve(p.parents[2],'head')
            with self.assertRaises(FileNotFoundError): assets.resolve(p.parents[2],'mapper')
    def test_no_mask_and_manual(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=api.Engine(tmp)
            im=np.zeros((1,120,120,3),'u1')
            t=e.track(im,mode='manual',masks=np.zeros((1,64,64)))
            self.assertFalse(t.valid[0])
            self.assertFalse(e.predict(im,t).valid[0])
            tr=e.track(im,mode='manual',box=(20,30,110,105))
            self.assertTrue(tr.valid[0])
            self.assertFalse(e._models)
    def test_invalid_overlay(self):
        t=fake()
        t.valid[0]=False
        im=np.ones((t.height,t.width,3),'u1')*42
        color,mask=api.Engine('.').render(t,0,'overlay',image=im)
        np.testing.assert_array_equal(color,im)
        self.assertFalse(mask.any())
    @unittest.skipUnless((ROOT/'models/v4_0/shape/gnm_head.npz').is_file(),'local model required')
    def test_real_exports(self):
        e=api.Engine(ROOT/'models')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            t=fake(4)
            c=e.curves(t)
            self.assertEqual(np.shape(c['values']),(4,68))
            api.save_live2d(p/'motion.motion3.json',c)
            motion=json.loads((p/'motion.motion3.json').read_text('utf8'))
            self.assertEqual(motion['Meta']['TotalSegmentCount'],44)
            self.assertEqual(len(motion['Curves']),11)
            api.save_animation(p/'motion.glb',e,t)
            buf=(p/'motion.glb').read_bytes()
            pre=struct.unpack_from('<4sIII4s',buf)
            self.assertEqual(pre[2],len(buf))
            doc=json.loads(buf[20:20+pre[3]])
            self.assertEqual(len(doc['meshes'][0]['primitives'][0]['targets']),3)
            self.assertEqual(doc['animations'][0]['channels'][0]['target']['path'],'weights')
            acc=doc['accessors'][doc['animations'][0]['samplers'][0]['output']]
            view=doc['bufferViews'][acc['bufferView']]
            weights=np.frombuffer(buf,dtype='<f4',offset=28+pre[3]+view['byteOffset'],count=acc['count']).reshape(4,3)
            np.testing.assert_array_equal(weights[1:],np.eye(3))
            self.assertFalse(weights[0].any())
            e.close()
