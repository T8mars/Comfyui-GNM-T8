import copy
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tools.verify_markers import compare,probe


class AudioMarkers(unittest.TestCase):
    def test_signed_edges_and_tail(self):
        x=dict(fps=10,rate=48000,seconds=20,first_audio_sample=0,end_audio_sample=20*48000,
               pulses_samples=[[19200,28799],[499200,508799]])
        y=copy.deepcopy(x)
        y['pulses_samples'][0][0]-=24
        y['pulses_samples'][1][1]+=48
        result=compare(x,y)
        self.assertEqual((result['max_abs_ms'],result['first_ms'],result['last_ms']),(1,-.5,1))
        y['pulses_samples'][1][1]+=4800
        with self.assertRaises(ValueError):
            compare(x,y)
        y=copy.deepcopy(x)
        y['end_audio_sample']-=12000
        with self.assertRaises(ValueError):
            compare(x,y)
        y['pulses_samples'].pop()
        with self.assertRaises(ValueError):
            compare(x,y)

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg is needed to create an AAC fixture')
    def test_real_mono_timing(self):
        from tools.benchmark_long import prepare
        sample=Path(__file__).resolve().parents[1]/'examples/First-Take/source.mp4'
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'source.mp4'
            q=Path(folder)/'roundtrip.mp4'
            prepare(sample,p,2)
            subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-i',str(p),'-c:v','copy',
                            '-c:a','aac','-b:a','192k',str(q)],check=True,timeout=60)
            observed=compare(probe(p),probe(q))
            self.assertEqual(observed['markers'],3)
            self.assertLess(observed['max_abs_ms'],10)
