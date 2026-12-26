"""Local-only model discovery, verified partial downloads and variable-rate video."""
from pathlib import Path
import hashlib
import io
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from desktop import workflow
from gnmstudio import assets


class LocalModels(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)/'本地 模型'
        self.other = Path(temp.name)/'另一个根目录'
        self.values = {'metadata.json': b'{"schema":1}', 'model.tflite': b'model-bytes'}
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in self.values.items()}
        checks = patch.dict(assets.MANIFEST['small'], checks=hashes)
        checks.start()
        self.addCleanup(checks.stop)
        deny = patch.object(assets.urllib.request, 'urlopen', side_effect=AssertionError('unexpected request'))
        self.urlopen = deny.start()
        self.addCleanup(deny.stop)

    def add(self, root, *names, rel='v4_0/glr/edge_xxs'):
        p = root/rel
        p.mkdir(parents=True, exist_ok=True)
        for name in names or self.values:
            (p/name).write_bytes(self.values[name])
        return p

    @staticmethod
    def response(payload):
        stream = io.BytesIO(payload)
        stream.headers = {'Content-Length': str(len(payload))}
        return stream

    def test_complete_copy_takes_precedence_over_partial(self):
        partial = self.add(self.root, 'metadata.json')
        alt = self.add(self.other, rel='google/glr-v4/v4_0/tflite/glr_head_small')
        roots = [self.root, self.other]
        self.assertEqual(assets.resolve(roots, 'small'), alt)
        self.assertEqual(assets.resolve(alt, 'small'), alt)
        assets.download(roots, 'small')
        self.assertFalse((partial/'model.tflite').exists())
        self.urlopen.assert_not_called()

    def test_complementary_files_do_not_trigger_network(self):
        here = self.add(self.root, 'metadata.json')
        there = self.add(self.other, 'model.tflite')
        assets.download([self.root, self.other], 'small')
        self.assertEqual(assets.resolve(self.root, 'small'), here)
        self.assertEqual((here/'model.tflite').read_bytes(), (there/'model.tflite').read_bytes())
        self.urlopen.assert_not_called()

    def test_partial_local_network_stub_only_missing_object(self):
        p = self.add(self.root, 'model.tflite')
        self.urlopen.side_effect = lambda url, timeout: self.response(self.values['metadata.json'])
        assets.download(self.root/'v4_0', 'small')
        self.assertEqual(assets.resolve(p, 'small'), p)
        self.assertEqual(self.urlopen.call_count, 1)
        self.assertTrue(self.urlopen.call_args.args[0].endswith('/metadata.json'))
        assets.download(self.root, 'small')
        self.assertEqual(self.urlopen.call_count, 1)

    def test_cancel_invalid_bytes_and_restart(self):
        p = self.add(self.root, 'model.tflite')
        self.urlopen.side_effect = lambda url, timeout: self.response(b'corrupt')
        self.assertRaises(ValueError, assets.download, self.root, 'small')
        self.assertFalse((p/'metadata.json').exists())
        self.urlopen.side_effect = lambda url, timeout: self.response(self.values['metadata.json'])
        def cancel(done, total, msg):
            if done > 0:
                raise workflow.Cancelled()
        self.assertRaises(workflow.Cancelled, assets.download, self.root, 'small', cancel)
        self.assertFalse((p/'metadata.json').exists())
        self.assertEqual(list(x for x in p.iterdir() if x.is_dir()), [])
        assets.download(self.root, 'small')
        self.assertEqual(assets.resolve(self.root, 'small'), p)

    def test_cache_and_version_aware_path_resolution(self):
        p = self.add(self.root)
        key = assets.fingerprint(self.root, 'small')
        (p/'model.tflite').write_bytes(b'wrong-version')
        self.assertNotEqual(assets.fingerprint(self.root, 'small'), key)
        self.assertRaises(ValueError, assets.download, self.root, 'small')
        self.assertIn('校验失败', assets.report(self.root, True))
        self.urlopen.assert_not_called()
        self.assertEqual((p/'model.tflite').read_bytes(), b'wrong-version')

    def test_direct_vit_large_is_unambiguous(self):
        glr = self.add(self.root, rel='v4_0/glr/vit_large')
        gmr = self.add(self.root, rel='v4_0/gmr/vit_large')
        self.assertEqual(assets.resolve(glr, 'large', False), glr)
        self.assertEqual(assets.resolve(gmr, 'gmr', False), gmr)
        self.assertRaises(FileNotFoundError, assets.resolve, glr, 'gmr', False)
        self.assertRaises(FileNotFoundError, assets.resolve, gmr, 'large', False)

    def test_readonly_snapshot_discovery(self):
        p = self.add(self.root, 'metadata.json',
                     rel='hub/models--google--glr-v4/snapshots/xyz/v4_0/tflite/glr_head_small')
        self.assertRaises(FileNotFoundError, assets.download, self.root, 'small')
        self.assertRaises(ValueError, assets.download, p.parents[2], 'large')
        (p/'model.tflite').write_bytes(self.values['model.tflite'])
        self.assertEqual(assets.resolve(self.root, 'small'), p)
        self.urlopen.assert_not_called()


@unittest.skipUnless(shutil.which('ffmpeg'), 'local FFmpeg required')
class ConstantRate(unittest.TestCase):
    def test_real_variable_rate_conversion_and_cancel(self):
        import av
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            video = base/'可变 帧率.mp4'
            output = base/'结果'
            # Original 24 fps. In the second second, keep every other frame.
            subprocess.run([workflow.ffmpeg(), '-nostdin', '-v', 'error', '-f', 'lavfi',
                            '-i', 'testsrc2=size=120x88:duration=2:rate=24',
                            '-f', 'lavfi', '-i', 'sine=frequency=440:duration=2',
                            '-vf', r'select=lt(n\,24)+not(mod(n\,2))', '-vsync', 'vfr',
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(video)],
                           check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            with av.open(str(video)) as c:
                pts = [f.pts for f in c.decode(video=0)]
            self.assertEqual(len(pts), 36)
            self.assertEqual(len(set(b-a for a, b in zip(pts, pts[1:]))), 2)
            self.assertTrue(workflow.variable_timing(video, 18))
            source_bytes = video.read_bytes()
            def cancel(done, total, msg):
                if '转换' in msg or '编码' in msg:
                    raise workflow.Cancelled()
            self.assertRaises(workflow.Cancelled, workflow.convert_video, video, output, 30, cancel)
            self.assertFalse(output.exists() and list(output.iterdir()))
            self.assertRaises(ValueError, workflow.convert_video, video, output, '1/0', cancel)
            path = workflow.convert_video(video, output, '30000/1001', lambda *_: None)
            with av.open(str(path)) as c:
                self.assertEqual(len(c.streams.audio), 1)
                self.assertEqual(str(c.streams.video[0].average_rate), '30000/1001')
                pts = [f.pts for f in c.decode(video=0)]
            self.assertGreaterEqual(len(pts), 58)
            self.assertEqual(len(set(b-a for a, b in zip(pts, pts[1:]))), 1)
            self.assertFalse(workflow.variable_timing(path, 30000/1001))
            with av.open(str(path)) as c:
                self.assertGreater(sum(f.samples for f in c.decode(audio=0)), 80000)
            self.assertEqual(video.read_bytes(), source_bytes)
