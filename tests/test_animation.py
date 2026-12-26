"""Runtime regressions for the motion3 and GLB writers, with no model downloads."""
from pathlib import Path
import json
import re
import struct
import tempfile
import unittest

import numpy as np

from gnmstudio import animation, takes


def curves(n=6):
    names = [base + '_' + side for base in
             ('eyes_closed', 'eyes_look_left', 'eyes_look_right', 'eyes_look_up',
              'eyes_look_down', 'outer_brow_raiser', 'brow_lowerer',
              'lip_corner_puller', 'lip_corner_depressor') for side in ('l', 'r')]
    names += ['jaw_drop']
    values = np.zeros((n, len(names)))
    rotations = np.zeros((n, 4, 3))
    rotations[:, 0, 0] = np.pi
    return dict(names=names, values=values, fps=30, valid=np.ones(n, dtype=bool),
                times=np.arange(n)/30 + 153.0, rotations=rotations, shots=np.zeros(n, dtype=int))


def take(n):
    t = takes.initialize(takes.blank(n, 320, 240, 30, 'video'), np.eye(3))
    t.valid[:] = True
    return t


class MeshEngine:
    def mesh(self, t, index=0):
        v = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1+index/4]], dtype='f')
        return v, np.array([[0, 1, 2]])


def unpack(path):
    glb = path.read_bytes()
    magic, version, length, size, kind = struct.unpack_from('<4sIII4s', glb)
    assert (magic, version, length, kind) == (b'glTF', 2, len(glb), b'JSON')
    doc = json.loads(glb[20:20+size])
    extent, kind = struct.unpack_from('<I4s', glb, 20+size)
    assert kind == b'BIN\x00' and len(glb) == 28+size+extent
    assert extent == doc['buffers'][0]['byteLength']

    def accessor(index):
        item = doc['accessors'][index]
        if 'sparse' in item:
            sparse = item['sparse']
            assert item['type'] == 'SCALAR' and 'bufferView' not in item
            def values(spec, dtype):
                view = doc['bufferViews'][spec['bufferView']]
                assert 'target' not in view
                return np.frombuffer(glb, dtype=dtype, count=sparse['count'],
                                     offset=28+size+view['byteOffset'])
            ids = values(sparse['indices'], '<u4')
            assert np.all(ids[1:] > ids[:-1])
            data = np.zeros(item['count'], '<f4')
            data[ids] = values(sparse['values'], '<f4')
            return data[:, None]
        view = doc['bufferViews'][item['bufferView']]
        assert view['byteOffset'] % 4 == 0
        dtype = {5125: '<u4', 5126: '<f4'}[item['componentType']]
        data = np.frombuffer(glb, dtype=dtype, count=view['byteLength']//4,
                             offset=28+size+view['byteOffset'])
        return data.reshape(item['count'], -1)
    return doc, accessor


class AnimationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / '表演 回读'
        self.path = self.folder / '表演.motion3.json'
        self.glb = self.folder / '头部.glb'

    def test_sdk_numbers_times_and_directions(self):
        c = curves()
        original = c['times'].copy()
        c['rotations'][1, 1, 1] = np.deg2rad(20)
        c['rotations'][2, 1, 0] = np.deg2rad(-20)
        c['rotations'][3, 1, 2] = np.deg2rad(-20)
        c['values'][1, c['names'].index('jaw_drop')] = 0.000001
        c['values'][2, c['names'].index('eyes_closed_l')] = .9
        c['values'][4, c['names'].index('eyes_look_left_l')] = .6
        c['values'][5, c['names'].index('eyes_look_up_l')] = .8
        animation.save_live2d(self.path, c)
        np.testing.assert_array_equal(c['times'], original)
        data = self.path.read_text(encoding='utf8')
        self.assertIsNone(re.search(r'\d[eE][+-]?\d', data))
        doc = json.loads(data)
        self.assertEqual(doc['Meta']['Duration'], .2)
        self.assertEqual(doc['Meta']['FadeInTime'], 0)
        self.assertEqual(doc['Meta']['FadeOutTime'], 0)
        self.assertEqual(doc['Meta']['TotalSegmentCount'], 66)
        channels = {line['Id']: line['Segments'][1::3] for line in doc['Curves']}
        for i, axis in enumerate('XYZ', 1):
            self.assertAlmostEqual(channels['ParamAngle'+axis][i], 20)
        self.assertAlmostEqual(channels['ParamEyeBallX'][4], .3)
        self.assertAlmostEqual(channels['ParamEyeBallY'][5], .4)
        self.assertAlmostEqual(channels['ParamEyeLOpen'][2], .1)
        self.assertAlmostEqual(channels['ParamEyeROpen'][2], 1)
        self.assertAlmostEqual(channels['ParamMouthOpenY'][1], .0000016, places=9)
        for line in doc['Curves']:
            pts = line['Segments']
            self.assertEqual(pts[-1], pts[-4])
            self.assertEqual(pts[0], 0)
            self.assertEqual(pts[-2], .2)

    def test_custom_ids_and_guarded_cuts(self):
        c = curves(450)
        c['shots'][300:] = 1
        c['fps'] = 30000/1001
        c['times'] = np.arange(450)/c['fps']
        c['values'][300:, c['names'].index('jaw_drop')] = .5
        animation.save_live2d(self.path, c, {'ParamMouthOpenY': dict(
            id='TestMouth', gain=-2., offset=1, min=-.4, max=.7)})
        doc = json.loads(self.path.read_text(encoding='utf8'))
        self.assertEqual(doc['Meta']['TotalSegmentCount'], 451 * 11)
        self.assertEqual(doc['Meta']['TotalPointCount'], 452 * 11)
        pts, = [line['Segments'] for line in doc['Curves'] if line['Id'] == 'TestMouth']
        self.assertEqual(pts[2::3].count(2), 1)
        times = np.array(pts[::3])
        values = np.array(pts[1::3])
        self.assertTrue((np.diff(times) > 0).all())
        self.assertAlmostEqual(times[301], c['times'][300])
        self.assertGreater(times[300], times[301] - .01 / c['fps'])
        self.assertLess(times[300], np.cumsum(np.full(300, 1/c['fps'], dtype='f'))[-1])
        np.testing.assert_allclose(values[299:302], [.7, -.4, -.4])

    def test_long_cut_follows_a_delayed_clock_and_bounds_the_offset(self):
        fps = 30000/1001
        t = np.arange(4097) / fps
        cuts = np.arange(100, 4096, 150)
        shots = np.searchsorted(cuts, np.arange(4096), side='right')
        clock = np.cumsum(np.diff(t).astype('f'))
        self.assertGreater(np.max((t[cuts]-clock[cuts-1])*fps), .15)
        guards = animation._cut_guards(t, shots)
        self.assertEqual(len(guards), len(cuts))
        for i in cuts:
            _, edge, _ = guards[i-1].split(',')
            self.assertLess(float(edge), min(t[i], clock[i-1]))
            self.assertGreaterEqual(float(edge), max(t[i]-.010, t[i]-.2/fps))

    def test_motion_parts_keep_boundaries_cuts_mapping_and_variable_times(self):
        c = curves(901)
        c['shots'][450:] = 1
        c['times'][450:] += .03
        c['times'][900:] += .006
        c['values'][450:900, -1] = .5
        progress = []
        animation.save_live2d(self.path, c, {'ParamMouthOpenY': dict(id='Mouth', gain=.5)},
                              lambda i, n, label: progress.append((i, n)), split_long=True)
        self.assertTrue(self.path.is_file())
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], (901*22, 901*22))
        parts = self.folder / '表演_segments'
        index = json.loads((parts / 'index.json').read_text())
        self.assertEqual(index['frames'], 901)
        rows = index['segments']
        self.assertEqual([r['first_frame_1based'] for r in rows], [1, 451, 901])
        self.assertEqual([r['last_frame_1based'] for r in rows], [450, 900, 901])
        duration = c['times'][-1] - c['times'][0] + 1/c['fps']
        self.assertAlmostEqual(index['duration_s'], duration)
        self.assertAlmostEqual(sum(x['duration_s'] for x in rows), duration)
        clips = [json.loads((parts / r['file']).read_text(encoding='utf8')) for r in rows]
        segments = []
        for i, doc in enumerate(clips):
            self.assertAlmostEqual(doc['Meta']['Duration'], rows[i]['duration_s'])
            s, = [x['Segments'] for x in doc['Curves'] if x['Id'] == 'Mouth']
            self.assertEqual(s[0], 0)
            self.assertAlmostEqual(s[-2], rows[i]['duration_s'])
            segments.append(s)
        self.assertEqual(segments[0][-6], 2)
        self.assertEqual(segments[0][-1], .4)
        self.assertEqual(segments[1][-1], 0)
        self.assertEqual(segments[1][-3], 0)
        for left, right in zip(segments, segments[1:]):
            self.assertEqual(left[-1], right[1])
        with self.assertRaises(FileExistsError):
            animation.save_live2d(self.path, c, split_long=True)

    def test_motion_part_cancellation_and_short_compatibility(self):
        animation.save_live2d(self.path, curves(450), split_long=True)
        original = self.path.read_bytes()
        self.assertEqual(list(self.folder.iterdir()), [self.path])
        def cancel(i, n, label):
            if i > n/2:
                raise InterruptedError()
        with self.assertRaises(InterruptedError):
            animation.save_live2d(self.path, curves(480), progress=cancel, split_long=True)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_invalid_motion_is_atomic(self):
        c = curves()
        animation.save_live2d(self.path, c)
        before = self.path.read_bytes()
        for changes in (dict(fps=np.nan), dict(fps=0), dict(valid=[]), dict(times=[0]*6),
                        dict(shots=[]), dict(valid=[False]*6), dict(values=[[0]]),
                        dict(names=['jaw_drop']*len(c['names'])), dict(rotations=np.nan),
                        dict(valid=['false']*6), dict(valid=[np.nan]*6), dict(valid=[2]*6),
                        dict(shots=[0, 1, 0, 0, 0, 0]), dict(shots=[-1]*6),
                        dict(source_last_duration_seconds=0), dict(source_last_duration_seconds=True),
                        dict(source_last_duration_seconds=np.inf)):
            with self.subTest(fields=changes.keys()), self.assertRaises(ValueError):
                animation.save_live2d(self.path, {**c, **changes})
        for row in [dict(gain=np.nan), dict(id='ParamAngleX'), dict(min=1, max=1), dict(id='')]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                animation.save_live2d(self.path, c, {'ParamMouthForm': row})
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_vfr_tail_and_decimal_cut_keys(self):
        c = curves(4)
        c.update(times=[1., 1.04, 1.09, 1.14], source_last_duration_seconds=.069)
        animation.save_live2d(self.path, c)
        doc = json.loads(self.path.read_text(encoding='utf8'))
        self.assertAlmostEqual(doc['Meta']['Duration'], .209)
        self.assertTrue(all(x['Segments'][-2] == .209 for x in doc['Curves']))
        c.update(times=[0., .00000002, .00000004, .00000006], shots=[0, 1, 1, 1])
        animation.save_live2d(self.path, c)
        doc = json.loads(self.path.read_text(encoding='utf8'))
        for row in doc['Curves']:
            self.assertTrue((np.diff(np.array(row['Segments'][::3], dtype='f')) > 0).all())
            self.assertEqual(row['Segments'][2], 2)

    def test_block_conversion_keeps_peaks_and_part_endpoints(self):
        c = curves(2050)
        c['source_last_duration_seconds'] = .2
        c['values'][2047, c['names'].index('eyes_closed_l')] = 1.
        c['values'][2048, c['names'].index('jaw_drop')] = .5
        animation.save_live2d(self.path, c, split_long=True)
        doc = json.loads(self.path.read_text(encoding='utf8'))
        channels = {line['Id']: line['Segments'][1::3] for line in doc['Curves']}
        self.assertEqual(channels['ParamEyeLOpen'][2046:2049], [1, 0, 1])
        self.assertEqual(channels['ParamMouthOpenY'][2047:2050], [0, .8, 0])
        parts = self.folder / '表演_segments'
        index = json.loads((parts / 'index.json').read_text())
        self.assertAlmostEqual(index['duration_s'], 2049 / 30 + .2)
        self.assertAlmostEqual(index['segments'][-1]['duration_s'], 249 / 30 + .2)

    def test_long_glb_shared_buffers_and_sparse_weights(self):
        class Repeat(MeshEngine):
            def mesh(self, t, index=0):
                return super().mesh(t, index % 3)
        engine = Repeat()
        t = take(512)
        animation.save_animation(self.glb, engine, t)
        doc, acc = unpack(self.glb)
        p = doc['meshes'][0]['primitives'][0]
        self.assertEqual(len(p['targets']), 511)
        self.assertEqual(len({target['POSITION'] for target in p['targets']}), 3)
        self.assertEqual(len({target['NORMAL'] for target in p['targets']}), 3)
        sampler = doc['animations'][0]['samplers'][0]
        self.assertIn('sparse', doc['accessors'][sampler['output']])
        np.testing.assert_array_equal(acc(sampler['output']).reshape(512, 511), np.eye(512, 511, k=-1))
        np.testing.assert_allclose(acc(sampler['input']).ravel(), t.times, rtol=1e-7)
        for index in (1, 2, 3, 256, 510, 511):
            target = p['targets'][index-1]
            v = acc(p['attributes']['POSITION']) + acc(target['POSITION'])
            np.testing.assert_array_equal(v, engine.mesh(t, index)[0] * [1, -1, -1])
        sparse_size = self.glb.stat().st_size
        animation.save_animation(self.glb, engine, t, sparse_weights=False)
        doc, acc = unpack(self.glb)
        sampler = doc['animations'][0]['samplers'][0]
        self.assertNotIn('sparse', doc['accessors'][sampler['output']])
        self.assertGreater(self.glb.stat().st_size, sparse_size)
        np.testing.assert_array_equal(acc(sampler['output']).reshape(512, 511), np.eye(512, 511, k=-1))

    def test_exact_engine_token_can_outlive_the_vertex_cache(self):
        from types import SimpleNamespace
        from gnmstudio.api import Engine
        t = take(200)
        t.expression[:, 0] = np.arange(len(t)) % 66
        engine = Engine(self.folder, device='cpu', threads=1)
        self.addCleanup(engine.close)
        calls = []
        model = SimpleNamespace(triangles=np.array([[0, 1, 2]]))
        engine._get = lambda name: model
        def deform(model, identity, expression, rotations, translation):
            calls.append(expression[0])
            return MeshEngine().mesh(t, int(expression[0]))[0]
        engine._deform = deform
        animation.save_animation(self.glb, engine, t)
        self.assertEqual(len(calls), 66)
        doc, acc = unpack(self.glb)
        p = doc['meshes'][0]['primitives'][0]
        for index, row in enumerate(p['targets'], 1):
            xyz = acc(p['attributes']['POSITION']) + acc(row['POSITION'])
            np.testing.assert_array_equal(xyz, MeshEngine().mesh(t, index % 66)[0]*[1, -1, -1])
        # An overridden mesh implementation may vary by index alone.
        engine.mesh = MeshEngine().mesh
        animation.save_animation(self.glb, engine, t)
        doc, acc = unpack(self.glb)
        targets = doc['meshes'][0]['primitives'][0]['targets']
        self.assertEqual(len({row['POSITION'] for row in targets}), len(t)-1)

    def test_glb_morph_geometry_and_cut_mode(self):
        engine = MeshEngine()
        t = take(5)
        for cut, mode in [(False, 'LINEAR'), (True, 'STEP')]:
            if cut:
                t.shots[2:] = 1
            animation.save_animation(self.glb, engine, t)
            doc, acc = unpack(self.glb)
            anim = doc['animations'][0]
            sampler = anim['samplers'][0]
            self.assertEqual(sampler['interpolation'], mode)
            self.assertEqual(anim['extras']['cutIndices'], [2] if cut else [])
            np.testing.assert_allclose(acc(sampler['input']).ravel(), t.times, atol=1e-7)
            np.testing.assert_array_equal(acc(sampler['output']).reshape(5, 4), np.eye(5, 4, k=-1))
            mesh = doc['meshes'][0]
            self.assertEqual(mesh['extras']['targetNames'][-1], 'Frame_00005')
            prim = mesh['primitives'][0]
            for i, target in enumerate(prim['targets'], 1):
                vertex = acc(prim['attributes']['POSITION']) + acc(target['POSITION'])
                normal = acc(prim['attributes']['NORMAL']) + acc(target['NORMAL'])
                np.testing.assert_allclose(vertex, engine.mesh(t, i)[0] * [1, -1, -1])
                np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-6)
                self.assertAlmostEqual(np.dot(normal[0], vertex[2]-vertex[0]), 0, places=5)

    def test_step_keys_hold_at_midpoints_and_reach_the_original_frame_clock(self):
        # In Blender, converting a float32 58.2582 s key to 30 fps placed
        # the edge one float32 scene tick after the requested frame.
        clock = np.arange(4096) / (30000/1001)
        stored = animation._glb_times(clock, True)
        np.testing.assert_array_equal(animation._glb_times(clock, False), clock.astype('f'))
        self.assertTrue(np.all((0 <= clock-stored) & (clock-stored < np.spacing(stored))))
        for fps in [10., 24., 25., 30000/1001, 30., 50., 60.]:
            frames = (stored.astype(float) * fps).astype('f')
            midpoints = ((clock[1:] + clock[:-1]) * fps * .5).astype('f')
            self.assertTrue((frames <= (clock * fps).astype('f')).all())
            self.assertTrue((frames[1:] > midpoints).all())
            self.assertTrue((frames[1:] > frames[:-1]).all())
        t = take(4)
        t.times[:] = clock[[0, 1745, 1746, 1747]]
        t.shots[2:] = 1
        animation.save_animation(self.glb, MeshEngine(), t)
        doc, acc = unpack(self.glb)
        row = doc['animations'][0]['samplers'][0]
        np.testing.assert_array_equal(acc(row['input']).ravel(), stored[[0, 1745, 1746, 1747]])
        # Different nearest values can still collide when rounded down.
        t.times[:] = [0., 1., 1.00000009, 2.]
        with self.assertRaisesRegex(ValueError, '时间戳过密'):
            animation.save_animation(self.glb, MeshEngine(), t)

    def test_animation_rejects_invalid_take_and_topology(self):
        class BrokenMesh(MeshEngine):
            def mesh(self, t, index=0):
                v, f = super().mesh(t, index)
                return v, f[:, ::-1] if index == 2 else f
        engine = MeshEngine()
        t = take(3)
        animation.save_animation(self.glb, engine, take(1))
        before = self.glb.read_bytes()
        with self.assertRaises(ValueError):
            animation.save_animation(self.glb, BrokenMesh(), t)
        t.valid[0] = False
        with self.assertRaises(ValueError):
            animation.save_animation(self.glb, engine, t)
        t.valid[0] = True
        t.times[2] = t.times[1]
        with self.assertRaises(ValueError):
            animation.save_animation(self.glb, engine, t)
        self.assertEqual(self.glb.read_bytes(), before)

    def test_cancellation_leaves_existing_exports_intact(self):
        def cancel(i, n, _):
            if i:
                raise InterruptedError('cancel')
        self.folder.mkdir()
        for path in (self.path, self.glb):
            path.write_bytes(b'keep')
        with self.assertRaises(InterruptedError):
            animation.save_animation(self.glb, MeshEngine(), take(4), progress=cancel)
        with self.assertRaises(InterruptedError):
            animation.save_animation(self.glb, MeshEngine(), take(1), progress=cancel)
        with self.assertRaises(InterruptedError):
            animation.save_live2d(self.path, curves(), progress=cancel)
        self.assertEqual(self.glb.read_bytes(), b'keep')
        self.assertEqual(self.path.read_bytes(), b'keep')
        self.assertEqual(set(self.folder.iterdir()), {self.path, self.glb})
