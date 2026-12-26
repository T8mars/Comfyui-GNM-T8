"""Lossless projects, model reuse, non-destructive edits and video cancellation."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from desktop import workflow as wf
from gnmstudio import api, assets, takes
from gnmstudio.fitter import _accept

ROOT = Path(__file__).resolve().parents[1]


def track(n=5):
    tr = api.blank(n, 48, 36, 24., 'video')
    tr.valid[:] = True
    tr.boxes[:] = [2., 3., 40., 27.]
    tr.source.update(tracking='manual', studio_track=['synthetic'], glr='local')
    tr.points[:] = np.arange(729 * 2).reshape(729, 2) % [48, 36]
    tr.sigmas[:] = 1
    return tr


def take(n=5):
    t = api.initialize(track(n), api.parse_camera('64 68 24 18'))
    t.translation[:, 2] = 1.
    return t


class TestVideoTiming(unittest.TestCase):
    def test_nested_vfr_slice_keeps_ordinals_duration_and_timestamps(self):
        t=take(6)
        t.fps=10.
        t.times[:]=[0,.18,.2,.38,.4,.58]
        t.meta.update(source_first_frame=0,source_start_seconds=1.7,
                      source_last_time_seconds=.58,source_last_duration_seconds=.03)
        a=t.slice(1,None).slice(1,-1)
        self.assertEqual(a.first_frame,2)
        self.assertAlmostEqual(a.meta['source_last_duration_seconds'],.18)
        self.assertEqual(a.meta['source_last_time_seconds'],.4)
        self.assertAlmostEqual(a.meta['max_cfr_error_seconds'],.08)
        self.assertEqual(t.slice(-1,None).first_frame,5)
        self.assertEqual(t.slice(-1,None).meta['source_last_duration_seconds'],.03)
        self.assertEqual(t.meta['source_last_time_seconds'],.58)
        e=api.Engine(ROOT/'models')
        self.addCleanup(e.close)
        mapper=Mock()
        mapper.get_tensor.return_value=np.zeros((1,68),'f')
        with patch.object(e,'_get',return_value=(mapper,0,0,range(68),lambda v,*a:v)):
            c=e.curves(a)
        self.assertEqual(c['frames'],[2,3,4])
        self.assertEqual(c['times'],[.2,.38,.4])
        self.assertAlmostEqual(c['source_last_duration_seconds'],.18)
        stale=a.slice(0,None)
        stale.meta['source_last_time_seconds']=.58
        with patch.object(e,'_get',return_value=(mapper,0,0,range(68),lambda v,*a:v)):
            self.assertNotIn('source_last_duration_seconds',e.curves(stale))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'clip.npz'
            api.save_take(path,a)
            self.assertEqual(api.load_take(path).first_frame,2)
        repeated=api.repeat_template(a.slice(1,2),10,25.)
        self.assertEqual(repeated.first_frame,0)
        self.assertNotIn('source_last_time_seconds',repeated.meta)


class Projects(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_track_only_snapshot_exact_and_independent(self):
        t = track()
        t.valid[1] = False
        t.shots[3:] = 1
        scene = wf.save_project(self.root, '观测 快照', None, None, None, {'offset': 4}, api, track=t)
        _, predicted, _, _, state, missing = wf.open_project(scene, api)
        restored = state['_track']
        self.assertIsNone(predicted)
        self.assertFalse(missing)
        self.assertEqual(restored.source, t.source)
        for name in takes.TRACK_SHAPES:
            np.testing.assert_array_equal(getattr(restored, name), getattr(t, name))
        (scene.parent / 'track.npz').unlink()
        self.assertRaises(FileNotFoundError, wf.open_project, scene, api)

    def test_malformed_archive_and_reserved_state(self):
        path = self.root / 'track.npz'
        np.savez(path, points=np.zeros(2), other=np.array([object()], dtype=object))
        self.assertRaises(ValueError, api.load_track, path)
        path.write_bytes(b'bad')
        self.assertRaises(ValueError, api.load_take, path)
        scene = wf.save_project(self.root, '路径', None, take(), None, {}, api)
        doc = json.loads(scene.read_text('utf8'))
        for change in ({'state': {'_track': {}}}, {'sources': ['https://invalid.example/a.png']},
                       {'sources': [r'\\invalid\a.png']}, {'state': {'offset': -1}}, {'contents': ['../x']}):
            scene.write_text(json.dumps(dict(doc, **change)), 'utf8')
            with self.assertRaises(ValueError):
                wf.open_project(scene, api)

    def test_mismatched_original_and_replaced_source(self):
        scene = wf.save_project(self.root, '取景', None, take(5), None, {}, api, original=take(4))
        self.assertRaises(ValueError, wf.open_project, scene, api)
        from PIL import Image
        im = self.root / '本地源.png'
        Image.new('RGB', (48, 36)).save(im)
        media = wf.Media([im])
        try:
            p = wf.save_project(self.root, '替换', media, take(1), None, {}, api)
        finally:
            media.close()
        Image.new('RGB', (32, 20)).save(im)
        self.assertRaisesRegex(ValueError, '规格', wf.open_project, p, api)
        im.unlink()
        self.assertTrue(wf.open_project(p, api)[-1])

    def test_invalid_times_cameras_and_nonfinite_preserve_good_snapshot(self):
        t = take()
        f = self.root / 'keep.npz'
        api.save_take(f, t)
        data = f.read_bytes()
        for field, where, value in [('K', (1, 0, 0), 0.), ('translation', (1, 1), np.nan),
                                    ('times', 3, 0.), ('shots', 2, 5)]:
            broken = take()
            getattr(broken, field)[where] = value
            self.assertRaises(ValueError, api.save_take, f, broken)
            self.assertEqual(f.read_bytes(), data)
        self.assertNotIn('studio_track', api.initialize(t, t.K).meta)

    def test_curves_preserve_source_frame_indices(self):
        rows = {'names': ['mouth'], 'values': [[.2], [.3]], 'fps': 25.,
                'frames': [12, 13], 'times': [.48, .52], 'shots': [0, 1],
                'valid': [True, False], 'interpolated': [False, True],
                'rotations': np.zeros((2, 4, 3)).tolist(), 'translation': np.zeros((2, 3)).tolist()}
        target = self.root / '曲线.csv'
        api.save_curves(target, rows)
        with target.open(encoding='utf-8-sig', newline='') as f:
            data = list(csv.DictReader(f))
        self.assertEqual([r['frame'] for r in data], ['12', '13'])
        self.assertEqual(data[1]['shot'], '1')
        self.assertEqual(data[1]['interpolated'], '1')


class SettingsAndEditing(unittest.TestCase):
    def test_camera_syntax_and_signature(self):
        k = api.parse_camera('800， 810, 640 360')
        np.testing.assert_array_equal(k, [[800, 0, 640], [0, 810, 360], [0, 0, 1]])
        np.testing.assert_array_equal(k, api.parse_camera(k))
        self.assertIsNone(api.parse_camera('  '))
        for spec in ('a b c', '1, 2, 3', [-1, 2, 3, 4], [1, np.nan, 3, 4], np.zeros((3, 3))):
            self.assertRaises(ValueError, api.parse_camera, spec)
        e = api.Engine('.')
        self.assertRaises(ValueError, e.predict, [None], track(1), camera=k, signature='inference')
        self.assertRaises(ValueError, e.predict, [None], track(1), signature='bad')
        self.assertFalse(e._models)

    def test_manual_video_cuts_and_multi_sharing(self):
        frames = np.zeros((4, 36, 48, 3), 'u1')
        frames[2:, :, :, 0] = 170
        e = api.Engine('.')
        t = e.track(frames, box=[0, 0, 28, 28], mode='video', manual=True)
        self.assertEqual(t.mode, 'video')
        self.assertEqual(t.shots.tolist(), [0, 0, 1, 1])
        self.assertEqual(t.source['tracking'], 'manual')
        t = e.track(frames, masks=np.ones((1, 12, 16)), mode='multi', manual=True)
        self.assertTrue(t.valid.all())
        self.assertFalse(t.shots.any())
        self.assertFalse(e._models)
        a = api.initialize(t, np.eye(3))
        a.identity[:, 0] = [1, 2, 3, 100]
        a.valid[-1] = False
        e._pool_identity(a)
        self.assertEqual(a.identity[:, 0].tolist(), [2, 2, 2, 100])

    def test_letterbox_and_pillarbox_dont_hide_cuts(self):
        for bounds in [(slice(7,25),slice(None)),(slice(0,32),slice(15,33))]:
            a=np.zeros((32,48,3),'u1')
            b=a.copy()
            a[bounds]=86
            b[bounds]=135
            self.assertLess(np.abs(a.astype(float)-b).mean(),32)
            self.assertTrue(api._is_cut(a,b))
            self.assertFalse(api._is_cut(a,a+5))
        a.fill(0)
        b.fill(0)
        b[0,0]=255
        self.assertFalse(api._is_cut(a,b))

    def test_shot_depth_valid_only_and_points_on_missing_frame(self):
        t = take()
        t.valid[0] = False
        t.shots[3:] = 2
        t.translation[:, 2] = [100., .5, 1.5, 2., 2.]
        self.assertEqual(api.depth_ranges(t), {0: (.75, 1.25), 2: (1.75, 2.25)})
        image = np.full((36, 48, 3), 95, 'u1')
        a, m = api.Engine('.').render(t, 0, 'points', image)
        np.testing.assert_array_equal(a, image)
        self.assertFalse(m.any())

    def test_repeat_template_gaze_and_pose(self):
        t = take(1)
        t.rotations[:, 0, 0] = np.pi
        repeated = api.repeat_template(t, 12, 24000 / 1001)
        self.assertEqual(repeated.mode, 'video')
        self.assertAlmostEqual(repeated.times[-1], 11*1001/24000)
        self.assertFalse(np.shares_memory(t.K, repeated.K))
        self.assertTrue(repeated.meta['edited'])
        self.assertRaises(ValueError, api.repeat_template, repeated, 3, 25)
        self.assertRaises(ValueError, api.repeat_template, t, 0, 25)
        repeated.translation[:, 0] = np.arange(12)
        out = api.edit(repeated, translation=False, gaze_x=9, gaze_y=0, head_yaw=5)
        self.assertAlmostEqual(float(out.rotations[0, 2, 1]), np.deg2rad(9), places=5)
        self.assertFalse(out.translation[:, 0].any())
        self.assertFalse(np.array_equal(out.rotations[:, 0], repeated.rotations[:, 0]))
        self.assertEqual(repeated.translation[-1, 0], 11)

    def test_expression_safety_without_model(self):
        t = take()
        e = api.Engine('.')
        for overrides in ({'alien': .4}, {'jaw': -1}, {'cheeks': np.nan}, {'brows': [0, 1]}):
            self.assertRaises(ValueError, e.express, t, overrides)
        out = e.express(t, {'smile': 0})
        self.assertFalse(np.shares_memory(out.expression, t.expression))
        self.assertFalse(e._models)

    @unittest.skipUnless((ROOT/'models/v4_0/shape/gnm_openxr_head.npz').is_file(), 'OpenXR head required')
    def test_projected_control_directions_and_session_cache(self):
        e = api.Engine(ROOT/'models', low_memory=True)
        self.addCleanup(e.close)
        count = len(api.LOCAL_EXPRESSIONS)
        t = api.repeat_template(e.template(), count + 2)
        t.valid[-1] = False
        matrix = np.eye(len(t), dtype='f')[1:-1]
        matrix[:, -1] = 1
        out = e.express(t, dict(zip(api.LOCAL_EXPRESSIONS, matrix)))
        self.assertFalse(t.expression.any())
        self.assertFalse(out.expression[-1].any())
        self.assertNotIn('openxr', e._models)
        basis = e._expression_basis
        e.express(t, {'smile': .4})
        self.assertIs(e._expression_basis, basis)
        c = e.curves(out)
        self.assertFalse(e._models)
        for i, channels in enumerate(api.LOCAL_EXPRESSIONS.values(), 1):
            for channel in channels:
                j = c['names'].index(channel)
                self.assertGreater(c['values'][i][j] - c['values'][0][j], .1)
        e.release('shape')
        self.assertIsNone(e._expression_basis)

    def test_refinement_guard(self):
        before, after = np.array([8., 2., 4.]), np.array([3., 44., 3.])
        self.assertFalse(_accept('video', before, after).any())
        self.assertEqual(_accept('batch', before, after).tolist(), [True, False, True])
        self.assertTrue(_accept('video', before, before*.9).all())

    def test_release_on_cancel_without_host_eviction(self):
        engine = api.Engine('.')
        obj = Mock()
        obj.backend = Mock()
        engine._models['small'] = ('test', obj)
        engine._models['head'] = ('unchanged', object())
        def interrupt(*args):
            raise wf.Cancelled()
        self.assertRaises(wf.Cancelled, engine.track, [np.zeros((18, 18, 3), 'u1')], progress=interrupt)
        obj.backend.close.assert_called_once()
        self.assertEqual(list(engine._models), ['head'])
        self.assertRaises(ValueError, engine.release, 'unrelated')
        engine.close()
        self.assertFalse(engine._models)
