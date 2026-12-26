"""Offline Body v4 checks. The optional model is never downloaded by tests."""
from pathlib import Path
import json
import struct
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from gnmstudio import body, takes

MODEL = Path(__file__).resolve().parents[1] / "models" / "v4_0" / "shape" / "gnm_body.npz"


@unittest.skipUnless(MODEL.is_file(), "Optional Body model unavailable")
class BodyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gnmstudio._google.shape.gnm_numpy import GNM
        cls.model = GNM.from_custom_file(str(MODEL))

    def test_pose_and_shape(self):
        m = self.model
        pose = body.Pose.neutral(m)
        v, joints = body.geometry(m, pose)
        self.assertEqual(v.shape, (37105, 3))
        self.assertEqual(joints.shape, (64, 3))
        np.testing.assert_allclose(v, m.template_vertex_positions, atol=2e-6)
        pose.degrees[m.joint_names.index("left_elbow"), 0] = 45
        changed, arm = body.geometry(m, pose)
        self.assertGreater(np.max(np.abs(changed - v)), .01)
        self.assertGreater(np.max(np.abs(arm - joints)), .01)
        pose.shape[m.identity_names.index("skel_left_knee")] = 1.5
        pose.shape[m.identity_names.index("body_000")] = -1
        self.assertGreater(np.max(np.abs(body.geometry(m, pose)[0] - changed)), .001)
        rgb, xy = body.preview(m, pose, 288, 384, yaw=25, selected=3)
        self.assertEqual(rgb.shape, (384, 288, 3))
        self.assertEqual(xy.shape, (64, 2))
        self.assertTrue(np.isfinite(xy).all())
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "姿势.json"
            pose.save(destination)
            loaded = body.Pose.load(destination, m)
            np.testing.assert_array_equal(pose.degrees, loaded.degrees)
            np.testing.assert_array_equal(pose.shape, loaded.shape)
            glb = body.save_mesh(Path(tmp) / "人物.glb", m, pose)
            self.assertEqual(glb.read_bytes()[:4], b"glTF")
            self.assertIn(b'GNM Body', glb.read_bytes()[:2048])

    def test_example_material_and_pose(self):
        folder = Path(__file__).resolve().parents[1] / 'desktop/examples'
        p = body.Pose.load(folder / 'Body-Pose.json', self.model)
        tex = body.ColorAtlas.load(folder / 'Body-Atlas.png')
        self.assertEqual(tex.pixels.shape, (2048, 4096, 3))
        _, joints = body.geometry(self.model, p)
        names = self.model.joint_names
        self.assertGreater(joints[names.index("left_hand"), 1], joints[names.index("head"), 1])
        raw, pos = body.preview(self.model, p, 272, 320, mode="texture", texture=tex)
        lit, xy = body.preview(self.model, p, 272, 320, mode="material", texture=tex)
        np.testing.assert_array_equal(pos, xy)
        self.assertGreater(np.count_nonzero(raw != lit), 5000)
        self.assertFalse(tex.pixels.flags.writeable)

    def test_view_png_keeps_camera_sampling_and_rgb(self):
        folder = Path(__file__).resolve().parents[1] / 'desktop/examples'
        p = body.Pose.load(folder / 'Body-Pose.json', self.model)
        cache = body.PreviewGeometry()
        tex = body.ColorAtlas.load(folder / 'Body-Atlas.png')
        args = self.model, p, 251, 293
        opts = dict(mode='material', texture=tex, yaw=12, cache=cache)
        ordinary, joints = body.preview(*args, **opts)
        fine, locations = body.preview(*args, **opts, supersample=2)
        np.testing.assert_array_equal(locations, joints)
        self.assertEqual(fine.shape, ordinary.shape)
        self.assertGreater(np.count_nonzero(fine != ordinary), 100)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '精细视图.png'
            body.save_view(path, *args, **opts, supersample=2)
            got = cv2.imdecode(np.fromfile(path, 'uint8'), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(got[:, :, ::-1], fine)
            with self.assertRaises(ValueError):
                body.save_view(path, *args, texture=body.ColorAtlas(path, tex.pixels))
        self.assertRaises(ValueError, body.preview, *args, supersample=3)
        self.assertRaises(ValueError, body.preview, self.model, p, 8000, 6000, supersample=2)

    def test_mirror_changes_the_correct_wrist_in_bone_local_coordinates(self):
        model = self.model
        folder = Path(__file__).resolve().parents[1] / 'desktop/examples'
        p = body.Pose.load(folder / 'Body-Pose.json', model)
        p.shape[30] = -.6
        p.expression[0] = .1
        mirrored = body.mirror_pose(model, p)
        left, right = map(model.joint_names.index, ('left_hand', 'right_hand'))
        head = model.joint_names.index('head')
        _, joints = body.geometry(model, mirrored)
        self.assertGreater(joints[right, 1], joints[head, 1])
        self.assertLess(joints[left, 1], joints[head, 1])
        np.testing.assert_array_equal(mirrored.shape, p.shape)
        np.testing.assert_array_equal(mirrored.expression, p.expression)
        np.testing.assert_allclose(body.mirror_pose(model, mirrored).degrees, p.degrees,
                                   atol=5e-5)
        copied = body.mirror_pose(model, p, left)
        np.testing.assert_array_equal(copied.degrees[right], mirrored.degrees[right])
        same = np.arange(64) != right
        np.testing.assert_array_equal(copied.degrees[same], p.degrees[same])
        with self.assertRaises(ValueError):
            body.mirror_pose(model, p, head)

    def test_combined_pose_focus_and_expression(self):
        model = self.model
        p = body.Pose.neutral(model)
        v, joints = body.geometry(model, p)
        p.expression[:10] = np.linspace(-1, 1, 10)
        expressive, still = body.geometry(model, p)
        np.testing.assert_array_equal(still, joints)
        self.assertGreater(np.linalg.norm(expressive - v), .001)
        p.degrees[:] = np.array([140, -135, 179])
        p.shape[:] = np.where(np.arange(352) % 2, 3, -3)
        view, xy = body.preview(model, p, 320, 240, 28, -10, 3, selected=14, focus=14)
        self.assertTrue(np.isfinite(view).all())
        self.assertTrue(np.isfinite(xy).all())
        np.testing.assert_allclose(xy[14], [160, 120], atol=1e-3)
        self.assertRaises(ValueError, body.preview, model, p, 0, 50)
        self.assertRaises(ValueError, body.preview, model, p, 320, 240, zoom=-1)

    def test_preview_uses_the_last_pose_and_reloads_only_when_changed(self):
        p = body.Pose.neutral(self.model)
        cache = body.PreviewGeometry()
        with patch.object(body, 'geometry', wraps=body.geometry) as gen:
            view, _ = body.preview(self.model, p, 220, 320, cache=cache)
            body.preview(self.model, p.copy(), 220, 320, cache=cache, yaw=25, selected=4)
            atlas, _ = body.preview(self.model, p, 220, 320, cache=cache, mode="texture")
            self.assertEqual(gen.call_count, 1)
            self.assertFalse(np.array_equal(view, atlas))
            for i, arr in enumerate((p.degrees, p.shape, p.expression), 2):
                arr.flat[0] = 1
                cache.evaluate(self.model, p)
                self.assertEqual(gen.call_count, i)

    def test_textured_mesh(self):
        m = self.model
        pose = body.Pose.neutral(m)
        uv = body.atlas_uv(m)
        self.assertEqual(uv.shape, (74000, 3, 2))
        self.assertTrue(np.all((uv >= 0) & (uv <= 1)))
        packed = (uv[..., 0] * 4).astype(int) + 4 * (1 - (uv[..., 1] * 2).astype(int))
        np.testing.assert_array_equal(packed, np.repeat((m.triangle_udim_tiles - 1001)[:, None], 3, axis=1))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "贴图套件"
            package = body.save_atlas(base, m, pose)
            self.assertEqual(package.read_bytes().count(b"\nf "), 74000)
            self.assertIn("basecolor.png", (base / "body.mtl").read_text())
            guide = cv2.imdecode(np.fromfile(base / "uv_guide.png", np.uint8), 0)
            self.assertEqual(guide.shape, (1024, 2048))
            self.assertGreater(int(guide.max()), 0)
            self.assertRaises(FileExistsError, body.save_atlas, base, m, pose)
            second = body.save_atlas(Path(tmp) / "second", m, pose, base / "uv_guide.png")
            self.assertTrue(second.is_file())

    def test_textured_glb_splits_seams_without_changing_geometry(self):
        model = self.model
        pose = body.Pose.neutral(model)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "嵌入贴图.glb"
            texture = Path(tmp) / "颜色.png"
            rgb = np.full((64, 128, 3), (123, 220, 255), dtype='uint8')
            rgb[:32, :32] = [125, 0, 200]
            texture.write_bytes(cv2.imencode(".png", rgb)[1].tobytes())
            original = texture.read_bytes()
            body.save_textured_glb(path, model, pose, texture)
            blob = path.read_bytes()
            _, _, total, size, _ = struct.unpack_from('<4sIII4s', blob)
            self.assertEqual(total, len(blob))
            doc = json.loads(blob[20:20+size])
            def view(i):
                index = doc['bufferViews'][i]
                start = 28+size+index['byteOffset']
                return blob[start:start+index['byteLength']]
            def acc(i, dtype='<f4'):
                spec = doc['accessors'][i]
                return np.frombuffer(view(spec['bufferView']), dtype).reshape(spec['count'], -1)
            primitive = doc['meshes'][0]['primitives'][0]
            positions = acc(primitive['attributes']['POSITION'])
            self.assertGreater(len(positions), len(model.template_vertex_positions))
            uv = acc(primitive['attributes']['TEXCOORD_0'])
            faces = acc(primitive['indices'], '<u4').reshape(-1, 3)
            ref = body.atlas_uv(model)
            ref[..., 1] = 1-ref[..., 1]
            np.testing.assert_array_equal(uv[faces], ref)
            vertices, _ = body.geometry(model, pose)
            np.testing.assert_allclose(positions[faces], vertices[model.triangles], atol=1e-7)
            png = np.frombuffer(view(doc['images'][0]['bufferView']), 'uint8')
            np.testing.assert_array_equal(cv2.imdecode(png, cv2.IMREAD_COLOR), rgb)
            self.assertEqual(original, texture.read_bytes())
            texture.write_bytes(cv2.imencode(".png", rgb[:, :64])[1].tobytes())
            self.assertRaises(ValueError, body.save_textured_glb, path, model, pose, texture)
            self.assertEqual(path.read_bytes(), blob)
            self.assertRaises(ValueError, body.save_atlas, Path(tmp) / 'test', model, pose, texture)
            self.assertFalse((Path(tmp) / 'test').exists())


def fake_model():
    return SimpleNamespace(num_joints=64, identity_dim=352, expression_dim=383,
                           joint_names=['hips', 'head', 'left_elbow', 'right_elbow']
                           + ['j' + str(i) for i in range(60)],
                           bone_aligned_to_world_aligned_rotations=lambda values: values,
                           world_aligned_to_bone_aligned_rotations=lambda values: values,
                           identity_names=['skel_left_elbow'] + [f'body_{i:03}' for i in range(351)])


class PoseTests(unittest.TestCase):
    def test_expression_only_reads_one_selected_frame(self):
        t = takes.initialize(takes.blank(7, 128, 128, mode='video'), np.eye(3))
        t.valid[2:] = True
        t.expression[:] = np.arange(7*383).reshape(7, 383) / 2000
        with tempfile.TemporaryDirectory() as tmp:
            filename = Path(tmp) / '表演.npz'
            for order in ('C', 'F'):
                t.expression = np.array(t.expression, order=order)
                takes.save_take(filename, t)
                with patch.object(np, 'load', side_effect=AssertionError("whole NPZ read")):
                    for index in (None, 4, 6):
                        expected = 2 if index is None else index
                        i, row = body.read_expression(filename, index)
                        self.assertEqual(i, expected)
                        np.testing.assert_array_equal(row, t.expression[expected])
                for index in (-1, 0, 7):
                    self.assertRaises(ValueError, body.read_expression, filename, index)
            t.valid.fill(False)
            takes.save_take(filename, t)
            self.assertRaises(ValueError, body.read_expression, filename)
            filename.write_bytes(b'bad data')
            self.assertRaises(ValueError, body.read_expression, filename)

    def test_compose_all_tiles_and_preserve_source_and_empty_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / '图集.png'
            square = Path(tmp) / '方图.png'
            palette = np.array([[i*31, i*13, 255-i*23] for i in range(8)], 'uint8')
            pixels = np.repeat(np.repeat(palette.reshape(2,4,3), 16, 0), 16, 1)
            source.write_bytes(cv2.imencode('.png', pixels)[1].tobytes())
            original = source.read_bytes()
            atlas = None
            for i in range(7):
                old = atlas
                atlas, backup = body.replace_tile(atlas, i, source)
                self.assertFalse(atlas.pixels.flags.writeable)
                self.assertIsNone(atlas.source)
                restored = backup.restore(atlas)
                if old is None:
                    self.assertIsNone(restored)
                else:
                    np.testing.assert_array_equal(old.pixels, restored.pixels)
            pixels[16:, 48:] = 219
            np.testing.assert_array_equal(atlas.pixels, pixels)
            square.write_bytes(cv2.imencode('.png', np.full((8, 8, 3), 98, 'uint8'))[1].tobytes())
            edited, backup = body.replace_tile(atlas, 2, square)
            self.assertEqual(int(body._tile_view(edited.pixels, 2).min()), 98)
            self.assertEqual(backup.previous.nbytes * 8, atlas.pixels.nbytes)
            saved = edited.save(Path(tmp) / '合成.png')
            np.testing.assert_array_equal(body.ColorAtlas.load(saved.source).pixels, edited.pixels)
            self.assertEqual(original, source.read_bytes())
            self.assertRaises(ValueError, body.replace_tile, atlas, 7, source)
            self.assertRaises(ValueError, edited.save, Path(tmp) / '合成.jpg')

    def test_accelerated_atlas_matches_corner_uv_and_lighting(self):
        try:
            import numba
        except ImportError:
            self.skipTest('Numba is optional')
        if numba.config.DISABLE_JIT:
            self.skipTest('Numba disabled')
        rng = np.random.default_rng(401)
        v = np.array([[0, 0, 1], [10, 100, 1.2], [80, 0, .8], [140, 140, 1.3],
                      [3, 3, 2], [92, 0, 2], [85, 85, 1]], 'f')
        f = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]], 'i')
        tex = rng.integers(0, 256, size=(64,128,3), dtype='uint8')
        tex.flags.writeable = False
        uv = rng.random((len(f),3,2), dtype='f')
        uv[0, 0] = (0,1)
        uv[1, 2] = (1,0)
        for lit in (True, False):
            args = v, f, uv, np.eye(3), 120, 112, tex
            slow, mask = body._textured_view(*args, lit=lit, backend='numpy')
            fast, visible = body._textured_view(*args, lit=lit, backend='numba')
            np.testing.assert_array_equal(visible, mask)
            np.testing.assert_array_equal(fast, slow)

    def test_textured_raster_uses_visible_uv_corners_and_snapshot(self):
        # Two coincident projected triangles. One farther and one nearer, with
        # different UV tiles. The nearer triangle references the top left.
        tri = np.array([[0, 0, 1], [0, 6, 1], [6, 0, 1]], 'f')
        v = np.vstack((tri*2, tri))
        f = np.array([[0, 1, 2], [3, 4, 5]])
        uv = np.array([[[.75, .25]]*3, [[.25, .75]]*3], 'f')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '颜色.png'
            pixels = np.zeros((16, 32, 3), 'uint8')
            pixels[:8, :16] = [10, 30, 255]
            pixels[8:, 16:] = [20, 150, 10]
            path.write_bytes(cv2.imencode('.png', pixels)[1].tobytes())
            atlas = body.ColorAtlas.load(path)
            path.write_bytes(b'replaced')
            self.assertFalse(atlas.pixels.flags.writeable)
            img, mask = body._textured_view(v, f, uv, np.eye(3), 8, 8, atlas.pixels)
            self.assertTrue(mask[0, 0])
            self.assertFalse(mask[7, 7])
            np.testing.assert_array_equal(img[0, 0], [255, 30, 10])
            self.assertRaises(ValueError, body.ColorAtlas.load, path)

    def test_validation_failure_preserves_original_file(self):
        m = fake_model()
        p = body.Pose.neutral(m)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / '测试.json'
            p.save(file)
            old = file.read_bytes()
            p.shape[12] = 3.1
            self.assertRaises(ValueError, p.save, file)
            self.assertEqual(file.read_bytes(), old)
            for data in ('{}', '[]', 'null', '{"schema":"gnm-body-4.0/1"}'):
                file.write_text(data, encoding='utf8')
                self.assertRaises(ValueError, body.Pose.load, file, m)
            data = json.loads(old)
            data['shape'] = ['0'] * 352
            file.write_text(json.dumps(data), encoding='utf8')
            self.assertRaises(ValueError, body.Pose.load, file, m)


class BodyUiTests(unittest.TestCase):
    """Exercise real Tk widgets with a tiny stand-in for model I/O and rasterization."""
    @classmethod
    def setUpClass(cls):
        try:
            import tkinter as tk
        except ImportError as exc:
            raise unittest.SkipTest(f'Tk unavailable: {exc}') from exc
        from desktop import body as editor, components
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            if 'display' in str(exc).lower():
                raise unittest.SkipTest(f'Display unavailable: {exc}') from exc
            raise
        cls.root.withdraw()
        def close_root():
            import gc
            root = cls.root
            cls.root = None
            root.destroy()
            del root
            gc.collect()
        cls.addClassCleanup(close_root)
        components.configure(cls.root)
        cls.ui = editor

    def setUp(self):
        self.failures = []
        self.addCleanup(setattr, self.root, "report_callback_exception", self.root.report_callback_exception)
        self.root.report_callback_exception = lambda *args: self.failures.append(args[1])
        self.released = []
        def preview(model, pose, width, height, *args, **kwargs):
            return np.zeros((height, width, 3), 'uint8'), np.zeros((64, 2))
        stub = patch.object(body, 'preview', preview)
        stub.start()
        self.addCleanup(stub.stop)
        self.edit = self.ui.open_body(self.root, SimpleNamespace(
            _get=lambda key: fake_model(), _release=self.released.append))
        self.edit.win.withdraw()
        self.addCleanup(self.edit.close, force=True)
        self.wait()

    def wait(self):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            self.root.update()
            if self.failures:
                raise self.failures[0]
            if not (self.edit.busy or self.edit.dirty or self.edit.writing):
                return
            time.sleep(.01)
        self.fail('Body UI timeout')

    def test_editor_undo_focus_and_close(self):
        e = self.edit
        self.assertEqual(self.released, ['body'])
        e.joint.current(2)
        e.sync()
        e.parameters['X']._set(32.4)
        e.parameters['变化']._set(-.75)
        self.assertAlmostEqual(float(e.pose.degrees[2, 0]), 32.4, places=4)
        self.assertAlmostEqual(float(e.pose.shape[1]), -.75)
        e.select_shape(0)
        e.sync()
        e.parameters['变化']._set(.5)
        e.toggle_focus()
        e.sliders['水平'].set(32)
        self.assertEqual(len(e.history), 3)
        e.undo()
        self.assertEqual(e.pose.shape[0], 0.)
        self.assertEqual(e.pose.shape[1], -.75)
        e.redo()
        self.assertEqual(e.pose.shape[0], .5)
        e.reset_view()
        self.assertEqual(e.sliders['缩放'].get(), 1)
        self.assertFalse(e.focus.get())
        e.reset_joint()
        self.assertEqual(e.pose.degrees[2, 0], 0)
        e.undo()
        self.assertAlmostEqual(float(e.pose.degrees[2, 0]), 32.4, places=4)
        with patch.object(self.ui.messagebox, 'askyesnocancel', return_value=None):
            self.assertFalse(e.close())
            self.assertFalse(e.closed)
        self.wait()
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / '姿势.json'
            with patch.object(self.ui.filedialog, 'asksaveasfilename', return_value=str(file)):
                self.assertTrue(e.save())
            self.assertTrue(e.can_close())
            e.reset()
            with patch.object(self.ui.messagebox, 'askyesnocancel', return_value=False), \
                    patch.object(self.ui.filedialog, 'askopenfilename', return_value=str(file)):
                e.load()
            self.assertEqual(e.pose.shape[0], .5)
        self.assertTrue(e.close())
        self.assertTrue(e.closed)

    def test_export_waits_for_preview_and_retains_a_pose_snapshot(self):
        e = self.edit
        e.sliders['X'].set(12)
        events = []
        def write(path, model, pose):
            events.append(('write', pose.degrees[1, 0]))
            return path
        e.start(lambda: 1, lambda result: events.append(('preview', result)))
        e.submit(write, Path('test.glb'))
        self.assertFalse(e.close())
        self.assertTrue(all(str(b['state']) == 'disabled' for b in e.export_buttons))
        e.sliders['X'].set(24)
        self.wait()
        self.assertEqual(events, [('preview', 1), ('write', 12)])
        self.assertEqual(e.last_export, Path('test.glb'))
        contextual = (e.clear_button, e.save_texture_button, e.tile_undo_button)
        self.assertTrue(all(str(b['state']) == 'normal' for b in e.export_buttons if b not in contextual))
        self.assertTrue(all(str(b['state']) == 'disabled' for b in contextual))

    def test_mirror_and_frame_specific_import_are_undoable(self):
        e = self.edit
        e.joint.current(2)
        e.sync()
        for name, value in zip('XYZ', (15, 21, -77)):
            e.sliders[name].set(value)
        e.copy_joint.invoke()
        np.testing.assert_array_equal(e.pose.degrees[3], [15, -21, 77])
        e.undo()
        np.testing.assert_array_equal(e.pose.degrees[3], [0, 0, 0])
        e.mirror()
        np.testing.assert_array_equal(e.pose.degrees[2], [0, 0, 0])
        np.testing.assert_array_equal(e.pose.degrees[3], [15, -21, 77])
        t = takes.initialize(takes.blank(5, 128, 128), np.eye(3))
        t.valid[:] = True
        t.expression[3] = .4
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '测试.npz'
            takes.save_take(path, t)
            with patch.object(self.ui.filedialog, 'askopenfilename', return_value=str(path)), \
                    patch.object(self.ui.simpledialog, 'askinteger', return_value=4):
                e.expression(specify=True)
            self.wait()
            np.testing.assert_array_equal(e.pose.expression, t.expression[3])
            e.reset_expression()
            self.assertFalse(np.any(e.pose.expression))
            e.undo()
            np.testing.assert_array_equal(e.pose.expression, t.expression[3])

    def test_unsaved_tile_confirmation_and_undo(self):
        e = self.edit
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / '方格.png'
            path = Path(tmp) / '保存.png'
            source.write_bytes(cv2.imencode('.png', np.full((8,8,3), 255, 'uint8'))[1].tobytes())
            with patch.object(self.ui.filedialog, 'askopenfilename', return_value=str(source)):
                e.replace_tile()
            self.wait()
            self.assertIsNone(e.texture.source)
            with patch.object(self.ui.messagebox, 'askyesnocancel', return_value=None):
                self.assertFalse(e.can_close())
                e.clear_button.invoke()
                self.assertIsNotNone(e.texture)
            with patch.object(self.ui.filedialog, 'asksaveasfilename', return_value=str(path)):
                e.save_texture_button.invoke()
            self.wait()
            self.assertEqual(e.texture.source, path)
            self.assertTrue(e.can_close())
            self.assertTrue(path.exists())
            e.tile_undo_button.invoke()
            self.wait()
            self.assertIsNone(e.texture)

    def test_view_export_uses_submitted_camera_and_skeleton(self):
        e = self.edit
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '画面.png'
            e.antialias.set(True)
            e.sliders['水平'].set(-17)
            e.skeleton.set(True)
            selected = e.joint.current()
            with patch.object(body, 'save_view', return_value=path) as save, \
                    patch.object(self.ui.filedialog, 'asksaveasfilename', return_value=str(path)):
                e.view_button.invoke()
                e.sliders['水平'].set(20)
                e.antialias.set(False)
                e.skeleton.set(False)
                self.wait()
                save.assert_called_once()
                self.assertEqual(save.call_args.args[5], -17)
                self.assertEqual(save.call_args.args[-1], selected)
                self.assertEqual(save.call_args.kwargs['supersample'], 2)
                self.assertEqual(e.last_export, path)

    def test_undo_after_overwriting_source_png_marks_texture_unsaved(self):
        e = self.edit
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / '图集.png'
            tile = Path(tmp) / '分区.png'
            target.write_bytes(cv2.imencode('.png', np.zeros((16,32,3), 'uint8'))[1].tobytes())
            tile.write_bytes(cv2.imencode('.png', np.full((8,8,3), 255, 'uint8'))[1].tobytes())
            with patch.object(self.ui.filedialog, 'askopenfilename', side_effect=[str(target), str(tile)]):
                e.load_texture()
                self.wait()
                e.replace_tile()
                self.wait()
            with patch.object(self.ui.filedialog, 'asksaveasfilename', return_value=str(target)):
                e.save_texture_button.invoke()
            self.wait()
            self.assertTrue(e.can_close())
            e.tile_undo_button.invoke()
            self.wait()
            self.assertIsNone(e.texture.source)
            self.assertFalse(e.texture.pixels.any())
            self.assertTrue(body.ColorAtlas.load(target).pixels.any())
            with patch.object(self.ui.messagebox, 'askyesnocancel', return_value=None):
                self.assertFalse(e.can_close())

    def test_bad_preview_callback_does_not_stop_the_export_queue(self):
        e = self.edit
        def fail(_):
            raise RuntimeError('test preview failure')
        e.start(lambda: 1, fail)
        e.submit(lambda path, m, p: path, Path('test.glb'))
        self.wait()
        self.assertEqual(e.last_export, Path('test.glb'))
        self.assertFalse(e.writing)

    def test_texture_replace_failure_retains_last_valid_image(self):
        e = self.edit
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '贴图.png'
            path.write_bytes(cv2.imencode('.png', np.zeros((16, 32, 3), 'uint8'))[1].tobytes())
            with patch.object(self.ui.filedialog, 'askopenfilename', return_value=str(path)):
                e.load_texture()
                self.wait()
                self.assertEqual(e.mode.get(), '材质')
                first = e.texture
                self.assertEqual(first.source, path)
                path.write_bytes(b'bad')
                e.load_texture()
                self.wait()
                self.assertIs(e.texture, first)
                self.assertFalse(e.writing)
            e.clear_button.invoke()
            self.assertIsNone(e.texture)
            self.wait()

    def test_example_preserves_unsaved_edits_until_confirmed(self):
        e = self.edit
        e.sliders['X'].set(33)
        with patch.object(self.ui.messagebox, 'askyesnocancel', return_value=None):
            e.example_button.invoke()
            self.wait()
        self.assertEqual(e.pose.degrees[1, 0], 33)
        self.assertIsNone(e.texture)
        with patch.object(self.ui.messagebox, 'askyesnocancel', return_value=False):
            e.example_button.invoke()
            self.wait()
        self.assertEqual(e.texture.source.name, 'Body-Atlas.png')
        self.assertTrue(e.can_close())
        self.assertFalse(e.history)
        self.assertFalse(e.skeleton.get())
        self.assertEqual(e.mode.get(), '材质')
