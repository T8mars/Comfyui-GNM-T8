"""Geometric checks independent of model downloads, graphics drivers and the GUI."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from gnmstudio import render as r


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[-1., -1., 2.], [1., -1., 2.], [1., 1., 2.], [-1., 1., 2.]])
        self.f = np.array([[0, 2, 1], [0, 3, 2]])
        self.K = np.array([[20., 0., 24.], [0., 20., 20.], [0., 0., 1.]])

    def draw(self, mode, **kwargs):
        return r.render(self.v, self.f, self.K, 48, 40, mode, **kwargs)

    def test_all_modes_pixel_centres_and_input_unchanged(self):
        base = np.full((40, 48, 3), 45, np.uint8)
        for mode in r.MODES:
            with self.subTest(mode=mode):
                rgb, mask = self.draw(mode, image=base, points=[[24.5, 20.5], [np.nan, np.inf]])
                self.assertEqual((rgb.shape, rgb.dtype), ((40, 48, 3), np.uint8))
                self.assertEqual((mask.shape, mask.dtype), ((40, 48), np.float32))
                self.assertEqual(mask.sum(), 400)
                self.assertTrue(mask[10:30, 14:34].all())
                self.assertTrue(rgb.any())
                if mode in ("overlay", "points"):
                    np.testing.assert_array_equal(rgb[0, 0], base[0, 0])
                    self.assertFalse(np.array_equal(rgb[20, 24], base[20, 24]))
                if mode == "normal":
                    np.testing.assert_array_equal(rgb[20, 24], [128, 128, 255])
                if mode == "contour":
                    self.assertEqual(np.count_nonzero(rgb[:, :, 0]), 76)
        self.assertTrue((base == 45).all())

    def test_occlusion_is_independent_of_face_order_and_region(self):
        self.v = np.vstack((self.v, self.v * [1, 1, 0.5]))
        self.f = np.vstack((self.f, self.f + 4))
        groups = {"upper_lip_region": [1]*4+[0]*4, "left_orbital_region": [0]*4+[1]*4}
        for _ in range(2):
            _, mouth = self.draw("mask", groups=groups, region="mouth")
            self.assertFalse(mouth.any())
            depth, eyes = self.draw("depth", groups=groups, region="eyes", depth_range=(1., 2.))
            self.assertEqual(eyes.sum(), 1600)
            self.assertEqual(depth[20, 24, 0], 255)
            self.f = self.f[::-1]

    def test_depth_and_attribute_interpolation_in_perspective(self):
        # At (.5,.5) the screen barycentrics are (.5,.25,.25) and Z = 4/3.
        v = [[0, 0, 1], [4, 0, 2], [0, 4, 2]]
        rgb, mask = r.render(v, [[0, 2, 1]], np.eye(3), 3, 3, "depth", depth_range=(1, 2),
                             region="right_eye", groups={"right_eye": [1, 0, 0]})
        self.assertEqual(rgb[0, 0, 0], 170)
        self.assertAlmostEqual(mask[0, 0], 2/3, places=6)

    def test_normal_direction(self):
        self.v[:, 2] += self.v[:, 1] * 0.4
        a = self.draw("normal")[0][20, 24]
        b = self.draw("normal", flip_y=True)[0][20, 24]
        self.assertLess(a[1], 128)
        self.assertEqual(int(a[1]) + int(b[1]), 255)
        self.assertEqual(a[2], b[2])

    def test_mask_adjustments_supersampling(self):
        original = self.draw("mask")[1]
        self.assertGreater(self.draw("mask", dilate=2)[1].sum(), original.sum())
        self.assertLess(self.draw("mask", dilate=-2)[1].sum(), original.sum())
        mask = self.draw("mask", feather=3)[1]
        self.assertTrue(((mask > 0) & (mask < 1)).any())
        np.testing.assert_allclose(self.draw("mask", feather=3, invert=True)[1], 1 - mask)
        self.assertFalse(self.draw("mask", external_mask=1 - original, supersample=2)[1].any())
        self.K[0, 2] += 0.5
        rgb, mask = self.draw("mask", supersample=2)
        self.assertEqual(mask[12, 14], 0.5)
        self.assertEqual(rgb[12, 14, 0], 128)

    def test_near_clipping_and_large_triangles(self):
        self.v[:, 2] = -1
        self.assertFalse(self.draw("clay")[1].any())
        self.v[:2, 2] = 2
        rgb, mask = self.draw("clay", near=0.3)
        self.assertTrue(mask.any())
        self.assertTrue(rgb.any())
        v = [[0, 0, 1], [1024, 0, 1], [0, 1024, 1]]
        mask = r.render(v, [[0, 1, 2]], np.eye(3), 513, 500, "mask", backend="numpy")[1]
        self.assertTrue(mask.all())

    def test_orbit_about_centre(self):
        v = np.array([[0., 0., 1.], [0., 0., 3.]])
        np.testing.assert_allclose(r.orbit(v, yaw=90, zoom=2), [[2, 0, 2], [-2, 0, 2]], atol=1e-9)
        np.testing.assert_allclose(r.orbit(v, pitch=90), [[0, 1, 2], [0, -1, 2]], atol=1e-9)
        self.assertRaises(ValueError, r.orbit, v, zoom=0)
        self.assertRaises(ValueError, self.draw, "clay", region="mouth")
        self.assertRaises(ValueError, self.draw, "depth", depth_range=(2, 1))
        self.assertRaises(ValueError, r.render, v, [[0, 1, -1]], self.K, 5, 5)

    def test_obj_glb_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "中文 路径"
            obj = r.save_mesh(folder / "头.obj", self.v, self.f)
            lines = obj.read_text(encoding="utf-8").splitlines()
            xyz = [list(map(float, row.split()[1:])) for row in lines if row.startswith("v ")]
            np.testing.assert_allclose(xyz, self.v * [1, -1, -1])
            self.assertIn("f 1//1 3//3 2//2", lines)
            glb = r.save_mesh(folder / "头.glb", self.v, self.f).read_bytes()
            self.assertEqual(struct.unpack_from("<4sII", glb), (b"glTF", 2, len(glb)))
            length, typ = struct.unpack_from("<I4s", glb, 12)
            self.assertEqual((length % 4, typ), (0, b"JSON"))
            doc = json.loads(glb[20:20+length])
            data = glb[28+length:]
            self.assertEqual(struct.unpack_from("<I4s", glb, 20+length), (len(data), b"BIN\0"))
            for i, target in enumerate((xyz, [[0, 0, 1]] * 4, self.f)):
                view = doc["bufferViews"][i]
                arr = np.frombuffer(data, "<u4" if i == 2 else "<f4", view["byteLength"] // 4,
                                    view["byteOffset"]).reshape(-1, 3)
                np.testing.assert_allclose(arr, target)
            self.assertRaises(ValueError, r.save_mesh, obj, self.v, [[0, 1, 5]])
            self.assertEqual(obj.read_text(encoding="utf-8").splitlines(), lines)
