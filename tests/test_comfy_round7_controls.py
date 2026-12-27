"""Connected ComfyUI widgets do not receive the literal widget's limits."""

import contextlib
import os
import sys
import tempfile
import types
import unittest

if __package__:
    from ._contexts import TestCase
else:
    from _contexts import TestCase
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ComfyUI_GNM import cache, host, nodes
from gnmstudio import takes


class ConnectedControls(TestCase):
    def setUp(self):
        self.enterContext(patch.object(host, "interrupt"))
        self.enterContext(patch.object(host, "progress", return_value=lambda *a: None))
        self.take = takes.initialize(takes.blank(3, 32, 24, 10., mode="video"), np.eye(3))
        self.take.valid[:] = True
        self.take.expression[:, 0] = [0.1, 0.3, 0.6]

    def test_strength_and_angles_match_widget_bounds(self):
        for key, value in (("strength", -1.), ("strength", 3.25), ("neutral", -2), ("eye_strength", 2.5),
                           ("gaze_x", float("nan")), ("head_yaw", 46.), ("smooth", 121), ("gap", 129)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                nodes.GNMEditRetarget.run(self.take, **{key: value})
        result, = nodes.GNMEditRetarget.run(self.take, strength=.5)
        np.testing.assert_array_equal(result.expression, self.take.expression * .5)
        np.testing.assert_array_equal(self.take.expression[:, 0], np.array([.1, .3, .6], dtype=np.float32))

    def test_bad_numeric_controls_fail_before_render_or_inference(self):
        def reject(stage):
            self.fail(f"Unexpected engine access at {stage}")

        assets = types.SimpleNamespace(engine=reject)
        for node, key, value in (
                (nodes.GNMExpressionCurves, "smooth", -2),
                (nodes.GNMExpressionCurves, "smooth", 121),
                (nodes.GNMExpressionCurves, "frame", 1.5),
                (nodes.GNMRefine, "steps", 10001),
                (nodes.GNMToMesh, "frame", True),
                (nodes.GNMRenderPass, "supersample", 0),
                (nodes.GNMRenderPass, "width", -1),
                (nodes.GNMRenderPass, "feather", -1),
                (nodes.GNMRenderPass, "opacity", float("nan")),
                (nodes.GNMRenderVideo, "crf", 52),
                (nodes.GNMRenderVideo, "chunk_size", 0),
                (nodes.GNMRenderVideo, "zoom", float("inf")),
                (nodes.GNMRenderVideo, "line_width", 0)):
            with self.subTest(node=node.__name__, key=key), self.assertRaisesRegex(ValueError, key):
                node.run(assets, self.take, **{key: value})

    def test_valid_scalar_edges_keep_existing_behaviour(self):
        report = dict(valid=[True] * 3, names=["Blink"], values=[[0.], [.25], [1.]])
        fake = types.SimpleNamespace(curves=lambda *a, **kw: report)
        assets = types.SimpleNamespace(engine=lambda stage: contextlib.nullcontext(fake))
        _, _, value = nodes.GNMExpressionCurves.run(assets, self.take, frame=0, smooth=120)
        self.assertAlmostEqual(value, 1.25 / 3)
        result, = nodes.GNMEditRetarget.run(self.take, strength=np.float32(3), smooth=np.int32(0))
        np.testing.assert_array_equal(result.expression, self.take.expression * 3)


class ConnectedFiles(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(self._restore_host, sys.modules.get("folder_paths"))
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_input_directory=lambda: str(self.root / "input"),
            get_output_directory=lambda: str(self.root),
            get_folder_paths=lambda key: [str(self.root / "models")])
        self.enterContext(patch.object(host, "interrupt"))

    @staticmethod
    def _restore_host(previous):
        if previous is None:
            sys.modules.pop("folder_paths", None)
        else:
            sys.modules["folder_paths"] = previous

    @staticmethod
    def graph(kind, name):
        data = {"filename": dict(class_type=kind, inputs=dict(value=name)),
                "load": dict(class_type="GNMLoadTake", inputs=dict(file=["filename", 0]))}
        class Graph:
            has_node = data.__contains__
            get_node = data.__getitem__
        return Graph()

    def test_connected_filename_cache_tracks_content_and_resolves_trimmed_aliases(self):
        f = self.root / "input/演出.npz"
        f.parent.mkdir()
        f.write_bytes(b"take1")

        def fingerprint(node="PrimitiveString", value="演出.npz", source="input"):
            with patch.object(cache, "_context", return_value=(self.graph(node, value), "load")):
                return nodes.GNMLoadTake.IS_CHANGED(file=None, source=source)

        a = fingerprint()
        self.assertEqual(a, fingerprint())
        self.assertEqual(a, nodes.GNMLoadTake.IS_CHANGED(file=f.name, source="input"))
        stamp = f.stat()
        f.write_bytes(b"take2")
        os.utime(f, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertNotEqual(a, fingerprint())
        saved = self.root / "GNM/role_1/take.npz"
        saved.parent.mkdir(parents=True)
        saved.write_bytes(b"role1")
        self.assertEqual(host.take_file("output/GNM", " @role \n"), saved)
        self.assertEqual(fingerprint("PrimitiveStringMultiline", " @role \n", "output/GNM"),
                         nodes.GNMLoadTake.IS_CHANGED(file="@role"))
        self.assertNotEqual(fingerprint("CustomText"), fingerprint("CustomText"))
        self.assertNotEqual(fingerprint(value=["other", 0]), fingerprint(value=["other", 0]))
        self.assertNotEqual(fingerprint(source=None), fingerprint(source=None))

    def test_linked_scope_and_verify_cover_all_groups(self):
        seen = []
        api = types.SimpleNamespace(fingerprint=lambda roots, scope: seen.append(scope) or scope)
        with patch.object(host, "core", return_value=api):
            for options in [dict(scope=None), dict(scope="track", quality=None), dict(scope="shape", verify=None)]:
                with self.subTest(options=options):
                    before = len(seen)
                    nodes.GNMLoadAssets.IS_CHANGED(**options)
                    self.assertEqual(seen[before:], ["all"])
            a = nodes.GNMLoadAssets.IS_CHANGED(root=None)
            b = nodes.GNMLoadAssets.IS_CHANGED(root=None)
            self.assertNotEqual(a, b)

    def test_unused_report_does_not_poll_unrelated_models(self):
        class Prompt:
            data = {"a": dict(inputs={}), "b": dict(inputs={"source": ["a", 0]})}
            all_node_ids = data.keys
            get_node = data.__getitem__

        assets = host.core_module("assets")
        with patch.object(cache, "_context", return_value=(Prompt(), "a")), \
                patch.object(assets, "report", return_value="report") as report:
            nodes.GNMLoadAssets.IS_CHANGED(scope="mapper")
            report.assert_not_called()
            Prompt.data["b"]["inputs"]["source"] = ["a", 1]
            nodes.GNMLoadAssets.IS_CHANGED(scope="mapper")
            report.assert_called_once()


if __name__ == "__main__":
    unittest.main()
