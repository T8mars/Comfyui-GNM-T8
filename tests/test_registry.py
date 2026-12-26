"""Packaging and parsing invariants, with no online registry calls."""
import typing
import types
import unittest

from gnmstudio import __version__
from gnmstudio.routing_types import key_annotation
from tools import verify_registry


class TestPublisher(unittest.TestCase):
    def test_version_requirements_and_eight_workflows(self):
        self.assertEqual(verify_registry.metadata(), __version__)
        names = verify_registry.expected_files(verify_registry.ROOT)
        self.assertIn("gnmstudio/routing_types.py", names)
        self.assertIn("gnmstudio/_google/LICENSE", names)
        self.assertIn("ComfyUI_GNM/extension.py", names)
        self.assertIn("examples/Workflow-Media/素材/dual.mp4", names)
        self.assertFalse(any(n.startswith(("desktop/", "tests/", "tools/", "runtime/", "models/"))
                             or n.endswith((".onnx", ".tflite", ".exe")) for n in names))

    def test_annotations_do_not_run_python(self):
        key = typing.List
        calls = []
        module = types.ModuleType("routing")
        module.Key = key
        ns = {"routing": module, "Alias": key, "Optional": typing.Optional,
              "typing": typing, "ping": lambda: calls.append(1)}
        for name in ("Key", "Alias[int]", "routing.Key[object] | None", "'Key[object]'",
                     "Optional[routing.Key[int]]", "typing.Union[None, Key[int]]",
                     "Key[jt.Float[jt.Array, '... N 3']]", "Key[ping()]"):
            with self.subTest(name=name):
                self.assertTrue(key_annotation(name, key, ns))
        for name in ("list[Key[int]]", "NotKey", "tuple[str, Key]", "ping()", "ping().Key",
                     "typing.Callable[[Key], str]", "Key[", "str | bytes", "unknown.Key"):
            with self.subTest(name=name):
                self.assertFalse(key_annotation(name, key, ns))
        self.assertEqual(calls, [])
