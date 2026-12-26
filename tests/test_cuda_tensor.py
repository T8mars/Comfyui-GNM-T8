"""Tensor Core dispatch and guard policy, with optional native GMR tests."""
from __future__ import annotations

import ctypes as ct
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

HAS_LITERT = find_spec('ai_edge_litert') is not None
ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get('GNM_TEST_MODELS', ROOT / 'models'))


@unittest.skipUnless(HAS_LITERT, 'requires LiteRT schema bindings')
class Guards(unittest.TestCase):
    def setUp(self):
        from gnmstudio.cuda import tensor
        self.tensor = tensor
        self.keys = tuple(tensor._LIMITS)
        self.raw = {key: np.zeros((1, 4), np.float32) for key in self.keys}
        self.base = {key: np.zeros_like(v) for key, v in self.raw.items()}

        def reference(session, arrays, input_count, result):
            for key in result:
                np.copyto(result[key], self.base[key])

        original = patch.object(tensor.CudaBackend, '_run', new=reference)
        original.start()
        self.addCleanup(original.stop)
        self.make()

    def make(self, **options):
        b = self.tensor.TensorCoreBackend.__new__(self.tensor.TensorCoreBackend)
        self.backend = b
        b.lock = threading.RLock()
        b.closed = False
        b.options = self.tensor.TensorCoreOptions(**options)
        b.fallback_reason = ''
        b._extra = 0
        b._accel = ct.c_void_p()
        b._tensor_slot = None
        b._native = SimpleNamespace(gnm_tensor_restore=Mock(return_value=0))
        b._clear = Mock()
        b._compile = Mock()
        b.begin_series()

        def run(arrays, count):
            for dest, key in zip(arrays[count:], self.raw):
                np.copyto(dest, self.raw[key])

        b._tensor_run = Mock(side_effect=run)

    def frame(self, sig='inference'):
        out = {key: np.empty_like(v) for key, v in self.raw.items()}
        self.backend.signature = sig
        self.backend._run([np.zeros(1, np.uint8), *out.values()], 1, out)
        json.dumps(self.backend.status(), allow_nan=False)
        return out

    def test_options_and_exact_override(self):
        opts = self.tensor.TensorCoreOptions
        self.assertEqual(opts().check_interval, 32)
        self.assertEqual(opts(exact=True, check_interval=40).check_interval, 1)
        for bad in (0, -1, 65, True, 3.5, None):
            with self.subTest(interval=bad):
                self.assertRaises(ValueError, opts, check_interval=bad)
        self.assertRaises(ValueError, opts, exact=1)
        self.assertRaises(TypeError, self.tensor.TensorCoreBackend, 'empty', options='tensor')

    def test_cadence_per_signature_and_cut(self):
        self.make(check_interval=3)
        b = self.backend
        self.assertEqual(b.backend_name, 'CUDA Tensor Core')
        for sig, expected in [('a', 1), ('a', 1), ('b', 2), ('a', 2), ('a', 3), ('b', 3)]:
            self.frame(sig)
            self.assertEqual(b.checks, expected)
        b.force_check_next()
        self.frame('b')
        self.assertEqual((b.checks, b.tensor_frames, b.fp32_frames), (4, 7, 0))
        b.begin_series()
        self.assertEqual((b.checks, b.tensor_frames, b.fp32_frames), (0, 0, 0))
        self.frame('a')
        self.assertEqual(b.checks, 1)
        self.assertTrue(b.active)
        self.assertFalse(b._clear.called)

    def test_in_tolerance_keeps_fast_result_on_checked_frames(self):
        self.make(check_interval=1)
        self.raw[self.keys[0]][0, 0] = np.float32(1e-6)
        for _ in range(3):
            out = self.frame()
            np.testing.assert_array_equal(out[self.keys[0]], self.raw[self.keys[0]])
        s = self.backend.status()
        self.assertEqual((s['tensor_frames'], s['different_checks'], s['checks']), (3, 3, 3))
        self.assertEqual(s['threshold_failures'], 0)
        self.assertGreater(s['checked_max_abs'][self.keys[0]], 0)
        s['checked_max_abs'][self.keys[0]] = 9
        s['tolerances'][self.keys[0]] = 9
        self.assertLess(self.backend.status()['checked_max_abs'][self.keys[0]], 1)
        self.assertLess(self.backend.status()['tolerances'][self.keys[0]], 1)

    def test_exact_returns_original_bytes_even_for_signed_zero(self):
        self.make(exact=True)
        for x in [-0.0, 1e-6, 0.0]:
            self.raw[self.keys[0]][0, 0] = x
            out = self.frame()
            for key in out:
                self.assertEqual(out[key].tobytes(), self.base[key].tobytes())
        s = self.backend.status()
        self.assertEqual(s['backend_name'], 'CUDA FP32')
        self.assertEqual((s['tensor_frames'], s['fp32_frames'], s['checks'], s['different_checks']), (0, 3, 3, 2))

    def test_each_limit_replaces_current_frame_and_disable_survives_restart(self):
        for key, limit in self.tensor._LIMITS.items():
            with self.subTest(key=key):
                self.make(check_interval=1)
                self.raw[key][0, 0] = limit * 1.1
                out = self.frame()
                self.assertEqual(out[key].tobytes(), self.base[key].tobytes())
                self.assertFalse(self.backend.active)
                s = self.backend.status()
                self.assertIn(key, s['fallback_reason'])
                self.assertEqual((s['threshold_failures'], s['fp32_frames'], s['tensor_frames']), (1, 1, 0))
                self.backend.begin_series()
                self.backend.force_check_next()
                self.frame()
                self.assertEqual(self.backend.status()['fallback_reason'], s['fallback_reason'])
                self.assertEqual(self.backend._tensor_run.call_count, 1)
                self.assertEqual((self.backend.fp32_frames, self.backend.checks), (1, 0))
                self.raw[key].fill(0)

    def test_nonfinite_result_between_checks_is_immediately_replaced(self):
        for x in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=x):
                self.make()
                self.frame()
                self.raw[self.keys[0]][0, 0] = x
                result = self.frame()
                self.assertTrue(np.isfinite(result[self.keys[0]]).all())
                self.assertEqual(self.backend.checks, 2)
                self.assertFalse(self.backend.active)
                self.raw[self.keys[0]].fill(0)

    def test_failed_reference_is_never_hidden(self):
        self.base[self.keys[1]][0, 1] = np.nan
        with self.assertRaisesRegex(RuntimeError, 'FP32'):
            self.frame()

    def test_native_failure_reloads_original_model_and_omits_file_paths(self):
        self.backend._tensor_run.side_effect = OSError('private path')
        out = self.frame()
        self.assertTrue(all(np.array_equal(v, self.base[k]) for k, v in out.items()))
        self.backend._clear.assert_called_once_with()
        self.backend._compile.assert_called_once_with('inference')
        self.assertFalse(self.backend.active)
        self.assertEqual(self.backend.fp32_frames, 1)
        self.assertNotIn('private path', json.dumps(self.backend.status()))

    def test_failed_restore_forces_clean_reload(self):
        self.backend._native.gnm_tensor_restore.return_value = 2
        self.frame()
        self.backend._clear.assert_called_once_with()
        self.backend._compile.assert_called_once()
        self.assertIn('显存', self.backend.fallback_reason)

    def test_missing_or_unsupported_component_is_optional(self):
        for failure in [FileNotFoundError('private path'), ValueError('bad manifest'), AttributeError('bad export')]:
            with patch.object(self.tensor, '_load_library', side_effect=failure):
                with self.assertRaisesRegex(self.tensor._Unavailable, '组件'):
                    self.tensor._open_library()
        with patch.object(self.tensor, '_load_library', return_value=SimpleNamespace(gnm_tensor_supported=lambda: 209)):
            with self.assertRaisesRegex(self.tensor._Unavailable, 'SM 12.0'):
                self.tensor._open_library()


@unittest.skipUnless(HAS_LITERT and os.environ.get('GNM_TEST_CUDA') == '1',
                     'requires verified local GMR and SM120 CUDA hardware')
class NativeTensor(unittest.TestCase):
    def test_alternating_signatures_and_original_bytes(self):
        from gnmstudio import assets
        from gnmstudio.cuda import CudaBackend
        from gnmstudio.cuda.tensor import TensorCoreBackend, TensorCoreOptions
        path = assets.resolve(MODELS, 'gmr') / 'model.tflite'
        with patch.dict(os.environ, GNM_CUDA_FUSED='0'):
            fp32 = CudaBackend(path)
            self.assertFalse(fp32.fused_graph)
        self.addCleanup(fp32.close)
        with patch.dict(os.environ, GNM_CUDA_FUSED='1'):
            fused = CudaBackend(path)
            backend = TensorCoreBackend(path, options=TensorCoreOptions(exact=True))
        self.addCleanup(fused.close)
        self.addCleanup(backend.close)
        self.assertTrue(backend.active, backend.fallback_reason)
        rng = np.random.default_rng(447)
        image = rng.integers(0, 256, (1, 252, 252, 3), np.uint8)
        matrix = np.asarray([[[290, 0, 125.5], [0, 290, 125.5], [0, 0, 1]]], np.float32)
        for sig in ('inference_with_camera_to_image', 'inference') * 2:
            spec = backend.get_input_spec(signature=sig)
            inputs = {'color_image': image}
            if 'camera_to_image' in spec:
                inputs['camera_to_image'] = matrix
            before = fp32(inputs, signature=sig)
            after = fused(inputs, signature=sig)
            trial = backend(inputs, signature=sig)
            self.assertEqual(set(before), set(trial))
            self.assertTrue(fused.fused_graph)
            self.assertTrue(backend.status()['fused_graph'])
            for name in before:
                self.assertEqual(after[name].tobytes(), before[name].tobytes())
                self.assertEqual(trial[name].tobytes(), before[name].tobytes())
        self.assertTrue(backend.active, backend.fallback_reason)
        self.assertEqual(len(backend.plans), 2)
        self.assertEqual((backend.checks, backend.fp32_frames), (4, 4))
        self.assertGreater(backend.status()['extra_workspace_bytes'], 0)
        backend.close()
        self.assertFalse(backend.ctx or backend._accel)
        self.assertRaises(RuntimeError, backend, inputs, signature=sig)

    def test_fused_failure_and_missing_component_replay_the_current_frame(self):
        from gnmstudio import assets, cuda
        from gnmstudio.cuda import tensor
        path = assets.resolve(MODELS, 'gmr') / 'model.tflite'
        sig = 'inference'
        inputs = {'color_image': np.random.default_rng(421).integers(0, 256, (1, 252, 252, 3), np.uint8)}
        with patch.dict(os.environ, GNM_CUDA_FUSED='0'):
            stock = cuda.CudaBackend(path)
        try:
            expected = stock(inputs, signature=sig)
            owner = stock.lib
        finally:
            stock.close()
        for case in ('missing', 'layout', 'gnm_create_v2', 'gnm_run', 'gnm_tensor_create_v2'):
            with self.subTest(case=case), patch.dict(os.environ, GNM_CUDA_FUSED='1'):
                if case == 'missing':
                    with patch.object(tensor, '_load_library', side_effect=FileNotFoundError()):
                        candidate = cuda.CudaBackend(path)
                    self.assertFalse(candidate.fused_graph)
                elif case == 'gnm_tensor_create_v2':
                    candidate = tensor.TensorCoreBackend(path)
                    self.assertTrue(candidate.active)
                else:
                    candidate = cuda.CudaBackend(path)
                    self.assertTrue(candidate.fused_graph)
                try:
                    if case in ('layout', 'missing'):
                        with patch.dict(cuda._FUSED_PLANS, {sig: 'changed'}):
                            result = candidate(inputs, signature=sig)
                    else:
                        # Inject cudaErrorMemoryAllocation without filling VRAM.
                        with patch.object(candidate.lib, case, return_value=2) as fail:
                            result = candidate(inputs, signature=sig)
                        fail.assert_called_once()
                    self.assertIs(candidate.lib, owner)
                    self.assertFalse(candidate.fused_graph)
                    if case == 'gnm_tensor_create_v2':
                        self.assertFalse(candidate.active)
                        self.assertIn('显存', candidate.fallback_reason)
                    for key in expected:
                        self.assertEqual(result[key].tobytes(), expected[key].tobytes())
                finally:
                    candidate.close()


class GraphManifest(unittest.TestCase):
    def test_stock_pair_and_fused_sources_are_pinned(self):
        folder = ROOT / 'gnmstudio/cuda'
        stock = json.loads((folder / 'runtime.json').read_text('ascii'))
        metadata = json.loads((folder / 'tensor_runtime.json').read_text('ascii'))
        self.assertEqual((stock['abi'], metadata['fp32_abi'], metadata['abi'], metadata['fp32_graph_abi']),
                         (4, 4, 2, 1))
        self.assertEqual(stock['sha256'], metadata['fp32_sha256'])
        for field, name in [('fp32_sha256', 'gnm_cuda.dll'), ('sha256', 'gnm_tensor.dll'),
                            ('fp32_graph_sha256', 'exact_ops.cuh'), ('source_sha256', 'tensor_kernels.cu'),
                            ('base_source_sha256', 'kernels.cu')]:
            self.assertEqual(metadata[field], hashlib.sha256((folder / name).read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
