"""Verified split of the pinned v4 Edge XXS landmark model.

The encoder runs on a separate CUDA stream. The CPU delegate runs the
remaining layers including each reduction and nonlinearity. Only the small
100×256 feature tensor crosses back. Never replace a recurrent crop with
an approximate one when the CPU delegate's accumulation order differs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import threading

import numpy as np

from . import CudaBackend
from .. import assets

SIGNATURE = 'serving_default'
BACKEND = 'CUDA FP32 + LiteRT CPU'


def _tail(data, threads):
    from ai_edge_litert.interpreter import Interpreter
    from ai_edge_litert.tools import flatbuffer_utils as flat

    # Build a transient read-only view of the tail. Keep the original model
    # and all tensor indices intact. Do not write a model cache to disk.
    model = flat.convert_bytearray_to_object(data)
    graph, = model.subgraphs
    sig, = model.signatureDefs
    if (len(graph.operators) != 577 or sig.signatureKey != b'serving_default'
            or list(graph.operators[72].outputs) != [390]
            or tuple(graph.tensors[390].shape) != (1, 100, 256)):
        raise ValueError('小模型图与验证版本不一致')
    produced = {int(i) for op in graph.operators[:73] for i in op.outputs}
    used = {int(i) for op in graph.operators[73:] for i in op.inputs}
    if produced & used != {390} or set(graph.inputs) & used:
        raise ValueError('定位模型分段存在额外输入')
    graph.operators = graph.operators[73:]
    graph.inputs = np.array([390], np.int32)
    sig.inputs[0].tensorIndex = 390
    raw = bytes(flat.convert_object_to_bytearray(model))
    runner = Interpreter(model_content=raw, num_threads=threads)
    runner.allocate_tensors()
    output = {entry.name.decode('utf8'): int(entry.tensorIndex) for entry in sig.outputs}
    if (runner.get_input_details()[0]['index'] != 390 or
            set(output.values()) != {int(x['index']) for x in runner.get_output_details()}):
        raise ValueError('定位模型签名不匹配')
    return runner, output


class SplitLandmarks:
    """Keep CPU specs, dynamically select a numerically compatible encoder."""

    def __init__(self, reference, path, threads, *, reopen=None):
        self._reference = reference
        self._reopen = reopen
        self.runs = 0
        self._lock = threading.RLock()
        self._stem = self._tail = None
        self._closed = False
        self.compared = 0
        self._signature_names = reference.signature_names
        self._input = reference.get_input_spec(signature=SIGNATURE)
        self._output = reference.get_output_spec(signature=SIGNATURE)
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != assets.files_for('small')['model.tflite']:
            raise ValueError('小模型在读取时发生变化')
        try:
            self._tail, self._outputs = _tail(data, threads)
            self._stem = CudaBackend(Path(path), landmark_stem=True)
            # Structured edges and non-uniform colour exercise both signs,
            # seams, borders and the CPU delegate selected by this machine.
            rng = np.random.default_rng(42073)
            sample = rng.integers(0, 256, size=(1, 448, 448, 3), dtype=np.uint8)
            self._compare({'image': sample})
            yy, xx = np.indices((448, 448))
            sample[0] = np.stack((xx % 256, yy % 256, ((xx+yy)//13 % 2)*255), axis=-1)
            self._compare({'image': sample})
        except BaseException:
            self._drop_encoder()
            raise

    @property
    def signature_names(self):
        return self._signature_names

    def get_input_spec(self, *, signature):
        if signature != SIGNATURE:
            raise ValueError('不支持该定位签名')
        return self._input

    def get_output_spec(self, *, signature):
        if signature != SIGNATURE:
            raise ValueError('不支持该定位签名')
        return self._output

    @property
    def active(self):
        return self._stem is not None

    def _drop_encoder(self):
        if self._stem is not None:
            self._stem.close()
        self._stem = self._tail = None

    def close(self):
        with self._lock:
            self._drop_encoder()
            if self._reference is not None:
                self._reference.close()
                self._reference = None
            self._reopen = None
            self._closed = True

    def _run(self, inputs):
        feature = self._stem(inputs, signature=SIGNATURE)['feature']
        self._tail.set_tensor(390, feature)
        self._tail.invoke()
        result = {key: self._tail.get_tensor(i) for key, i in self._outputs.items()}
        if not all(np.isfinite(v).all() for v in result.values()):
            raise RuntimeError('定位模型产生非有限值')
        return result

    def _compare(self, inputs):
        expected = self._reference(inputs, signature=SIGNATURE)
        actual = self._run(inputs)
        if (actual.keys() != expected.keys() or
                any(not np.array_equal(v, expected[k]) for k, v in actual.items())):
            raise ValueError('显卡与 CPU 定位自检不一致')
        self.compared += 1
        return actual

    def __call__(self, inputs, *, signature):
        with self._lock:
            if self._closed:
                raise RuntimeError('定位会话已释放')
            self.get_input_spec(signature=signature)
            if self._stem is None:
                return self._cpu(inputs, signature)
            try:
                if self._reference is None:
                    actual = self._run(inputs)
                else:
                    actual = self._compare(inputs)
            except (RuntimeError, ValueError, OSError, MemoryError, KeyError, TypeError, AttributeError):
                # The first real crop is checked against the complete CPU
                # model. A later driver failure also retries the same crop,
                # using only the original, verified files.
                self._drop_encoder()
                return self._cpu(inputs, signature)
            if self._reference is not None:
                self._reference.close()
                self._reference = None
            self.runs += 1
            return actual

    def _cpu(self, inputs, signature):
        if self._reference is None:
            if self._reopen is None:
                raise RuntimeError('定位加速中断，请重新载入 CPU 定位模型')
            self._reference = self._reopen()
        return self._reference(inputs, signature=signature)
