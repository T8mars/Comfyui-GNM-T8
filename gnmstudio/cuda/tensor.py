"""Opt-in, session-local GMR acceleration with native ABI 4 quality checks."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import CudaBackend, _bind_fp32, _CudaFailure
from .. import assets

# Applied to raw GMR outputs, before pooling head identity or converting
# rotation matrices to axis-angle coordinates. Units for translation are m.
_LIMITS = {
    'identity.coefficients': 5e-4,
    'expression.coefficients': 2.5e-4,
    'rotations.rotmats': 5e-6,
    'translation.camera': 2e-6,
}


@dataclass(frozen=True, kw_only=True)
class TensorCoreOptions:
    """A check every N valid calls per signature. Exact returns FP32 every time."""
    check_interval: int = 32
    exact: bool = False

    def __post_init__(self):
        if type(self.check_interval) is not int or not 1 <= self.check_interval <= 64:
            raise ValueError('Tensor Core 核对间隔须为 1 至 64 的整数')
        if type(self.exact) is not bool:
            raise ValueError('Tensor Core 逐帧复核开关必须是布尔值')
        if self.exact:
            object.__setattr__(self, 'check_interval', 1)


class _Unavailable(RuntimeError):
    """An error safe to show in the UI and persist in take metadata."""


def _check_tensor(code):
    if code == 2:
        raise _Unavailable('可用显存不足，已停用 Tensor Core')
    if code:
        raise _Unavailable(f'Tensor Core 执行或完整性检查失败（{int(code)}）')


@lru_cache(maxsize=1)
def _load_library():
    folder = Path(__file__).parent
    manifest = json.loads((folder / 'tensor_runtime.json').read_text('ascii'))
    dll = folder / 'gnm_tensor.dll'
    # The optional extension shares only the verified ABI 4 device allocation.
    # Pin the exact pair, including the owner DLL, before passing its context.
    if (not isinstance(manifest, dict) or manifest.get('abi') != 2 or
            manifest.get('fp32_graph_abi') != 1 or
            manifest.get('fp32_abi') != 4 or manifest.get('target') != 'sm_120' or
            manifest.get('sha256') != assets.digest(assets.signature(dll)) or
            manifest.get('fp32_sha256') != assets.digest(assets.signature(folder / 'gnm_cuda.dll'))):
        raise _Unavailable('Tensor Core 组件与当前 FP32 库不匹配')
    lib = _bind_fp32(ct.CDLL(str(dll)))
    ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int
    lib.gnm_tensor_supported.argtypes = []
    lib.gnm_tensor_create_v2.argtypes = [ct.POINTER(ptr), ptr, size, integer, ptr, integer, integer]
    lib.gnm_tensor_select.argtypes = [ptr, integer, ptr, integer]
    lib.gnm_tensor_bytes.argtypes = [ptr]
    lib.gnm_tensor_bytes.restype = size
    lib.gnm_tensor_run.argtypes = [ptr, integer, integer, ptr, ptr, ct.POINTER(ptr)]
    lib.gnm_tensor_restore.argtypes = [ptr]
    lib.gnm_tensor_destroy.argtypes = [ptr]
    lib.gnm_tensor_destroy.restype = None
    return lib


def _open_library():
    try:
        lib = _load_library()
        if lib.gnm_tensor_supported():
            raise _Unavailable('当前显卡或驱动不支持本版本的 SM 12.0 Tensor Core 加速')
        return lib
    except (OSError, AttributeError, TypeError, ValueError, MemoryError) as exc:
        raise _Unavailable('Tensor Core 组件缺失、损坏或无法载入') from exc


class TensorCoreBackend(CudaBackend):
    """GMR only. Fast mode is sampled. Exact mode always returns the ABI 4 result."""

    def __init__(self, path, *, options=None):
        self.options = TensorCoreOptions() if options is None else options
        if not isinstance(self.options, TensorCoreOptions):
            raise TypeError('请使用 TensorCoreOptions 配置 Tensor Core')
        self._native = None
        self._accel = ct.c_void_p()
        self._tensor_slot = None
        self._extra = 0
        self.fallback_reason = ''
        super().__init__(Path(path))
        if self.digest != assets.files_for('gmr')['model.tflite']:
            raise ValueError('Tensor Core 只适用于已核验的 GMR v4 模型')
        if any(set(sig[2]) != set(_LIMITS) for sig in self.sigs.values()):
            self.fallback_reason = 'GMR 输出与当前 Tensor Core 版本不匹配'
        else:
            try:
                self._native = self.lib if self.fused_graph else _open_library()
            except _Unavailable as exc:
                self.fallback_reason = str(exc)
        self.begin_series()

    @classmethod
    def from_path(cls, path, *, options=None):
        return cls(Path(str(path)) / 'model.tflite', options=options)

    @property
    def active(self):
        return self._native is not None and not self.closed

    @property
    def backend_name(self):
        if self.active and not self.options.exact:
            return 'CUDA Tensor Core'
        return 'CUDA FP32'

    def begin_series(self):
        """Restart sampling and counters without re-enabling a failed accelerator."""
        with self.lock:
            self._since = {}
            self._force = False
            self.tensor_frames = self.fp32_frames = 0
            self.checks = self.different_checks = self.threshold_failures = 0
            self.checked_max_abs = {key: 0.0 for key in _LIMITS}

    def force_check_next(self):
        """Request a comparison at the next valid prediction, e.g. on a shot cut."""
        with self.lock:
            self._force = True

    def status(self):
        with self.lock:
            return dict(active=self.active, backend_name=self.backend_name, fused_graph=self.fused_graph,
                        precision='FP16 split + FP32 accumulation' if self.active and not self.options.exact else 'FP32',
                        exact=self.options.exact, check_interval=self.options.check_interval,
                        tensor_frames=self.tensor_frames, fp32_frames=self.fp32_frames,
                        checks=self.checks, different_checks=self.different_checks,
                        threshold_failures=self.threshold_failures, fallback_reason=self.fallback_reason,
                        tolerances=dict(_LIMITS), checked_max_abs=dict(self.checked_max_abs),
                        extra_workspace_bytes=self._extra if self._accel else 0)

    def _clear_acceleration(self):
        if self._accel:
            self._native.gnm_tensor_destroy(self._accel)
            self._accel = ct.c_void_p()
        self._tensor_slot = None

    def _clear(self):
        # If the transform was interrupted, discard the entire private arena.
        # Never allow an ordinary FP32 call to read a partially packed model.
        self._clear_acceleration()
        super()._clear()

    def _use_stock(self):
        super()._use_stock()
        self._native = None
        if not self.fallback_reason:
            self.fallback_reason = '融合计算图异常，已恢复原版 CUDA FP32'

    def _tensor_run(self, arrays, n):
        slot, plan = self.plans[self.signature]
        if not self._accel:
            _check_tensor(self._native.gnm_tensor_create_v2(
                ct.byref(self._accel), self.ctx, self.capacity, slot,
                plan.commands.ctypes.data, len(plan.commands), int(self.fused_graph)))
            self._extra = int(self._native.gnm_tensor_bytes(self._accel))
            self._tensor_slot = slot
        elif self._tensor_slot != slot:
            _check_tensor(self._native.gnm_tensor_select(
                self._accel, slot, plan.commands.ctypes.data, len(plan.commands)))
            self._tensor_slot = slot
        sizes = np.asarray([x.nbytes for x in arrays], np.int32)
        ptrs = (ct.c_void_p * len(arrays))(*(x.ctypes.data for x in arrays))
        _check_tensor(self._native.gnm_tensor_run(
            self._accel, len(arrays), n, self.offsets.ctypes.data, sizes.ctypes.data, ptrs))

    def _disable(self, reason):
        # We have already restored the original weights and synchronized.
        self._clear_acceleration()
        self._native = None
        self.fallback_reason = reason

    def _record_check(self, result, exact):
        self.checks += 1
        self._since[self.signature] = 0
        self._force = False
        changed = False
        failed = ''
        for key, limit in _LIMITS.items():
            a, b = result[key], exact[key]
            if not np.isfinite(b).all():
                raise _CudaFailure('FP32 对照出现非有限值，请使用 CPU 对照')
            changed |= a.tobytes() != b.tobytes()
            if not np.isfinite(a).all():
                failed = 'Tensor Core 输出包含非有限值'
                continue
            peak = float(np.max(np.abs(a.astype(np.float64) - b)))
            self.checked_max_abs[key] = max(self.checked_max_abs[key], peak)
            if peak > limit and not failed:
                failed = f'Tensor Core 与 FP32 对照超限（{key}）'
        self.different_checks += int(changed)
        if failed:
            self.threshold_failures += 1
            self._disable(failed)
        return bool(failed)

    def _run(self, arrays, input_count, result):
        # Parent has validated the inputs and holds the session lock.
        if not self.active:
            super()._run(arrays, input_count, result)
            self.fp32_frames += 1
            return
        sig = self.signature
        due = self._force or self._since.get(sig, self.options.check_interval) + 1 >= self.options.check_interval
        try:
            self._tensor_run(arrays, input_count)
            if not due:
                due = not all(np.isfinite(x).all() for x in result.values())
            if due:
                _check_tensor(self._native.gnm_tensor_restore(self._accel))
        except (_Unavailable, OSError, MemoryError) as exc:
            # Restore from the independently verified model on any native error.
            # A missing file or failure in the real FP32 backend still propagates.
            self.fallback_reason = str(exc) if isinstance(exc, _Unavailable) else 'Tensor Core 会话异常'
            self._use_stock()
            self._compile(sig)
            super()._run(arrays, input_count, result)
            self.fp32_frames += 1
            return
        if due:
            reference = {key: np.empty_like(v) for key, v in result.items()}
            super()._run(arrays[:input_count] + list(reference.values()), input_count, reference)
            failed = self._record_check(result, reference)
            if failed or self.options.exact:
                for k in result:
                    np.copyto(result[k], reference[k])
                self.fp32_frames += 1
                return
        else:
            self._since[sig] += 1
        self.tensor_frames += 1
