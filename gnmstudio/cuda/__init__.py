"""Optional local CUDA FP32 backend. No CUDA imports or probing outside this module."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import json
import mmap
import os
from pathlib import Path
import threading

import numpy as np

from .. import assets
from .._google.prediction.predictors.backends.base import InferenceBackend
from .graph import Plan, schema, signatures


# Only these two GMR command streams were audited for intermediate tensor
# lifetime, reshape aliases and the exact order of FP32 arithmetic. Any change
# in the planner automatically restores the original separate kernels.
_FUSED_PLANS = {
    'inference': '16405e9f57f282ddfb49f584c5b7888d63f643e196b32fca216de20885872955',
    'inference_with_camera_to_image': '6d35d08109b22110be589ecdf2880af3f99a40dc0ed38b0c1bcb7afc7a80ea7e',
}


class _CudaFailure(RuntimeError):
    """A native dispatch failure eligible for one retry on the stock DLL."""


@lru_cache(maxsize=1)
def _library():
    if os.name!='nt' or ct.sizeof(ct.c_void_p)!=8:
        raise RuntimeError("内置 CUDA 计算库需要 Windows x64")
    path=Path(__file__).with_name('gnm_cuda.dll')
    desc=json.loads(path.with_name('runtime.json').read_text('ascii'))
    if desc.get('abi')!=4 or assets.digest(assets.signature(path))!=desc.get('sha256'):
        raise RuntimeError("CUDA 组件不完整，请重新解压发行包")
    return _bind_fp32(ct.CDLL(str(path)))


def _bind_fp32(lib):
    ptr=ct.c_void_p
    lib.gnm_error.argtypes=[ct.c_int]
    lib.gnm_error.restype=ct.c_char_p
    lib.gnm_create_v2.argtypes=[ct.POINTER(ptr),ct.c_size_t,ptr,ct.c_size_t,ptr,ct.c_int,ptr,ct.c_int]
    lib.gnm_select.argtypes=[ptr,ct.c_int,ct.c_size_t,ptr,ct.c_int]
    lib.gnm_run.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ptr,ct.POINTER(ptr)]
    lib.gnm_destroy.argtypes=[ptr]
    lib.gnm_destroy.restype=None
    return lib


def _check(lib,code):
    if code:
        raise _CudaFailure(f"CUDA FP32 执行失败 ({code}) "+lib.gnm_error(code).decode('ascii','replace'))


class CudaBackend(InferenceBackend):
    """One weight allocation. Up to two lazy graphs share its workspace under a lock."""
    fused_graph=False
    allow_fused_graph=True

    def __init__(self,path,*,landmark_stem=False):
        self.path=path
        self._stem=landmark_stem
        self.lib=self._stock=_library()
        self.lock=threading.RLock()
        self.ctx=ct.c_void_p()
        self.plan=None
        self.plans={}
        self.capacity=0
        self.closed=False
        self.signature=None
        self.file_id=assets.signature(path)
        self.digest=assets.digest(self.file_id)
        allowed={assets.files_for(k)['model.tflite'] for k in ('small','large','gmr')}
        if self.digest not in allowed:
            raise ValueError("CUDA 仅支持已核验的 v4 GLR 与 GMR")
        with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buf:
            self.sigs=signatures(schema.Model.GetRootAs(buf,0))
        if self._stem:
            if self.digest!=assets.files_for('small')['model.tflite']:
                raise ValueError('定位加速仅用于 v4 小模型')
            from .graph import ArraySpec
            idx,inputs,_=self.sigs['serving_default']
            features={'feature':(390,ArraySpec(shape=(1,100,256),dtype=np.dtype('float32')))}
            self.sigs={'serving_default':(idx,inputs,features)}
        elif (self.allow_fused_graph and self.digest==assets.files_for('gmr')['model.tflite'] and
              os.environ.get('GNM_CUDA_FUSED','1').strip()!='0'):
            # No precision change. The optional module also exports ABI 4
            # with two FP32 graph optimizations for verified SM120 hardware.
            try:
                from .tensor import _open_library, _Unavailable
            except ImportError:
                return
            try:
                self.lib=_open_library()
                self.fused_graph=True
            except _Unavailable:
                pass

    @classmethod
    def from_path(cls,path,*,options=None):
        return cls(Path(str(path))/'model.tflite')

    @property
    def signature_names(self):
        return tuple(sorted(self.sigs))

    def get_input_spec(self,*,signature):
        return {k:s for k,(_,s) in self.sigs[signature][1].items()}

    def get_output_spec(self,*,signature):
        return {k:s for k,(_,s) in self.sigs[signature][2].items()}

    def _clear(self):
        if self.ctx:
            self.lib.gnm_destroy(self.ctx)
            self.ctx=ct.c_void_p()
        self.plan=self.signature=None
        self.plans.clear()
        self.capacity=0

    def _use_stock(self):
        # Free via the owner that allocated this context, never the other DLL.
        self._clear()
        if self.fused_graph:
            self.fused_graph=False
            self.lib=self._stock

    def close(self):
        with self.lock:
            self._clear()
            self.closed=True

    def __del__(self):
        if getattr(self,'ctx',None):
            self._clear()

    def _compile(self,signature):
        try:
            if assets.signature(self.path)!=self.file_id:
                raise ValueError('模型在载入时变化，请重新校验')
            if signature in self.plans:
                self._select(*self.plans[signature])
            else:
                self._load(signature)
            self.plan=self.plans[signature][1]
            self.offsets=np.asarray(self.plan.io,dtype=np.int32)
            self.signature=signature
        except BaseException:
            self._clear()
            raise

    def _select(self,slot,plan):
        _check(self.lib,self.lib.gnm_select(self.ctx,slot,plan.capacity,
                                            plan.commands.ctypes.data,len(plan.commands)))

    def _load(self,signature):
        with self.path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
            # Verify the mapped bytes before preparing native commands and pointers.
            if hashlib.sha256(data).hexdigest()!=self.digest:
                raise ValueError('模型在载入时变化，请重新校验')
            model=schema.Model.GetRootAs(data,0)
            plan=Plan(model,data,self.sigs[signature],landmark_stem=self._stem)
            if self.fused_graph and hashlib.sha256(plan.commands).hexdigest()!=_FUSED_PLANS.get(signature):
                raise _CudaFailure('GMR 计算图与融合版本不匹配')
            # The second signature must agree on every source byte, alignment
            # gap and destination. Still verify the mapped file on first use.
            if (len(self.plans)==1 and plan.capacity<=self.capacity and
                    np.array_equal(self.plan.upload,plan.upload)):
                slot=1
                self._select(slot,plan)
            else:
                self._clear()
                slot=0
                # The two pinned GMR plans differ by 5,888 bytes. Reserve
                # one additional 8 KiB block, even if the smaller ran first.
                self.capacity=plan.capacity+(8192 if len(self.sigs)>1 else 0)
                ptr=np.frombuffer(data,np.uint8,count=1).ctypes.data
                _check(self.lib,self.lib.gnm_create_v2(ct.byref(self.ctx),self.capacity,ptr,len(data),
                                                      plan.upload.ctypes.data,len(plan.upload),
                                                      plan.commands.ctypes.data,len(plan.commands)))
            self.plans[signature]=(slot,plan)

    def __call__(self,inputs,*,signature):
        with self.lock:
            if self.closed:
                raise RuntimeError('CUDA 会话已释放')
            expected=self.get_input_spec(signature=signature)
            if set(inputs)!=set(expected):
                raise ValueError('CUDA 输入与签名不一致')
            arrays=[]
            for k,spec in expected.items():
                v=np.ascontiguousarray(inputs[k])
                if v.shape!=spec.shape or v.dtype!=spec.dtype:
                    raise ValueError('CUDA 输入尺寸或数据类型错误 '+k)
                arrays.append(v)
            try:
                if self.signature!=signature:
                    self._compile(signature)
                result={k:np.empty(spec.shape,spec.dtype) for k,(_,spec) in self.plan.outputs.items()}
                arrays.extend(result.values())
                self._run(arrays,len(inputs),result)
                if not all(np.isfinite(x).all() for x in result.values()):
                    raise _CudaFailure("CUDA 模型出现非有限值，请使用 CPU 对照")
            except (_CudaFailure,OSError,MemoryError):
                if self.fused_graph:
                    self._use_stock()
                    return self(inputs,signature=signature)
                self._clear()
                raise
            except BaseException:
                self._clear()
                raise
            return result

    def _run(self,arrays,input_count,result):
        """Dispatch validated I/O while holding the session lock."""
        sizes=np.asarray([x.nbytes for x in arrays],np.int32)
        ptrs=(ct.c_void_p*len(arrays))(*(x.ctypes.data for x in arrays))
        _check(self.lib,self.lib.gnm_run(self.ctx,len(arrays),input_count,
                                         self.offsets.ctypes.data,sizes.ctypes.data,ptrs))


class StandardCudaBackend(CudaBackend):
    """Use the original FP32 graph in this session, independent of other engines."""
    allow_fused_graph=False
