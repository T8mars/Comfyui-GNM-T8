"""Shared public API. No I/O, accelerator probing or model creation at import."""
from __future__ import annotations
import hashlib, json, math, time, threading, os
from functools import lru_cache
from pathlib import Path
from functools import wraps
from collections import OrderedDict
import cv2
import numpy as np
from . import assets, aux_assets
from . import render as raster
from .assets import fingerprint
from .takes import (Track,Take,blank,initialize,save_take,load_take,save_track,load_track,recorded_last_duration,
                    save_curves,edit,repeat_template,parse_cuts)
from .render import save_mesh
from .animation import save_live2d, save_animation
from .repair import shot_bounds, video_sample_hash, video_content_hash
from .device_benchmark import benchmark_device, benchmark_tensor

# GLR always uses the same FP32 path for the three NVIDIA choices.
# Only the 3D predictor can request Tensor Core arithmetic.
TENSOR_DEVICES = ("tensor", "tensor_exact")
CUDA_DEVICES = ("cuda", "cuda_base", *TENSOR_DEVICES)
GPU_DEVICES = ("gpu", *CUDA_DEVICES)

LOCAL_EXPRESSIONS={
    'smile':('lip_corner_puller_l','lip_corner_puller_r'),
    'blink_left':('eyes_closed_l',),
    'blink_right':('eyes_closed_r',),
    'jaw':('jaw_drop',),
    'brows':('inner_brow_raiser_l','inner_brow_raiser_r','outer_brow_raiser_l','outer_brow_raiser_r'),
    'pucker':('lip_pucker_l','lip_pucker_r'),
    'cheeks':('cheek_puff_l','cheek_puff_r'),
}

@lru_cache(maxsize=1)
def _dxcompiler():
    # Dawn loads DXC by basename. Preload only the verified local x64 build.
    import ctypes
    libs=[]
    folder=Path(__file__).resolve().parent/'dxc'
    for name,sha in [('dxil.dll','5f85c590a2580c261c8969d1667b8ffeb9bd4bb4e983e067ec880ae4e7039b85'),
                     ('dxcompiler.dll','518cca724267f5d89e1ab5610b70cdcb29311ed65bb9f20ce956f451e7245238')]:
        path=folder/name
        if assets.digest(assets.signature(path))!=sha: raise RuntimeError('DirectX 组件校验失败 '+name)
        libs.append(ctypes.WinDLL(str(path)))
    return libs

def _progress(cb,i,n,msg):
    if cb: cb(i,n,msg)

def _locked(fn):
    @wraps(fn)
    def call(self,*a,**kw):
        with self._mutex: return fn(self,*a,**kw)
    return call

def _stage(name):
    """Free large backend buffers on cancellation, failure and in low-memory mode."""
    def decorate(fn):
        @wraps(fn)
        def call(self,*a,**kw):
            with self._mutex:
                try:
                    result=fn(self,*a,**kw)
                except BaseException:
                    self.release(name)
                    raise
                if self.low_memory:
                    self.release(name)
                return result
        return call
    return decorate

def _rgb(image):
    a=np.asarray(image)
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8:
        raise ValueError("需要 RGB uint8 三通道图像")
    return np.ascontiguousarray(a)

def _box(box,w,h):
    if box is None: return None
    a=np.asarray(box,np.float32).reshape(4)
    if not np.isfinite(a).all() or np.min(a[2:]-a[:2])<2 or min(a[2],w)<=max(a[0],0) or min(a[3],h)<=max(a[1],0):
        raise ValueError("人脸框应为图像内的 x1,y1,x2,y2")
    return a

def preview(image,track,index=0):
    im=_rgb(image).copy()
    if not track.valid[index]: return im
    scale=np.array([im.shape[1]/track.width,im.shape[0]/track.height])
    x,y,r,b=np.round(track.boxes[index]*np.tile(scale,2)).astype(int)
    cv2.rectangle(im,(x,y),(r,b),(83,222,184),2,cv2.LINE_AA)
    if np.any(track.points[index]):
        for u,v in np.rint(track.points[index]*scale).astype(int):
            cv2.circle(im,(u,v),max(1,min(im.shape[:2])//750),(255,206,105),-1,cv2.LINE_AA)
    return im

def _rectangle(xy):
    from ._google.prediction.predictors.core.rectangle import Rectangle
    return Rectangle(top_left=xy[:2],size=xy[2:]-xy[:2])

def _crop_grid(xy):
    # Snap the crop only, never the measured landmark coordinates. A 1/32 px
    # interpolation grid with ties at the lower coordinate limits feedback
    # from subpixel noise. Hosts can still land on opposite sides of a tie.
    scaled = np.asarray(xy, dtype=np.float64) * 32
    return (np.ceil(scaled - 0.5) / 32).astype(np.float32)


class _PortableLandmarks:
    """Keep iterative detector crops on the same grid as subsequent frames."""
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def roi_from_box(self, box):
        return self.model.roi_from_box(_rectangle(_crop_grid(box.xyxy)))


def _measure(model,im,roi):
    result=model.predict_from_image(im,roi=model.roi_from_box(_rectangle(roi)))
    pts=result.image_coordinates[0]
    sig=result.image_sigmas[0]
    err=np.median(result.normalized_sigmas[0])
    if not np.isfinite(pts).all() or not np.isfinite(sig).all() or not np.isfinite(err) or err>.05: return None
    lo,hi=pts.min(0),pts.max(0)
    w,h=im.shape[1],im.shape[0]
    if np.min(hi-lo)<6 or np.any((hi+lo)/2 < 0) or np.any((hi+lo)/2 >= (w,h)): return None
    return np.r_[lo,hi],pts,sig.reshape(729,-1).mean(axis=1,keepdims=True)

def _accept_review(track,index,result):
    """Replace observations only. The small model owns the recurrent crop and GMR input."""
    if result is None:
        return False
    bbox,points,sigmas=result
    box=track.boxes[index]
    diagonal=np.linalg.norm(box[2:]-box[:2])
    # Reject another face or a partial detection. These are consistency
    # guards against the original observation, not confidence estimates.
    if (not diagonal>0 or not .65*diagonal<=np.linalg.norm(bbox[2:]-bbox[:2])<=1.45*diagonal
            or np.linalg.norm((box[:2]+box[2:]-bbox[:2]-bbox[2:])*.5)>.12*diagonal
            or np.median(np.linalg.norm(points-track.points[index],axis=1))>.08*diagonal
            or np.median(sigmas)>1.5*np.median(track.sigmas[index])):
        return False
    track.points[index],track.sigmas[index]=points,sigmas
    return True

def _camera(w,h):
    f=math.hypot(w,h)*.866025403784
    return np.array([[f,0,w*.5],[0,f,h*.5],[0,0,1]],np.float32)

def _is_cut(previous,current):
    """Measure the image area shared by both frames, without persistent black borders."""
    diff=cv2.absdiff(previous,current)
    if diff.mean()>32:
        return True
    # Trim only edge-connected matte rows/columns. Keep dark regions inside the
    # image and a minimum area so a blinking cursor on a black frame is not a cut.
    active=np.maximum(previous,current).max(axis=2)>12
    rows=np.flatnonzero(active.any(axis=1))
    cols=np.flatnonzero(active.any(axis=0))
    if not len(rows) or not len(cols):
        return False
    crop=diff[rows[0]:rows[-1]+1,cols[0]:cols[-1]+1]
    return bool(.25*diff.size<=crop.size<diff.size and crop.mean()>32)

def parse_camera(camera):
    """Parse measured full-resolution intrinsics. Cropping belongs to the predictor."""
    if camera is None or (isinstance(camera,str) and not camera.strip()):
        return None
    if isinstance(camera,str):
        camera=camera.replace('，',',').replace(',',' ').split()
    try:
        a=np.asarray(camera,dtype=np.float64)
    except (TypeError,ValueError) as exc:
        raise ValueError('相机内参请填写 fx, fy, cx, cy，单位为像素') from exc
    if a.shape==(4,):
        fx,fy,cx,cy=a
        a=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
    if (a.shape!=(3,3) or not np.isfinite(a).all() or abs(a).max()>1e8
            or min(a[0,0],a[1,1])<=1e-6 or a[1,0]!=0 or not np.array_equal(a[2],[0,0,1])):
        raise ValueError('相机内参应为 fx, fy, cx, cy，焦距必须大于零')
    return a.astype(np.float32)

def depth_ranges(take):
    """Precompute one stable range per cut for a sequence, including repeated renders."""
    if take.mode!='video':
        return {}
    starts=np.r_[0,np.flatnonzero(np.diff(take.shots))+1,len(take)]
    ranges={}
    for start,stop in zip(starts,starts[1:]):
        z=take.translation[start:stop,2][take.valid[start:stop]]
        if len(z):
            mid=float(np.median(z))
            ranges[int(take.shots[start])]=(max(.001,mid-.25),max(.002,mid+.25))
    return ranges

class Engine:
    """An independent local session. Owned objects never enter host model management."""
    def __init__(self,root,device='auto',quality='fast',threads=0,low_memory=False,*,split_tracking=True,portable_crops=False):
        self.roots=assets.roots_of(root)
        self.device=device.lower()
        if self.device not in ('cpu','auto',*GPU_DEVICES): raise ValueError("未知设备")
        if quality not in ('fast','quality','review'): raise ValueError("未知质量模式")
        self.quality=quality
        self.low_memory=bool(low_memory)
        self.split_tracking=bool(split_tracking)
        self.portable_crops=bool(portable_crops)
        self.threads=int(threads) or min(8,os.cpu_count() or 4)
        if not 1<=self.threads<=256: raise ValueError("无效的线程数")
        self.logs=[]
        self._tensor_unavailable=False
        self._models={}
        self._mutex=threading.RLock()
        self._geometry=OrderedDict()
        self._neutral=None
        self._mapped=OrderedDict()
        self._expression_basis=None
        self._fit_session=None
        self._render_pool=None
        self._groups=None
        self._guard=None
        self._guard_revision=None
        self._log('Auto 使用已验证的 CPU FP32 路径，可单独测试 LiteRT GPU' if self.device=='auto' else '预测设备请求 '+self.device.upper())
        if self.device=='gpu': self._log('实验 GPU 使用 CPU 定位和 LiteRT WebGPU 三维预测，建议先与 CPU 对照。')
        if self.device in ('cuda','cuda_base'): self._log('CUDA 模式使用独立 FP32 预测。小模型定位经数值自检后可由显卡计算前段，CPU 负责后段及跟踪。')
        if self.device=='tensor':
            self._log('Tensor Core 加速仅用于三维预测。定期抽帧与 CUDA FP32 比对，超差自动回退。')
        if self.device=='tensor_exact':
            self._log('Tensor Core 核验会逐帧双算。输出取与原有 CUDA FP32 逐值相同的结果，耗时更长。')
        if self.portable_crops:
            self._log('跨平台裁剪 · 自动跟踪框对齐至 1/32 像素，保留原始关键点。')
        if quality=='review':
            self._log('大模型复核 · 固定小模型跟踪框，仅更新关键点和不确定度。')

    def _log(self,s):
        self.logs.append(str(s))
        del self.logs[:-32]

    def report(self,verify=False,*,include_body=True):
        return assets.report(self.roots,verify,include_body=include_body)+'\n'+'\n'.join(self.logs)

    @_locked
    def download(self,pack='basic',progress=None,*,source='mirror'):
        return assets.download(self.roots,pack,progress,source=source)

    def _release(self,key):
        entry=self._models.pop(key,None)
        if entry:
            backend=getattr(entry[1],'backend',None)
            if hasattr(backend,'close'): backend.close()
        if key=='head':
            if self._render_pool is not None:
                self._render_pool.shutdown(wait=True)
                self._render_pool=None
            if self._fit_session is not None:
                self._fit_session.close()
                self._fit_session=None
            self._groups=None
            self._neutral=None
            self._geometry.clear()
        if key=='mapper':
            self._mapped.clear()

    @_locked
    def release(self,stage='all'):
        """Evict one session's owned objects. Never flush a host's allocator."""
        stages={'track':('small','large'),'predict':('gmr',),
                'shape':('head','openxr','body'),'mapper':('mapper',)}
        if stage=='all':
            return self.close()
        if stage not in stages:
            raise ValueError('未知模型阶段 '+str(stage))
        for key in stages[stage]:
            self._release(key)
        if stage=='track':
            self._guard=None
            self._guard_revision=None
        if stage=='shape':
            self._expression_basis=None

    @_locked
    def close(self):
        for k in list(self._models): self._release(k)
        self._geometry.clear()
        self._mapped.clear()
        self._neutral=None
        self._groups=None
        self._guard=None
        self._guard_revision=None
        self._expression_basis=None

    def _faces(self,image):
        """Check for ambiguous selections before accepting a single-person track."""
        if self._guard is None:
            revision=assets.auxiliary_revision(self.roots)
            _,data=aux_assets.locate(self.roots,'yunet')
            self._guard=cv2.FaceDetectorYN.create('onnx',data,bytes(),(320,320),.82,.3)
            self._guard_revision=revision
        h,w=image.shape[:2]
        scale=min(1.,640/max(h,w))
        size=tuple(max(32,round(x*scale/32)*32) for x in (w,h))
        self._guard.setInputSize(size)
        _,faces=self._guard.detect(cv2.resize(image,size,interpolation=cv2.INTER_AREA)[:,:,::-1].copy())
        if faces is None: return []
        return [np.r_[r[:2],r[:2]+r[2:4]]*np.array([w/size[0],h/size[1]]*2,'f') for r in faces]

    def _get(self,key):
        if self.low_memory:
            for other in list(self._models):
                if other!=key: self._release(other)
        try:
            path=assets.resolve(self.roots,key,True)
        except (OSError,ValueError):
            self._release(key)
            raise
        paths=[path if key in assets.NPZ else path/n for n in assets.files_for(key)]
        files=tuple(map(assets.signature,paths))
        token=(files,self.device,self.quality,self.threads,self.split_tracking,self.low_memory) if key in ('gmr','small','large') else files
        if key in self._models:
            if self._models[key][0]==token: return self._models[key][1]
            self._release(key)
        t0=time.perf_counter()
        if key in assets.NPZ:
            from ._google.shape import gnm_numpy
            obj=gnm_numpy.GNM.from_custom_file(path)
            detail='NumPy CPU'
        elif key=='mapper':
            from ai_edge_litert.interpreter import Interpreter
            from ._google.shape.conversion.openxr.pca_to_openxr.eye_look_converter import EyeLookConverter
            m=json.loads((path/'metadata.json').read_text('utf8'))
            names=m['output_expression_names']
            # Pass bytes, not an ANSI path, for non-ASCII Windows directories.
            inst=Interpreter(model_content=(path/'model.tflite').read_bytes(),num_threads=1)
            inst.allocate_tensors()
            a,b=inst.get_input_details()[0],inst.get_output_details()[0]
            if (list(a['shape'])!=[1,383] or list(b['shape'])!=[1,68] or len(set(names))!=68
                    or a['dtype']!=np.float32 or b['dtype']!=np.float32):
                raise ValueError("OpenXR 映射器规格错误")
            obj=(inst,a['index'],b['index'],names,EyeLookConverter(names))
            detail='LiteRT CPU'
        else:
            from ._google.prediction.predictors import gmr,landmarks
            from ._google.prediction.predictors.backends.tflite import TFLiteBackend,TFLiteOptions
            impl=gmr.GMRModel if key=='gmr' else landmarks.LandmarkModel
            detail='gpu' if self.device=='gpu' and key=='gmr' else 'cpu'
            if detail=='gpu' and os.name=='nt': _dxcompiler()
            opt=TFLiteOptions(accelerator=detail,num_threads=self.threads,enforce_f32=True)
            sig='inference_with_camera_to_image' if key=='gmr' else 'serving_default'
            if self.device in CUDA_DEVICES and (key=='gmr' or (key=='large' and self.quality=='review')):
                try:
                    from .cuda import CudaBackend
                    backend_cls=CudaBackend
                    options={}
                    if key=='gmr':
                        self._tensor_unavailable=False
                        if self.device=='cuda_base':
                            from .cuda import StandardCudaBackend
                            backend_cls=StandardCudaBackend
                        elif self.device in TENSOR_DEVICES:
                            try:
                                from .cuda.tensor import TensorCoreBackend, TensorCoreOptions
                            except (ImportError,OSError):
                                # Optional component absent, never hide a CUDA failure.
                                self._tensor_unavailable=True
                                self._log('Tensor Core 组件不可用，本次使用 CUDA FP32。')
                            else:
                                backend_cls=TensorCoreBackend
                                options['backend_options']=TensorCoreOptions(exact=self.device=='tensor_exact')
                    obj=impl.from_custom_dir(path,signature=sig,backend_cls=backend_cls,**options)
                except Exception as e:
                    raise RuntimeError(f'无法加载 CUDA FP32 组件，请切换 CPU 或自动。{e}') from e
                detail=('Tensor Core · 首帧核验' if 'backend_options' in options else
                        'CUDA FP32 · 首帧建立计算图')
            else:
                class NamedModel(TFLiteBackend):
                    @classmethod
                    def from_path(cls,folder,*,options=None):
                        # This is the precise file verified by assets.resolve.
                        # A user may keep other exports in the same directory.
                        return super().from_path(folder/'model.tflite',options=options)
                try:
                    obj=impl.from_custom_dir(path,signature=sig,backend_cls=NamedModel,backend_options=opt)
                except Exception as e:
                    if detail=='gpu': raise RuntimeError(f'{key} 的 LiteRT GPU 未能完整运行，请切换 CPU 或自动。{e}') from e
                    raise
                detail='LiteRT '+detail.upper()
                if key=='small' and self.device in CUDA_DEVICES and self.split_tracking and not self.low_memory:
                    # Only replace the pinned encoder if both raw outputs
                    # agree exactly with this machine's CPU delegate.
                    try:
                        from .cuda.landmarks import SplitLandmarks
                        from dataclasses import replace
                        def reopen():
                            if files!=tuple(map(assets.signature,paths)):
                                raise ValueError('定位文件已更换，请重新加载模型')
                            backend=NamedModel.from_path(path,options=opt)
                            try:
                                if files!=tuple(map(assets.signature,paths)):
                                    raise ValueError('载入过程中定位文件已更换')
                            except BaseException:
                                backend.close()
                                raise
                            return backend
                        split=SplitLandmarks(obj.backend,path/'model.tflite',self.threads,reopen=reopen)
                    except (ImportError,ValueError,RuntimeError,OSError,MemoryError,TypeError,AttributeError,
                            KeyError,IndexError) as exc:
                        self._log(f'定位前段自检未通过，保留 CPU 定位。{exc}')
                    else:
                        obj=replace(obj,backend=split)
                        detail='CUDA FP32 + LiteRT CPU · 定位前段通过两组自检，首帧再复核'
        try:
            if files!=tuple(map(assets.signature,paths)):
                raise ValueError('载入过程中模型文件已改变，请重新校验')
        except BaseException:
            backend=getattr(obj,'backend',None)
            if hasattr(backend,'close'): backend.close()
            raise
        self._models[key]=(token,obj)
        self._log(f'{key} · {detail} · 加载 {time.perf_counter()-t0:.2f}s · {path}')
        return obj

    @_stage('track')
    def track(self,images,fps=30.,box=None,masks=None,mode='batch',progress=None,*,manual=False,cuts=None,_consume=None):
        # YuNet is a guard against switching subjects. Run it concurrently with
        # the next GLR measurement, and always wait for it before committing
        # the frame. The decoder and all progress callbacks stay on the caller.
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import ExitStack
        from collections import deque
        cuts=parse_cuts(cuts,len(images))
        if cuts is not None and mode!='video':
            raise ValueError('仅视频跟踪可指定镜头边界')
        if self._guard is not None and self._guard_revision!=assets.auxiliary_revision(self.roots):
            self._guard=None
            self._guard_revision=None
        with ExitStack() as stack:
            guards=None
            if (mode=='video' and not manual and (box is not None or masks is None) and len(images)>=3
                    and not self.low_memory and self.threads>1):
                guards=stack.enter_context(ThreadPoolExecutor(1,thread_name_prefix='GNM-Faces'))
            if self.quality!='review' or manual or mode=='manual' or not len(images):
                return self._track(images,fps,box,masks,mode,progress,manual,_consume,guards,cuts)
            # Each expensive review reads a fixed crop. Never feed its result
            # back into the next GLR step, including in the CUDA pipeline.
            n=len(images)
            total=n*2 if self.low_memory else n
            review=dict(backend='CUDA FP32' if self.device in CUDA_DEVICES else 'LiteRT CPU',
                        glr=assets.files_for('large')['model.tflite'],accepted=0,fallback=0,
                        fallback_frames=[])
            jobs=deque()
            pool=None
            if not self.low_memory and self.device in CUDA_DEVICES and n>=3:
                pool=stack.enter_context(ThreadPoolExecutor(1,thread_name_prefix='GNM-Review'))
            model=None
            def accept(t,i,result):
                if _accept_review(t,i,result):
                    review['accepted']+=1
                else:
                    review['fallback']+=1
                    review['fallback_frames'].append(int(i))
            def observe(t,i,im):
                nonlocal model
                if model is None:
                    model=self._get('large')
                if pool:
                    if len(jobs)>=2:
                        j,future=jobs.popleft()
                        accept(t,j,future.result())
                    jobs.append((i,pool.submit(_measure,model,im.copy(),t.boxes[i].copy())))
                else:
                    accept(t,i,_measure(model,im,t.boxes[i]))
                if _consume: _consume(t,i,im)
            def notify(i,count,msg):
                if i<count:
                    _progress(progress,i,total,'大模型复核 · '+msg)
            t=self._track(images,fps,box,masks,mode,notify,manual,None if self.low_memory else observe,guards,cuts)
            if self.low_memory:
                # Release the small interpreter first. Video readers support
                # a second pass without retaining decoded frames.
                self._release('small')
                for i in range(n):
                    _progress(progress,n+i,total,f'大模型复核 {i+1}/{n}')
                    if t.valid[i]: observe(t,i,_rgb(images[i]))
            while jobs:
                i,future=jobs.popleft()
                accept(t,i,future.result())
            t.source['glr_review']=review
            self._log(f"大模型复核 · {review['backend']} · 采用 {review['accepted']} 帧 · 保留原值 {review['fallback']} 帧")
            _progress(progress,total,total,'大模型复核完成')
            return t

    def _track(self,images,fps,box,masks,mode,progress,manual,_consume,guards,cuts):
        if mode not in ('batch','manual','multi','video'): raise ValueError("无法识别的批次模式")
        n=len(images)
        if not n: raise ValueError('输入为空')
        h,w=_rgb(images[0]).shape[:2]
        t=blank(n,w,h,fps,mode)
        if cuts is not None:
            t.source['cut_frames']=list(cuts)
            self._log(f'按指定边界分析 · 共 {len(cuts)+1} 个镜头')
        initial=_box(box,w,h)
        manual=bool(manual or mode=='manual')
        if manual and initial is None and masks is None: raise ValueError("手动模式请先框选人脸")
        t.source['tracking']='manual' if manual else self._predictor_name('glr')
        if masks is not None:
            masks=np.asarray(masks)
            if masks.ndim==2: masks=masks[None]
            if masks.ndim!=3 or len(masks) not in (1,n): raise ValueError("遮罩数量与图像不匹配")
            if not all(masks.shape[1:]) or masks.dtype.kind not in 'buif':
                raise ValueError("遮罩必须为非空的数值图像")
        _progress(progress,0,n,'定位手动框' if manual else '打开关键点模型')
        if not manual:
            from ._google.prediction.predictors.detectors.iterative_detector import IterativeDetector
            variant='large' if self.quality=='quality' else 'small'
            model=self._get(variant)
            if self.portable_crops:
                model=_PortableLandmarks(model)
                t.source['portable_crops']=True
            initial_runs=getattr(getattr(model,'backend',None),'runs',0)
            t.source['glr']=assets.files_for(variant)['model.tflite']
            info=json.loads((assets.resolve(self.roots,variant)/'metadata.json').read_text('utf8'))
            t.source['landmark_indices']=info['signatures'][0]['tasks'][0]['landmarks']['landmark_indices']
            detector=IterativeDetector(model=model)
        shot=0
        prev=None
        acquired=False
        last_thumb=None
        start=time.perf_counter()
        for i in range(n):
            _progress(progress,i,n,f'定位与跟踪 {i+1}/{n}')
            im=_rgb(images[i])
            if im.shape[:2]!=(h,w): raise ValueError('同批图片需统一画幅')
            if mode=='video':
                if cuts is None:
                    thumb=cv2.resize(im,(48,32),interpolation=cv2.INTER_AREA)
                    cut=last_thumb is not None and _is_cut(last_thumb,thumb)
                    last_thumb=thumb
                else:
                    cut=shot<len(cuts) and i==cuts[shot]
                if cut:
                    shot+=1
                    prev=None
                    acquired=False
                t.shots[i]=shot
            elif mode!='multi': t.shots[i]=i
            roi=prev if prev is not None else initial
            mask=None
            if initial is None and masks is not None:
                mask=masks[i%len(masks)]
                if mask.dtype.kind=='f' and not np.isfinite(mask).all():
                    raise ValueError(f'第 {i+1} 帧遮罩含无效数值')
                if mask.shape!=(h,w): mask=cv2.resize(mask.astype('f'),(w,h),interpolation=cv2.INTER_NEAREST)
                x,y,bw,bh=cv2.boundingRect((mask>.1).astype('uint8'))
                if bw<2 or bh<2:
                    prev=None
                    continue
                roi=np.array([x,y,x+bw,y+bh],np.float32)
            if manual:
                t.boxes[i]=roi
                t.valid[i]=True
                continue
            if im[::8,::8].std(axis=(0,1)).max()<1:
                prev=None
                continue
            measured=guards is not None and (prev is not None or (initial is not None and not acquired))
            if measured:
                future=guards.submit(self._faces,im)
                result=_measure(model,im,roi)
                candidates=future.result()
            else:
                result=None
                candidates=self._faces(im) if mask is None and (initial is None or mode=='video') else []
            match=None
            if len(candidates)>1:
                if mode=='video' and roi is not None:
                    # A user box selects the starting subject. Reusing that
                    # box after losing them can pick up a different person
                    # at the same position, including on a reverse repair.
                    if acquired and prev is None:
                        continue
                    centers=np.stack([(b[:2]+b[2:])/2 for b in candidates])
                    within=np.all((centers>=roi[:2])&(centers<=roi[2:]),axis=1)
                    if within.sum()!=1:
                        prev=None
                        continue
                    match=int(np.flatnonzero(within)[0])
                elif n==1 or i==0:
                    raise ValueError('画面中有多张人脸，请在原图框选目标，或传入目标遮罩')
                else:
                    prev=None
                    continue
            if roi is not None and not measured: result=_measure(model,im,roi)
            if result is None and initial is None and len(candidates)==1 and np.ptp(candidates[0][[0,2]]) < .24*w:
                result=_measure(model,im,candidates[0])
            if result is None and initial is None and mask is None and len(candidates)<=1:
                boxes=detector.predict_from_image(im)
                if boxes: result=_measure(model,im,boxes[0].xyxy)
            if result is None:
                prev=None
                continue
            bbox,pts,sig=result
            cx,cy=np.rint((bbox[:2]+bbox[2:])*.5).astype(int)
            if match is not None:
                # The GLR crop may include a second subject just outside the
                # previous box. Do not silently switch to that face.
                distance=np.linalg.norm(centers-(bbox[:2]+bbox[2:])*.5,axis=1)
                if np.count_nonzero(distance<=distance[match])!=1:
                    prev=None
                    continue
            if mask is not None and mask[min(h-1,cy),min(w-1,cx)]<=.1:
                prev=None
                continue
            if roi is not None:
                center=(roi[2:]+roi[:2])*.5
                if np.max(np.abs(([cx,cy]-center)/(roi[2:]-roi[:2])))>.7:
                    prev=None
                    continue
            t.valid[i]=True
            if self.portable_crops:
                bbox=_crop_grid(bbox)
            t.boxes[i],t.points[i],t.sigmas[i]=bbox,pts,sig
            if mode=='video':
                acquired=True
                prev=bbox
            if _consume is not None: _consume(t,i,im)
        if not manual:
            backend=getattr(model,'backend',None)
            if getattr(backend,'runs',0)>initial_runs and getattr(backend,'compared',0)>=3:
                t.source['tracking']='CUDA FP32 + LiteRT CPU'
                t.source['tracking_acceleration']={'encoder':'CUDA FP32','operators':73,
                                                   'decoder':'LiteRT CPU','exact_checks':backend.compared}
                if not backend.active:
                    t.source['tracking_acceleration']['fallback']='LiteRT CPU'
            if hasattr(backend,'compared') and not backend.active:
                self._log('定位前段自检或运行未通过，后续使用 CPU 定位。')
        self._log(f'定位 {t.valid.sum()}/{n} 帧有效 · {time.perf_counter()-start:.2f}s')
        _progress(progress,n,n,'跟踪完成')
        return t

    def _predictor_name(self,key='gmr'):
        if key=='gmr' and self.device in TENSOR_DEVICES: return 'CUDA Tensor Core'
        if self.device in ('cuda','cuda_base') and key=='gmr': return 'CUDA FP32'
        if key=='glr': return 'LiteRT CPU'
        return 'LiteRT WebGPU' if self.device=='gpu' else 'LiteRT CPU'

    def _prepare_prediction(self,track,camera,signature):
        from ._google.prediction.predictors.core.camera import PinholeIntrinsics
        K=parse_camera(camera)
        if signature not in ('inference','inference_with_camera_to_image'):
            raise ValueError('未知 GMR 签名')
        if K is not None and signature=='inference':
            raise ValueError('inference 签名不接受相机内参')
        cam=(PinholeIntrinsics.from_image_sizes([(track.width,track.height)]) if K is None
             else PinholeIntrinsics(camera_to_image=K[None]))
        take=initialize(track,cam.camera_to_image[0])
        take.meta.update(camera_calibrated=K is not None,signature=signature,
                         camera_source='provided' if K is not None else 'estimated_60deg',
                         prediction=self._predictor_name())
        if not track.valid.any():
            if self.device in TENSOR_DEVICES:
                take.meta['prediction']='无有效帧，未预测'
            return take,cam,None
        gmr=self._get('gmr')
        if signature!='inference_with_camera_to_image': gmr=gmr.with_signature(signature)
        if self.device in TENSOR_DEVICES and not self._tensor_unavailable:
            gmr.backend.begin_series()
        take.meta['gmr']=assets.files_for('gmr')['model.tflite']
        return take,cam,gmr

    def _prediction_status(self, take, gmr, count):
        """Record delivered results, including mixed and fallback runs."""
        if gmr is not None and self.device in CUDA_DEVICES:
            fused=getattr(getattr(gmr,'backend',None),'fused_graph',None)
            if type(fused) is bool:
                take.meta['cuda_fused_graph']=fused
        if self.device not in TENSOR_DEVICES or gmr is None:
            return
        if self._tensor_unavailable:
            status=dict(tensor_frames=0,fp32_frames=int(count),checks=0,different_checks=0,
                        threshold_failures=0,exact=self.device=='tensor_exact',check_interval=0,
                        backend_name='CUDA FP32',fallback_reason='Tensor Core 组件不可用')
        else:
            status=dict(gmr.backend.status())
        tc,fp=int(status['tensor_frames']),int(status['fp32_frames'])
        if tc<0 or fp<0 or tc+fp!=count:
            raise RuntimeError('Tensor Core 帧统计异常，请切换 CUDA 精确预测。')
        name=('CUDA Tensor Core + CUDA FP32' if tc and fp else
              'CUDA Tensor Core' if tc else 'CUDA FP32')
        status.update(backend_name=name,requested=self.device)
        # Per capture, not per later slice/hold expansion.
        status['predicted_frames']=int(count)
        take.meta.update(prediction=name,tensor_core=status)
        if status.get('fallback_reason'):
            self._log(f"Tensor Core 已回退 · {status['fallback_reason']}")
        self._log(f"Tensor Core {tc} 帧 · FP32 {fp} 帧 · 核验 {status['checks']} 帧")

    def _predict_frame(self,take,cam,gmr,i,image,box,*,check=False):
        if check and self.device in TENSOR_DEVICES and not self._tensor_unavailable:
            gmr.backend.force_check_next()
        if image.shape[:2]!=(take.height,take.width): raise ValueError('原图尺寸与轨迹不一致')
        roi=gmr.roi_from_box(_rectangle(box))
        kwargs={} if take.meta['signature']=='inference' else {'camera_to_image':cam.crop([roi])}
        try:
            p=gmr.predict_from_rois([image],[roi],**kwargs)
        except RuntimeError as exc:
            if self.device not in GPU_DEVICES: raise
            raise RuntimeError(f'第 {i+1} 帧的 {self._predictor_name()} 预测失败，请切换 CPU 再试。{exc}') from exc
        for key in ('identity','expression','rotations','translation'):
            a=getattr(p,key)[0]
            if np.isfinite(a).all(): getattr(take,key)[i]=a
            else: take.valid[i]=False

    @staticmethod
    def _pool_identity(take):
        if take.mode in ('multi','video'):
            boundaries=np.r_[0,np.flatnonzero(np.diff(take.shots))+1,len(take)]
            for a,b in zip(boundaries,boundaries[1:]):
                valid=take.valid[a:b]
                rows=take.identity[a:b]
                if valid.sum()>1: rows[valid]=np.median(rows[valid],axis=0)

    @_stage('predict')
    def predict(self,images,track,progress=None,*,camera=None,signature='inference_with_camera_to_image'):
        n=len(track)
        if len(images)!=n: raise ValueError('检测结果与图片数量不一致')
        _progress(progress,0,n,'准备三维预测模型')
        take,cam,gmr=self._prepare_prediction(track,camera,signature)
        if gmr is None: return take
        start=time.perf_counter()
        for i in range(n):
            _progress(progress,i,n,f'预测三维参数 {i+1}/{n}')
            if not track.valid[i]: continue
            check=i>0 and (not track.valid[i-1] or track.shots[i]!=track.shots[i-1])
            self._predict_frame(take,cam,gmr,i,_rgb(images[i]),track.boxes[i],check=check)
        self._prediction_status(take,gmr,int(track.valid.sum()))
        self._pool_identity(take)
        self._log(f'三维预测 {take.valid.sum()}/{n} 帧有效 · {time.perf_counter()-start:.2f}s')
        _progress(progress,n,n,'三维参数就绪')
        return take

    @_locked
    def analyze(self,images,fps=30.,box=None,masks=None,mode='video',progress=None,*,
                manual=False,camera=None,signature='inference_with_camera_to_image',cuts=None):
        """Predict a video with at most two outstanding frames on a separate GPU worker.

        Only the calling thread touches the decoder, GLR or progress callback. Both
        stages use the same model code and the same ordered face boxes as predict().
        """
        camera=parse_camera(camera)
        if self.device not in GPU_DEVICES or self.low_memory or manual or mode!='video' or len(images)<3:
            track=self.track(images,fps,box,masks,mode,progress,manual=manual,cuts=cuts)
            return track,self.predict(images,track,progress,camera=camera,signature=signature)
        gpu='CUDA' if self.device in CUDA_DEVICES else 'WebGPU'
        def collect(consume):
            def notify(i,n,msg):
                if i<n:
                    _progress(progress,i,n,f'定位与 {gpu} 三维预测 {i+1}/{n}')
            return self.track(images,fps,box,masks,mode,notify,cuts=cuts,_consume=consume)
        track,take=self._predict_while_tracking(collect,camera,signature)
        try:
            _progress(progress,len(take),len(take),'三维参数就绪')
        except BaseException:
            self.release('predict')
            self.release('track')
            raise
        return track,take

    def _predict_while_tracking(self,collect,camera,signature):
        """Collect inputs once, write by final ordinal, then pool each complete shot.

        Call under the engine lock. A repair can supply frames in reverse order.
        The final, authoritative observations arrive after both directions finish.
        """
        from concurrent.futures import ThreadPoolExecutor
        from collections import deque
        pending=deque()
        prepared=None
        start=time.perf_counter()
        last=None
        submitted=0
        def consume(t,i,im):
            nonlocal prepared,last,submitted
            if prepared is None:
                prepared=self._prepare_prediction(t,camera,signature)
                prepared[0].valid.fill(True)
            if len(pending)>=2:
                pending.popleft().result()
            check=last is not None and (abs(i-last)>1 or t.shots[i]!=t.shots[last])
            pending.append(pool.submit(self._predict_frame,*prepared,i,im.copy(),t.boxes[i].copy(),check=check))
            last=i
            submitted+=1
        try:
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix='GNM-Predict') as pool:
                track=collect(consume)
                while pending:
                    pending.popleft().result()
            if prepared is None:
                take=self._prepare_prediction(track,camera,signature)[0]
            else:
                take=prepared[0]
                for name in ('boxes','points','sigmas','shots','times'):
                    np.copyto(getattr(take,name),getattr(track,name))
                for name in ('tracking','tracking_acceleration'):
                    if name in track.source:
                        value=track.source[name]
                        take.source[name]=take.meta[name]=dict(value) if isinstance(value,dict) else value
                if 'glr_review' in track.source:
                    detail=track.source['glr_review']
                    take.source['glr_review']=take.meta['glr_review']=dict(detail,fallback_frames=list(detail['fallback_frames']))
                take.valid&=track.valid
                self._prediction_status(take,prepared[2],submitted)
                self._pool_identity(take)
            route='cuda' if self.device in CUDA_DEVICES else 'webgpu'
            if self.device in TENSOR_DEVICES:
                status=take.meta.get('tensor_core',{})
                if status.get('tensor_frames'):
                    route='mixed' if status.get('fp32_frames') else 'tensor'
            take.meta['pipeline']=f'cpu_tracking_{route}_prediction'
            n=len(take)
            self._log(f'并行分析 {take.valid.sum()}/{n} 帧有效 · {time.perf_counter()-start:.2f}s')
            return track,take
        except BaseException:
            self.release('predict')
            self.release('track')
            raise

    @_locked
    def repair_shot(self,images,take,index,box,*,original=None,progress=None):
        """Reanalyse only the existing shot around an explicit local anchor."""
        from .repair import repair_shot
        return repair_shot(self,images,take,index,box,original=original,progress=progress)

    @_stage('shape')
    def reprojection_errors(self,take,progress=None):
        """Median in-frame landmark reprojection residuals, in source pixels.

        A missing observation is NaN. This compares a fit against its own
        observations. It cannot establish 3D accuracy or identity.
        """
        from copy import copy
        from .fitter import _median_residual
        n=len(take)
        errors=np.full(n,np.nan,dtype=np.float64)
        indices=np.asarray(take.meta.get('landmark_indices',()))
        if not indices.size:
            return errors
        if (indices.shape!=(729,) or indices.dtype.kind not in 'iu'
                or indices.min()<0 or indices.max()>=17821):
            raise ValueError('重投影需要有效的 v4 关键点索引')
        head=None
        for start in range(0,n,32):
            _progress(progress,start,n,'核对关键点重投影')
            rows=slice(start,start+32)
            p=take.points[rows]
            active=((take.sigmas[rows,:,0]>0)&(p[...,0]>=0)&(p[...,0]<take.width)
                    &(p[...,1]>=0)&(p[...,1]<take.height))
            ids=start+np.flatnonzero(take.valid[rows]&~take.interpolated[rows]&(active.sum(1)>=6))
            if not len(ids): continue
            if head is None:
                head=copy(self._get('head'))
                head.prune_vertices(indices)
            pose={k:getattr(take,k)[ids] for k in ('identity','expression','rotations','translation','K')}
            errors[ids]=_median_residual(head,take,ids,pose)
        errors[~np.isfinite(errors)]=np.nan
        _progress(progress,n,n,'重投影误差就绪')
        return errors

    @_stage('shape')
    def refine(self,take,steps=250,progress=None,*,fast_video=False):
        if take.meta.get('edited') or take.meta.get('retargeted'):
            raise ValueError('请对编辑前的原始跟踪结果精修，再应用编辑或迁移')
        if not take.meta.get('landmark_indices'): raise ValueError('精修需要关键点，先用 GLR 跟踪并预测')
        try:
            from .fitter import FitSession,refine
            head=self._get('head')
            if not self.low_memory and self._fit_session is None:
                self._fit_session=FitSession()
            return refine(head,take,steps,progress,session=self._fit_session,fast_video=fast_video)
        except ImportError as e:
            raise RuntimeError(f'精修依赖未安装或版本不兼容，请检查 requirements-fit.txt（{e}）') from e

    @_locked
    def template(self):
        self._get('head')
        t=initialize(blank(1,768,768,30.,'manual'),_camera(768,768))
        t.valid[:]=True
        t.rotations[0,0,0]=np.pi
        t.translation[0]=[0,-.027,.63]
        t.meta['template']=True
        return t

    def _expression_controls(self):
        # Both source bases are pinned by their hashes. Keep only seven projected
        # directions per session so scrubbing does not re-load the larger NPZ.
        token=tuple(assets.signature(assets.resolve(self.roots,k)) for k in ('head','openxr'))
        if self._expression_basis is not None and self._expression_basis[0]==token:
            return self._expression_basis[1]
        from ._google.shape.conversion.openxr.openxr_to_pca.openxr_to_pca_converter import OpenXRToPCAConverter
        head=self._get('head')
        source=self._get('openxr')
        try:
            names=list(source.expression_names)
            axes=np.zeros((len(LOCAL_EXPRESSIONS),len(names)),np.float32)
            for i,channels in enumerate(LOCAL_EXPRESSIONS.values()):
                axes[i,[names.index(c) for c in channels]]=1
            basis=OpenXRToPCAConverter(head,source)(axes)
            if basis.shape!=(len(LOCAL_EXPRESSIONS),383) or not np.isfinite(basis).all():
                raise ValueError('OpenXR 表情投影无效')
            self._expression_basis=(token,basis)
            return basis
        finally:
            self._release('openxr')

    @_locked
    def express(self,take,overrides):
        """Add named OpenXR directions to valid frames, leaving the input untouched."""
        if not isinstance(overrides,dict) or not overrides.keys()<=LOCAL_EXPRESSIONS.keys():
            raise ValueError('未知的局部表情控制')
        weights=np.zeros((len(take),len(LOCAL_EXPRESSIONS)),np.float32)
        for i,key in enumerate(LOCAL_EXPRESSIONS):
            value=np.asarray(overrides.get(key,0),np.float64)
            if (value.shape not in ((),(len(take),)) or not np.isfinite(value).all()
                    or np.any(value<0) or np.any(value>1)):
                raise ValueError(f'{key} 需要 0 到 1 的强度或等长逐帧数组')
            weights[:,i]=value
        out=take.slice(0,len(take))
        weights[~take.valid]=0
        if weights.any():
            basis=self._expression_controls()
            for i in range(0,len(take),1024):
                out.expression[i:i+1024]+=weights[i:i+1024]@basis
            out.meta.update(edited=True,local_expressions=[k for i,k in enumerate(LOCAL_EXPRESSIONS)
                                                         if weights[:,i].any()])
        return out

    def _deform(self,model,identity,expression,rotations,translation):
        """Share the bind-pose identity and joints across a shot or character."""
        from ._google.shape.gnm_common import vertex_positions_bind_pose
        key=(identity.dtype.str,identity.tobytes())
        basis=(model.vertex_identity_basis,model.expression_basis)
        if self._neutral is None or self._neutral[0]!=key:
            neutral=vertex_positions_bind_pose(identity,None,model.template_vertex_positions,*basis)
            self._neutral=(key,neutral,model.joint_positions_bind_pose(identity))
        _,neutral,joints=self._neutral
        vertices=vertex_positions_bind_pose(None,expression,neutral,*basis)
        if model.pose_correctives_regressor is not None:
            vertices=vertices+model.compute_pose_correctives(rotations)
        return model.vertex_positions_world(vertices,joints,rotations,translation)

    @staticmethod
    def _mesh_token(take,index):
        parts=(getattr(take,k)[index] for k in ('identity','expression','rotations','translation'))
        return hashlib.blake2b(b''.join(a.dtype.str.encode()+a.tobytes() for a in parts),digest_size=20).digest()

    @_locked
    def mesh(self,take,index=0,yaw=0,pitch=0,roll=0,zoom=1.):
        if not 0<=index<len(take) or not take.valid[index]: raise ValueError('该帧没有有效网格')
        model=self._get('head')
        token=self._mesh_token(take,index)
        if token not in self._geometry:
            params=[getattr(take,k)[index] for k in ('identity','expression','rotations','translation')]
            if take.mode in ('video','multi') and not self.low_memory and len(take)>1:
                result=self._deform(model,*params)
            else:
                result=model(identity=params[0],expression=params[1],rotations=params[2],translation=params[3])
            vertices=np.asarray(result,np.float32)
            if not np.isfinite(vertices).all(): raise ValueError('网格包含非有限数值')
            self._geometry[token]=vertices
            if len(self._geometry)>(2 if self.low_memory else 64): self._geometry.popitem(last=False)
        vertices=self._geometry[token]
        self._geometry.move_to_end(token)
        return raster.orbit(vertices,yaw,pitch,roll,zoom),np.array(model.triangles,copy=True)

    @_locked
    def render(self,take,index=0,mode='clay',image=None,width=0,height=0,yaw=0,pitch=0,
               roll=0,zoom=1.,region='head',dilate=0,feather=0,invert=False,flip_y=False,
               depth_range=None,**opts):
        w=int(width or take.width)
        h=int(height or take.height)
        if not (0<w<=16384 and 0<h<=16384 and w*h*opts.get('supersample',1)**2<=64_000_000):
            raise ValueError('输出画幅超限')
        if not 0<=index<len(take): raise ValueError('帧号超出参数范围')
        scale=min(w/take.width,h/take.height)
        A=np.array([[scale,0,(w-take.width*scale)/2],[0,scale,(h-take.height*scale)/2],[0,0,1]],'f')
        if image is not None:
            image=_rgb(image)
            if image.shape[:2]!=(take.height,take.width): image=cv2.resize(image,(take.width,take.height))
            if (w,h)!=(take.width,take.height): image=cv2.warpAffine(image,A[:2],(w,h))
        if not take.valid[index]:
            return (image.copy() if image is not None and mode in ('overlay','points') else np.zeros((h,w,3),'uint8')),np.zeros((h,w),'f')
        v,f=self.mesh(take,index,yaw,pitch,roll,zoom)
        if self._groups is None:
            model=self._models['head'][1]
            self._groups={name:np.asarray(model.vertex_group(name)) for name in model.vertex_group_names}
        K=A@take.K[index]
        pts=take.points[index]*scale+A[:2,2]
        if mode=='points' and (not np.any(take.points[index]) or take.meta.get('edited') or yaw or pitch or roll or zoom!=1):
            ids=take.meta.get('landmark_indices')
            if ids is None:
                path=assets.resolve(self.roots,'small' if self.quality=='fast' else 'large')
                ids=json.loads((path/'metadata.json').read_text('utf8'))['signatures'][0]['tasks'][0]['landmarks']['landmark_indices']
            q=v[np.asarray(ids,dtype=np.int32)]@K.T
            pts=q[:,:2]/np.maximum(1e-6,q[:,2:])
        if mode=='depth' and depth_range is None and take.mode=='video':
            ids=(take.shots==take.shots[index])&take.valid
            mid=float(np.median(take.translation[ids,2]))
            depth_range=(max(.001,mid-.25),max(.002,mid+.25))
        # One lazy pool per active shape session. Head eviction, including a
        # model replacement or close(), joins its workers. Leave the host's
        # global thread settings alone. Low-memory mode keeps no workers.
        if self._render_pool is None and not self.low_memory and opts.get('backend')!='numpy':
            from concurrent.futures import ThreadPoolExecutor
            self._render_pool=ThreadPoolExecutor(min(8,self.threads,os.cpu_count() or 1),
                                                 thread_name_prefix='GNM-Raster')
        return raster.render(v,f,K,w,h,mode,image=image,points=pts,groups=self._groups,region=region,
            _pool=self._render_pool,
            dilate=dilate,feather=feather,invert=invert,flip_y=flip_y,depth_range=depth_range,**opts)

    @_stage('mapper')
    def curves(self,take,progress=None):
        mapper,inp,out,names,eyes=self._get('mapper')
        vals=np.zeros((len(take),68),'f')
        # The mapper depends only on the 383 expression coefficients. Look
        # direction and validity are applied afterwards and never cached.
        limit=32 if self.low_memory else 4096
        for i in range(len(take)):
            _progress(progress,i,len(take),'转换 OpenXR 表情')
            if not take.valid[i]: continue
            row=np.ascontiguousarray(take.expression[i:i+1],dtype=np.float32)
            key=row.tobytes()
            if key not in self._mapped:
                mapper.set_tensor(inp,row)
                mapper.invoke()
                self._mapped[key]=mapper.get_tensor(out)[0].copy()
                if len(self._mapped)>limit:
                    self._mapped.popitem(last=False)
            else:
                self._mapped.move_to_end(key)
            vals[i]=self._mapped[key]
        joints=take.meta['joints']
        vals=eyes(vals,take.rotations[:,joints.index('left_eye')],take.rotations[:,joints.index('right_eye')])
        vals[~take.valid]=0
        _progress(progress,len(take),len(take),'曲线就绪')
        # A VFR tail can be shorter or longer than a nominal frame. Ignore
        # metadata inherited from a different tail (e.g. an older clipped take).
        timing={}
        duration=recorded_last_duration(take)
        if duration is not None:
            timing['source_last_duration_seconds']=duration
        return dict(schema=1,names=list(names),values=vals.tolist(),fps=take.fps,units='meters, radians',
            frames=list(range(take.first_frame,take.first_frame+len(take))),
            **timing,
            **{k:getattr(take,k).tolist() for k in ('times','valid','interpolated','shots','rotations','translation')})
