"""Non-destructive, shot-local target correction for a previously analysed video.

Track both ways from one user-selected face. Re-estimate the shared identity
of this shot only. Never include a frame from either neighbouring shot in a
detector, predictor or fitting call. Callers own decoding, cancellation and
publishing the returned take(s) after checking the source is still current.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from numbers import Integral
import os
from time import perf_counter

import numpy as np

from .takes import SHAPES, TRACK_SHAPES, blank, validate, segment_steps


def video_content_hash(path, check=None):
    """Stable, path-independent full digest for a new video binding.

    Read in bounded blocks. Compare both the handle and the path to catch a
    rename while decoding, and let callers propagate their own interruption.
    video_sample_hash is retained for fast checks and for legacy projects.
    """
    def stamp(info):
        # On Windows stat(path).st_ctime_ns can mean creation time while
        # fstat(fd).st_ctime_ns reports modification time for the same file.
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                getattr(info, 'st_birthtime_ns', None) if os.name == 'nt' else info.st_ctime_ns)
    h = hashlib.sha256()
    size = 0
    with open(path, 'rb') as source:
        before = os.fstat(source.fileno())
        if before.st_size <= 0:
            raise ValueError('源视频为空')
        while True:
            if check is not None:
                check()
            data = source.read(4 << 20)
            if not data:
                break
            size += len(data)
            h.update(data)
        if (size != before.st_size or stamp(before) != stamp(os.fstat(source.fileno()))
                or stamp(before) != stamp(os.stat(path))):
            raise ValueError('读取期间源视频已改变，请重新关联')
    return h.hexdigest()


def video_sample_hash(path):
    """Path-independent relinking hint. Samples do not authenticate the whole file."""
    h = hashlib.sha256()
    with open(path,'rb') as source:
        info = os.fstat(source.fileno())
        size = info.st_size
        if size<=0:
            raise ValueError('源视频为空')
        block = min(65536,size)
        h.update(size.to_bytes(8,'little'))
        for pos in sorted({0,(size-block)//2,size-block}):
            source.seek(pos)
            data = source.read(block)
            if len(data)!=block:
                raise ValueError('源视频已改变，请重新关联')
            h.update(data)
        final = os.fstat(source.fileno())
        if (info.st_size,info.st_mtime_ns)!=(final.st_size,final.st_mtime_ns):
            raise ValueError('读取期间源视频已改变，请重新关联')
    return h.hexdigest()


def shot_bounds(take, index):
    """Return half-open, take-local bounds. The stored shot IDs are monotonic."""
    if take.mode != 'video':
        raise ValueError('修正本镜头需要已有三维结果的单人视频')
    if isinstance(index, (bool,np.bool_)) or not isinstance(index, Integral) or not 0 <= index < len(take):
        raise ValueError('修正帧不在分析范围内')
    label = take.shots[index]
    return int(take.shots.searchsorted(label)), int(take.shots.searchsorted(label, side='right'))


class _Frames:
    """Use short forward decode windows for the reverse half of an anchored shot."""
    def __init__(self, images, ids, take, low_memory):
        self.images, self.ids = images, ids
        self.shape = (take.height, take.width, 3)
        self.cache = []
        self.first = -1
        self.window = (1 if low_memory or ids.step > 0 else
                       min(8, max(1, (24 << 20)//(take.width*take.height*3))))

    def __len__(self):
        return len(self.ids)

    def _read(self, index):
        a = np.asarray(self.images[self.ids[index]])
        if a.shape != self.shape or a.dtype != np.uint8:
            raise ValueError('修正视频的画幅或像素格式与原始分析不符')
        return a

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.window == 1:
            return self._read(index)
        if not self.first <= index < self.first + len(self.cache):
            self.cache.clear()
            self.first = index
            for i in reversed(range(index, min(index+self.window,len(self)))):
                self.cache.append(self._read(i).copy())
        return self.cache[-1-(index-self.first)]


def _observations(engine, images, take, start, stop, index, box, callback, consume=None):
    # The anchor is measured in each direction to initialise the same ROI,
    # but appears exactly once in the resulting time series and its counts.
    total = stop-start
    track = blank(total,take.width,take.height,take.fps,'video')
    track.times[:] = take.times[start:stop]
    anchor = index-start
    failures = []
    for direction, ids, dest, src in (
            ('向后跟踪',range(index,stop),slice(anchor,None),slice(None)),
            ('向前回溯',range(index,start-1,-1),slice(0,anchor),slice(None,0,-1))):
        if ids.step < 0 and not anchor:
            break
        frames = _Frames(images,ids,take,engine.low_memory)
        offset = 0 if ids.step > 0 else stop-index
        size = total+int(anchor>0)
        def notify(i,n,s):
            callback((offset+len(ids)*i/max(n,1))/size, direction+' · '+s)
        def predict(t,i,image):
            if ids.step<0 and i==0:
                return  # Already queued the anchor in the forward pass.
            if not track.source:
                track.source=deepcopy(t.source)
            j=ids[i]-start
            track.boxes[j]=t.boxes[i]
            track.valid[j]=True
            consume(track,j,image)
        # An artist may have deliberately kept a flash inside one shot.
        # Only automatic tracks get an independent cut check here.
        options = {'cuts':()} if 'cut_frames' in take.meta else {}
        if consume is not None:
            options['_consume']=predict
        part = engine.track(frames,take.fps,box=box,mode='video',progress=notify,**options)
        if not part.valid[0]:
            raise ValueError('新选框未定位到有效人脸，请选清晰帧并重新框选')
        if part.shots[-1]:
            raise ValueError('当前镜头内检测到新切镜，请核对原视频或重新分析')
        if ids.step>0:
            track.source = deepcopy(part.source)
        elif not np.allclose(part.boxes[0],track.boxes[anchor],rtol=0,atol=1e-3):
            raise ValueError('两次读取的修正帧定位不一致，请核对素材和选框')
        elif track.source.get('tracking_acceleration') and (not part.source.get('tracking_acceleration')
                                                       or part.source['tracking_acceleration'].get('fallback')):
            track.source['tracking_acceleration']['fallback']='LiteRT CPU'
        for name in ('boxes','points','sigmas','valid'):
            getattr(track,name)[dest] = getattr(part,name)[src]
        detail = part.source.get('glr_review',{})
        failures.extend(ids[i]-start for i in detail.get('fallback_frames',()) if i or ids.step>0)
        del frames, part
    if 'glr_review' in track.source:
        track.source['glr_review'].update(fallback_frames=sorted(failures),fallback=len(failures),
                                         accepted=int(track.valid.sum())-len(failures))
    return track


def _merge_refinement(old,new,start,stop):
    steps = old['steps']
    rows = [deepcopy(r) for r in old['segments'] if r['last']<start or r['first']>=stop]
    for r in new['segments']:
        rows.append(dict(r,first=r['first']+start,last=r['last']+start))
    rows.sort(key=lambda r:r['first'])
    unchanged = [i for i in old.get('unchanged_frames',[]) if i<start or i>=stop]
    unchanged.extend(i+start for i in new['unchanged_frames'])
    return dict(new,segments=rows,unchanged_frames=sorted(unchanged),
                executed_steps=sum(segment_steps(r,steps) for r in rows),
                fast_video=any(r.get('solver')=='compact_video' for r in rows),
                last_operation='shot_repair',last_executed_steps=new['executed_steps'])


def _replace(base, part, start, stop, repair):
    out = deepcopy(base)
    for key in SHAPES:
        if key not in ('times','shots'):
            getattr(out,key)[start:stop] = getattr(part,key)
    out.source.pop('studio_track',None)
    for info in (out.meta,out.source):
        if info is out.source and not info:
            continue
        if 'landmark_indices' in info and info['landmark_indices'] != part.meta['landmark_indices']:
            raise ValueError('关键点布局不同，无法合并这个镜头')
        info['landmark_indices'] = deepcopy(part.meta['landmark_indices'])
        # Retain both sources instead of labelling old frames with new backends.
        info.setdefault('initial_analysis', {k:info[k] for k in
                ('tracking','prediction','pipeline','glr','gmr','glr_review','portable_crops','tracking_acceleration','cuda_fused_graph','tensor_core') if k in info})
        for k in ('tracking','prediction'):
            if info.get(k) != part.meta.get(k) and k in info:
                info[k] = '按镜头处理'
        for k in ('glr','gmr','pipeline','portable_crops','tracking_acceleration','cuda_fused_graph'):
            if info.get(k) != part.meta.get(k):
                info.pop(k,None)
        info.pop('glr_review',None)
        info.pop('tensor_core',None)  # Per-run counters remain in the shot history.
    history = out.meta.setdefault('shot_repairs',[])
    history.append(deepcopy(repair))
    if 'refinement' in part.meta:
        out.meta['refinement'] = _merge_refinement(base.meta['refinement'],part.meta['refinement'],start,stop)
    validate(out)
    return out


def repair_shot(engine, images, take, index, box, *, original=None, progress=None):
    validate(take)
    start,stop = shot_bounds(take,index)
    index = int(index)
    if len(images)!=len(take):
        raise ValueError('修正需要与三维分析帧数一致的原视频选段')
    if box is None:
        raise ValueError('请先框选修正帧中的目标人脸')
    if any(take.meta.get(k) for k in ('edited','retargeted','generated_timeline')):
        raise ValueError('请用编辑或迁移前的原视频三维分析结果修正')
    fit = take.meta.get('refinement')
    if fit is not None and (not isinstance(fit,dict) or type(fit.get('steps')) is not int
            or not 1<=fit['steps']<=2000 or not isinstance(fit.get('segments'),list)):
        raise ValueError('当前工程的精修记录不完整或步数超出范围，请改用原始三维结果')
    if original is not None:
        validate(original)
        if (fit is None or 'refinement' in original.meta or
                (original.mode,original.width,original.height,original.fps)!=(take.mode,take.width,take.height,take.fps)
                or any(not np.array_equal(getattr(take,k),getattr(original,k)) for k in TRACK_SHAPES)):
            raise ValueError('初始解与当前视频的关键点或时间不匹配')
    source = original if original is not None else take
    camera = None
    if source.meta.get('camera_calibrated'):
        camera = source.K[index]
        if not np.allclose(source.K[start:stop],camera,rtol=1e-6,atol=1e-5):
            raise ValueError('镜头内包含不同的手动相机参数，请分段分析')
    signature = source.meta.get('signature','inference_with_camera_to_image')
    def notify(amount,message):
        if progress:
            progress(round(1000*amount),1000,'修正本镜头 · '+message)
    t0 = perf_counter()
    notify(0.,'准备目标框')
    scale = .3 if fit is not None else .98
    if getattr(engine,'device',None) in ('cuda','gpu','tensor','tensor_exact','cuda_base') and not engine.low_memory and stop-start>=3:
        gpu='WebGPU' if engine.device=='gpu' else 'CUDA'
        def collect(consume):
            return _observations(engine,images,take,start,stop,index,box,
                                 lambda x,s:notify(scale*x,gpu+' 并行预测 · '+s),consume)
        track,rough = engine._predict_while_tracking(collect,camera,signature)
    else:
        track = _observations(engine,images,take,start,stop,index,box,lambda x,s:notify(.52*scale*x,s))
        frames = _Frames(images,range(start,stop),take,engine.low_memory)
        rough = engine.predict(frames,track,lambda i,n,s:notify((.52+.48*i/max(n,1))*scale,s),
                               camera=camera,signature=signature)
    if not rough.valid[index-start]:
        raise ValueError('修正帧没有有效三维结果，请重新选框')
    record = dict(first=start,last=stop-1,anchor=index,box=np.asarray(box).reshape(4).astype(float).tolist(),
                  valid=int(rough.valid.sum()),refit_steps=0,**{k:rough.meta[k] for k in
                  ('tracking','prediction','glr','gmr','glr_review','portable_crops','pipeline','tracking_acceleration','cuda_fused_graph','tensor_core') if k in rough.meta})
    part = rough
    if fit is not None:
        def refine_progress(i,n,s):
            notify(scale+(.98-scale)*i/max(n,1),s)
        part = engine.refine(rough,fit['steps'],refine_progress,
                             fast_video=bool(fit.get('fast_video_requested',fit.get('fast_video',False))))
        record['refit_steps'] = part.meta['refinement']['executed_steps']
    notify(.99,'合并镜头并保留其他帧')
    current = _replace(take,part,start,stop,record)
    prior = None if original is None else _replace(original,rough,start,stop,dict(record,refit_steps=0))
    engine._log(f'修正第 {start+1}–{stop} 帧 · 仅重算 {stop-start} 帧 · {perf_counter()-t0:.2f}s')
    notify(1.,'镜头修正完成')
    return current,prior
