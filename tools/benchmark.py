"""Offline, repeatable per-process GNM tracking and prediction measurements.

Use one invocation per device. Supply --reference <cpu_run_dir> for an aligned
numerical comparison. Source imagery and paths are never included in metrics.
"""
from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from desktop.workflow import Media
from gnmstudio._files import file_digest
from gnmstudio import api, assets


class Monitor:
    """Sample process working set and total board VRAM (not per-process VRAM)."""
    def __init__(self):
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.poll,daemon=True)
        self.nv=None
        self.handle=ct.c_void_p()
        self.samples=[]
        if os.name=='nt':
            self.proc=ct.windll.kernel32.GetCurrentProcess
            self.proc.restype=ct.c_void_p
            self.memory=ct.windll.psapi.GetProcessMemoryInfo
            self.memory.argtypes=[ct.c_void_p,ct.c_void_p,wintypes.DWORD]
            self.process=self.proc()
            try:
                lib=ct.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/nvml.dll'))
                if lib.nvmlInit_v2()==0:
                    if lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.handle))==0:
                        self.nv=lib
                    else:
                        lib.nvmlShutdown()
            except (AttributeError,OSError):
                pass

    def sample(self):
        ram=peak=vram=None
        if os.name=='nt':
            # PROCESS_MEMORY_COUNTERS on Windows x64, DWORD cb, DWORD faults,
            # then PeakWorkingSetSize, WorkingSetSize, and six more SIZE_Ts.
            info=(ct.c_size_t*9)()
            if self.memory(self.process,ct.byref(info),ct.sizeof(info)):
                ram=round(info[2]/2**20,1)
                peak=round(info[1]/2**20,1)
            if self.nv:
                board=(ct.c_uint64*3)()
                if self.nv.nvmlDeviceGetMemoryInfo(self.handle,ct.byref(board))==0:
                    vram=round(board[2]/2**20,1)
        return ram,peak,vram

    def poll(self):
        while not self.stop.wait(.1):
            self.samples.append(self.sample())

    def __enter__(self):
        self.samples.append(self.sample())
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()
        self.samples.append(self.sample())
        if self.nv:
            self.nv.nvmlShutdown()

    def report(self):
        return dict(samples=len(self.samples),working_set_peak_mib=max((r[1] or 0 for r in self.samples)) or None,
                    board_peak_mib=max((r[2] or 0 for r in self.samples)) or None,
                    before=self.samples[0],after=self.samples[-1])


class Timer:
    def __init__(self,prefix):
        self.times=[]
        self.prefix=prefix
        self.last=None

    def __call__(self,i,n,message):
        if self.prefix in message or i==n:
            # Model preparation and the first frame can both report 0/N.
            # One interval per actual frame, excluding model selection.
            if i==self.last:
                self.times[-1]=perf_counter()
            else:
                self.times.append(perf_counter())
                self.last=i

    def metrics(self):
        dt=np.diff(self.times)*1000
        return dict(intervals=len(dt),p50_ms=float(np.median(dt)),p95_ms=float(np.percentile(dt,95)),
                    ms=np.round(dt,4).tolist()) if len(dt) else None


def summary(values):
    a=np.asarray(values)
    return dict(median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(np.max(a)))


def evaluate(take,ref,engine):
    if (len(take)!=len(ref) or (take.width,take.height)!=(ref.width,ref.height)
            or not np.allclose(take.times,ref.times,rtol=0,atol=1e-6)):
        raise ValueError('Reference and run have different frame ranges')
    if take.meta.get('landmark_indices')!=ref.meta.get('landmark_indices'):
        raise ValueError('Cannot compare different landmark layouts')
    ids=np.flatnonzero(take.valid&ref.valid)
    if not len(ids):
        raise ValueError('No aligned valid frames')
    changes={k:summary(abs(getattr(take,k)[ids]-getattr(ref,k)[ids]))
             for k in ('identity','expression','rotations','translation','points','sigmas','boxes','K')}
    a=engine.curves(take)
    b=engine.curves(ref)
    assert a['names']==b['names']
    ca,cb=[np.array(c['values']) for c in (a,b)]
    changes['OpenXR']=summary(abs(ca[ids]-cb[ids]))
    shift={}
    for name in ('jaw_drop','jaw_open','eyes_closed_l','eyes_closed_r','lips_toward'):
        if name in a['names']:
            j=a['names'].index(name)
            shift[name]=[int(i[np.argmax(ca[i,j])]-i[np.argmax(cb[i,j])]) for s in np.unique(ref.shots[ids])
                         if len(i:=ids[ref.shots[ids]==s])]
    points=np.asarray(ref.meta['landmark_indices'])
    def project(v,t,i):
        uv=v[points]@t.K[i].T
        return uv[:,:2]/uv[:,2:]
    errors=[]
    max_mm,mean_mm,worst_px=[],[],[]
    for i in ids:
        diag=np.linalg.norm(ref.boxes[i,2:]-ref.boxes[i,:2])
        p,q=(engine.mesh(t,int(i))[0] for t in (take,ref))
        delta=np.linalg.norm(p.astype(np.float64)-q,axis=-1)*1000.
        max_mm.append(float(delta.max()))
        mean_mm.append(float(delta.mean()))
        u,v=project(p,take,i),project(q,ref,i)
        span=np.linalg.norm(u-v,axis=-1)
        worst_px.append(float(span.max()))
        err=lambda pts:np.median(np.linalg.norm(pts-ref.points[i],axis=-1))/diag*100
        errors.append([err(u),err(v),float(np.median(span))])
    e,base,uv=np.asarray(errors).T
    return dict(frames=len(take),aligned=int(len(ids)),valid_mismatches=int(sum(take.valid!=ref.valid)),
                shot_mismatches=int(sum(take.shots!=ref.shots)),absolute_delta=changes,
                landmark_median_percent=summary(e),reference_percent=summary(base),
                projected_point_difference_px=summary(uv),frame_max_projected_px=summary(worst_px),
                peak_shift_frames=shift,vertices_per_frame=len(delta),frame_max_mm=summary(max_mm),
                frame_mean_mm=summary(mean_mm),worst_frame=int(ids[np.argmax(max_mm)]))


def measure(args):
    if args.pipeline and args.device not in api.GPU_DEVICES:
        raise ValueError('Use --pipeline only with a GPU prediction device')
    if args.repeats<0 or args.start<0 or (args.stop and args.stop<=args.start):
        raise ValueError('Expected a non-empty range and non-negative repeat count')
    media=Media([args.input])
    selection=media[args.start:args.stop or None]
    if media.video:
        fingerprint=media.video_content_hash
    else:
        with args.input.open('rb') as stream:
            fingerprint=file_digest(stream,'sha256').hexdigest()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    report=dict(source_sha256=fingerprint,device=args.device,threads=args.threads,quality=args.quality,
                pipeline=args.pipeline,
                model_hashes={k:assets.files_for(k)['model.tflite'] for k in ('small','large','gmr','mapper')},
                frames=len(selection),size=media.size,fps=media.fps,runs=[])
    result=None
    def save():
        (out/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
    try:
        with Monitor() as memory:
            engine=api.Engine(args.models,device=args.device,threads=args.threads,quality=args.quality)
            for i in range(args.repeats+1):
                track_timer=Timer(' 三维预测 ' if args.pipeline else '定位与跟踪 ')
                predict_timer=Timer('预测三维参数 ')
                start=perf_counter()
                if args.pipeline:
                    if not media.video or len(selection)<3:
                        raise ValueError('Pipeline timing requires at least three video frames')
                    track,take=engine.analyze(selection,mode='video',fps=media.fps,progress=track_timer)
                else:
                    track=engine.track(selection,mode='video' if media.video else 'batch',fps=media.fps,progress=track_timer)
                    mid=perf_counter()
                    take=engine.predict(selection,track,progress=predict_timer)
                end=perf_counter()
                media.bind_timing(take,args.start)
                if not take.valid.any():
                    raise RuntimeError('No valid frames')
                row=dict(run=i,cold=i==0,total_s=end-start,
                         valid=int(take.valid.sum()),shots=np.unique(take.shots,return_counts=True)[1].tolist(),
                         memory_mib=memory.sample(),backend=take.meta['prediction'],
                         locator=take.meta.get('tracking'),acceleration=take.meta.get('tracking_acceleration'))
                if 'cuda_fused_graph' in take.meta:
                    row['cuda_fused_graph']=take.meta['cuda_fused_graph']
                if 'tensor_core' in take.meta:
                    row['tensor_core']=take.meta['tensor_core']
                if 'glr_review' in take.meta:
                    row['review']=take.meta['glr_review']
                if args.pipeline:
                    row.update(combined=track_timer.metrics())
                else:
                    row.update(locate_s=mid-start,predict_s=end-mid,
                               tracking=track_timer.metrics(),prediction=predict_timer.metrics())
                if result is None:
                    result=take
                    api.save_take(out/'take.npz',take)
                else:
                    from gnmstudio.takes import SHAPES
                    row['repeat_max_delta']={k:float(np.max(np.abs(
                        getattr(take,k).astype(np.float64)-getattr(result,k)))) for k in SHAPES}
                print('Run',i,round(end-start,3),'seconds',row['valid'],'valid',row['memory_mib'],flush=True)
                report['runs'].append(row)
                save()
            if len(report['runs'])>1:
                hot=report['runs'][1:]
                metrics=('total_s',) if args.pipeline else ('locate_s','predict_s','total_s')
                report['hot_median_s']={k:float(np.median([r[k] for r in hot])) for k in metrics}
            engine.close()
        report['memory']=memory.report()
        if args.reference:
            original=json.loads((args.reference/'metrics.json').read_text('utf8'))
            assert original['source_sha256']==fingerprint
            report['comparison']=evaluate(result,api.load_take(args.reference/'take.npz'),engine)
            print(json.dumps(report['comparison']),flush=True)
        save()
    finally:
        media.close()
        if 'engine' in locals():
            engine.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--device',choices=['cpu','cuda','gpu','auto','tensor','tensor_exact','cuda_base'],default='cpu')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--pipeline',action='store_true')
    p.add_argument('--quality',choices=['fast','quality','review'],default='fast')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--stop',type=int,default=0)
    p.add_argument('--reference',type=Path)
    p.add_argument('--repeats',type=int,default=3,help='additional warm runs')
    measure(p.parse_args())
