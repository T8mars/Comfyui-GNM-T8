"""On-demand, local CPU/CUDA comparison. No persistent state or probing at import."""
from __future__ import annotations

from statistics import median
from time import perf_counter

import numpy as np

from .assets import roots_of
from .takes import SHAPES


def _quality(engine, cpu, cuda, notify):
    equal=all(np.array_equal(getattr(cpu,k),getattr(cuda,k))
              for k in ('valid','shots','times','K','boxes','points','sigmas'))
    ids=np.flatnonzero(cpu.valid & cuda.valid)
    if not len(ids):
        return dict(observations_match=False,aligned=0)
    curves=[engine.curves(t) for t in (cpu,cuda)]
    if curves[0]['names']!=curves[1]['names']:
        raise ValueError('OpenXR 输出通道顺序不一致')
    a,b=[np.array(c['values'],dtype=np.float64) for c in curves]
    max_curve=float(np.max(np.abs(a[ids]-b[ids])))
    shift=0
    checked=0
    for name in ('eyes_closed_l','eyes_closed_r','jaw_drop','lips_toward'):
        j=curves[0]['names'].index(name)
        for shot in np.unique(cpu.shots[ids]):
            group=ids[cpu.shots[ids]==shot]
            u,v=a[group,j],b[group,j]
            # A flat track has no meaningful peak.
            if np.ptp(u)<1.e-3:
                continue
            shift=max(shift,abs(int(group[np.argmax(u)])-int(group[np.argmax(v)])))
            checked+=1
    max_vertex=0.
    for position,i in enumerate(ids):
        notify(position)
        x,y=(engine.mesh(t,int(i))[0].astype('d') for t in (cpu,cuda))
        delta=float(np.max(np.linalg.norm(x-y,axis=-1)))*1000.
        if not np.isfinite(delta) or not np.isfinite(max_curve):
            raise ValueError('本机测速产生非有限的顶点或曲线值')
        max_vertex=max(max_vertex,delta)
    return dict(observations_match=equal,aligned=len(ids),vertex_max_mm=max_vertex,
                openxr_max=max_curve,peak_shift=shift,peaks_checked=checked)


def _decision(row):
    if row['valid']!=row['frames'] or not row['observations_match']:
        return 'cpu','请使用原始示例重试，当前存在缺帧或两端的定位结果不同。'
    if not row['repeatable']:
        return 'cpu','相同输入的重复结果不一致，建议保留 CPU 并检查驱动。'
    if row['vertex_max_mm']>.5 or row['openxr_max']>.005 or row['peak_shift']>1:
        return 'cpu','本次几何或眼口曲线偏差超出建议范围，建议使用 CPU。'
    if row['cuda_hot_s']>.8*row['cpu_hot_s']:
        return 'cpu','在本段样片中，CUDA 热运行节省时间不足 20%，建议保留 CPU。'
    return 'cuda','样片数值对照通过，CUDA 热运行节省至少 20% 的时间。'


def benchmark_device(root, images, fps=10., threads=0, progress=None, *, standard=False):
    """Use a short decoded sample. Results are suggestions for this PC only.

    One new engine per device and one cold plus three warm analyses. Keep all
    graphics, timeline, rendering, file I/O and output comparisons out of the
    warm timings. The caller owns the sample and any active project.
    """
    from .api import Engine
    n=len(images)
    if not 3<=n<=64:
        raise ValueError('本机测速请使用 3 至 64 帧的短片')
    roots=roots_of(root)
    row=dict(frames=n,valid=0,standard_cuda=bool(standard),cpu_cold_s=None,cpu_hot_s=None,cuda_cold_s=None,cuda_hot_s=None,
             speedup=None,vertex_max_mm=None,openxr_max=None,peak_shift=None,peaks_checked=0,
             observations_match=False,repeatable=True,aligned=0,recommended='cpu',times_s={})
    total=17*n
    interrupted=False
    last=-1
    def tell(i,label):
        nonlocal interrupted,last
        if progress is not None:
            last=max(last,min(total,int(i)))
            try:
                progress(last,total,label)
            except BaseException:
                interrupted=True
                raise
    def measure(device,offset):
        times=row['times_s'][device]=[]
        selected='cuda_base' if standard and device=='cuda' else device
        engine=Engine(roots,device=selected,threads=threads,quality='fast',low_memory=False)
        row['threads']=engine.threads
        try:
            first=None
            for run in range(4):
                label=device.upper()+(' 首次运行' if run==0 else f' 热运行 {run}/3')
                begin=(offset+2*run)*n
                tell(begin,label)
                def update(i,count,msg):
                    if device=='cuda':
                        index=2*i
                    else:
                        index=i+(n if '三维' in msg else 0)
                    tell(begin+index,label+' · '+msg)
                start=perf_counter()
                _,take=engine.analyze(images,mode='video',fps=fps,progress=update)
                elapsed=perf_counter()-start
                times.append(elapsed)
                if first is None:
                    first=take
                else:
                    row['repeatable']&=all(np.array_equal(getattr(first,k),getattr(take,k)) for k in SHAPES)
            row[device+'_cold_s']=times[0]
            row[device+'_hot_s']=median(times[1:])
            return first
        finally:
            engine.close()

    cpu=measure('cpu',0)
    row['valid']=int(cpu.valid.sum())
    if not row['valid']:
        raise ValueError('测速样片没有有效人脸，请重新解压内置示例')
    try:
        cuda=measure('cuda',8)
        row['cuda_fused_graph']=getattr(cuda,'meta',{}).get('cuda_fused_graph')
    except Exception as exc:
        if interrupted or isinstance(exc,InterruptedError):
            raise
        row['reason']='CUDA 未能完成本机测速，建议使用 CPU。'+str(exc)
        tell(total,'已保留 CPU 测速结果')
        return row
    row['speedup']=row['cpu_hot_s']/max(1.e-12,row['cuda_hot_s'])
    check=Engine(roots,device='cpu',threads=threads)
    try:
        tell(16*n,'正在核对 68 路曲线与网格')
        row.update(_quality(check,cpu,cuda,lambda j:tell(16*n+j,f'核对顶点与曲线 {j+1}/{n}')))
    finally:
        check.close()
    row['recommended'],row['reason']=_decision(row)
    tell(total,'本机测速完成')
    return row


def benchmark_tensor(root, images, fps=10., threads=0, progress=None, *, exact=False):
    """Compare the requested Tensor Core mode directly with this package's CUDA FP32.

    Timings include tracking and all runtime safeguards. Never keep two model
    sets in VRAM at the same time. Do not report a fallback as a Tensor Core win.
    """
    from .api import Engine
    n=len(images)
    if not 3<=n<=64:
        raise ValueError('核验请使用 3 至 64 帧的短片')
    roots=roots_of(root)
    mode='tensor_exact' if exact else 'tensor'
    result={'frames':n,'requested':mode,'times_s':{},'repeatable':True,
            'tensor_runs':[],'recommended':'cuda','speedup':None}
    def tell(i,label):
        if progress:
            progress(min(i,9*n),9*n,label)

    def measure(device,offset):
        label='CUDA FP32' if device=='cuda' else ('逐帧核验' if exact else 'Tensor Core')
        times=result['times_s'][device]=[]
        engine=Engine(roots,device=device,threads=threads,quality='fast',low_memory=False)
        result['threads']=engine.threads
        try:
            first=None
            for k in range(4):
                prefix=label+(' · 首次运行' if not k else f' · 热运行 {k}/3')
                def report(i,total,msg):
                    tell((offset+k)*n+i,prefix+' · '+msg)
                t=perf_counter()
                _,take=engine.analyze(images,mode='video',fps=fps,progress=report)
                times.append(perf_counter()-t)
                if not take.valid.any():
                    raise ValueError('核验样片没有有效人脸')
                if device!='cuda':
                    info=take.meta.get('tensor_core')
                    if not info or info.get("predicted_frames",0)<int(take.valid.sum()):
                        raise RuntimeError("无法确认 Tensor Core 实际执行设备")
                    result['tensor_runs'].append(info)
                if first is None:
                    first=take
                else:
                    result['repeatable']&=all(np.array_equal(getattr(first,f),getattr(take,f)) for f in SHAPES)
            return first
        finally:
            engine.close()

    reference=measure('cuda',0)
    candidate=measure(mode,4)
    result['cuda_fused_graph']=reference.meta.get('cuda_fused_graph')
    result['valid']=int(reference.valid.sum())
    result['identical']=all(np.array_equal(getattr(reference,k),getattr(candidate,k)) for k in SHAPES)
    result['fallback']=next((q['fallback_reason'] for q in result['tensor_runs'] if q.get('fallback_reason')),None)
    judge=Engine(roots,device='cpu',threads=threads)
    try:
        result.update(_quality(judge,reference,candidate,lambda i:tell(8*n+i,'核对顶点与 68 路曲线')))
    finally:
        judge.close()
    ratio=median(result['times_s']['cuda'][1:])/max(1e-12,median(result['times_s'][mode][1:]))
    passed=(result['repeatable'] and result['observations_match'] and result['aligned']==n
            and result['vertex_max_mm']<=.01 and result['openxr_max']<=.0001 and not result['peak_shift'])
    result['within_limits']=passed
    if result['fallback']:
        reason='本机已回退到 CUDA FP32。'+str(result['fallback'])
    elif not passed:
        reason='定位、重复性或输出误差未达到本机测速建议范围，请使用 CUDA 精确预测。'
    elif exact:
        if not result['identical'] or any(t['checks']!=n for t in result['tensor_runs']):
            raise RuntimeError('逐帧精度核验结果不一致，请使用 CUDA 精确预测。')
        reason='每帧均与 CUDA FP32 对照，最终 12 组数组相同。核验模式有双算开销。'
    elif not all(t.get('tensor_frames')==n for t in result['tensor_runs']):
        reason='本次并非每帧均由 Tensor Core 交付，未计算纯加速比。'
    else:
        result['speedup']=ratio
        if ratio>=1.03:
            result['recommended']=mode
            reason='样片的顶点、曲线与重复性检查通过。使用其他视频时可选择逐帧核验。'
        else:
            reason='本机短片未获得稳定的速度优势，建议保留 CUDA 精确预测。'
    result['reason']=reason
    tell(9*n,'本机核验完成')
    return result
