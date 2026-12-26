"""Compare raster backends on identical meshes and time geometry and curve conversion."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import importlib.util
from types import ModuleType
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gnmstudio import api, render


def run(n, call):
    readings=[]
    for _ in range(n):
        start=perf_counter()
        result=call()
        readings.append(1000*(perf_counter()-start))
    return result,stats(readings)


def stats(readings):
    return dict(p50_ms=float(np.median(readings)),p95_ms=float(np.percentile(readings,95)),
                runs_ms=np.round(readings,4).tolist())


def paired(repeats, current, prior, args):
    """Alternate launch order after warm-up. Retain both sets of raw timings."""
    functions=(current,prior)
    results=[None,None]
    elapsed=[[],[]]
    for i in range(repeats):
        for k in ((0,1) if i%2==0 else (1,0)):
            results[k]=None
            start=perf_counter()
            results[k]=functions[k](*args,backend='numba')
            elapsed[k].append(1000*(perf_counter()-start))
    return (*results,*map(stats,elapsed))


def benchmark(opt):
    take=api.load_take(opt.take)
    if len(take)<32 or not take.valid[:32].all():
        raise ValueError('Please use a take with at least 32 valid frames at the start')
    engine=api.Engine(opt.models)
    baseline=None
    if opt.baseline:
        # Resolve .fastpaint and any other local imports against the selected
        # release. Importing as a bare script silently lost relative imports.
        name="_gnm_prior_benchmark"
        package=ModuleType(name)
        package.__path__=[str(opt.baseline.resolve().parent)]
        sys.modules[name]=package
        spec=importlib.util.spec_from_file_location(name+'.render',opt.baseline)
        baseline=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=baseline
        spec.loader.exec_module(baseline)
    # Match Engine.render's session lifetime without timing camera/mesh
    # caching or UI work. Baseline uses its own original scheduling.
    pool=ThreadPoolExecutor(min(8,engine.threads),thread_name_prefix='GNM-Raster-Bench')
    current=partial(render.render,_pool=pool)
    out=dict(frames=len(take),raster=[],mesh={},curves={},session_workers=min(8,engine.threads))
    model=engine._get('head')
    try:
        for count in (1,8,32):
            arrays=[getattr(take,k)[:count] for k in ('identity','expression','rotations','translation')]
            full=model(*arrays)
            v,perf=run(6,lambda:model(*arrays))
            perf['per_frame_ms']=perf['p50_ms']/count
            check=np.array([engine.mesh(take,i)[0] for i in range(count)])
            perf['max_difference_m']=float(np.max(abs(v-check)))
            out['mesh'][count]=perf
        start=perf_counter()
        first=engine.curves(take)
        out['curves']['cold_s']=perf_counter()-start
        repeated,out['curves']['warm']=run(6,lambda:engine.curves(take))
        assert first==repeated
        vertices,faces=engine.mesh(take,12)
        for w,h,modes,repeats in [(384,480,render.MODES,9),(1080,1920,render.MODES,7)]:
            s=min(w/take.width,h/take.height)
            k=np.array([[s,0,(w-take.width*s)/2],[0,s,(h-take.height*s)/2],[0,0,1]],'f')@take.K[12]
            for mode in modes:
                args=(vertices,faces,k,w,h,mode)
                result=dict(width=w,height=h,mode=mode)
                # Warm-up is separate from timed samples, including optional JIT.
                a,result['first']=run(1,lambda:current(*args,backend='numba'))
                if baseline:
                    baseline.render(*args,backend='numba')
                    a,b,result['compiled'],result['prior']=paired(repeats+1,current,baseline.render,args)
                    result['prior_delta']=int(np.abs(b[0].astype('i2')-a[0]).max())
                    result['prior_mask_delta']=float(np.max(abs(b[1]-a[1])))
                    result['speedup']=result['prior']['p50_ms']/result['compiled']['p50_ms']
                else:
                    a,result['compiled']=run(repeats+1,lambda:current(*args,backend='numba'))
                ref,result['reference']=run(1,lambda:render.render(*args,backend='numpy'))
                result['rgb_delta']=int(np.abs(ref[0].astype('i2')-a[0]).max())
                result['mask_delta']=float(np.max(abs(ref[1]-a[1])))
                out['raster'].append(result)
                print(w,h,mode,round(result['compiled']['p50_ms'],2),result.get('speedup'),
                      result['rgb_delta'],result['mask_delta'],flush=True)
                opt.output.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
        if any(row['rgb_delta']>1 or row['mask_delta']>1e-6 for row in out['raster']):
            raise AssertionError('Render output exceeds tolerance')
        if baseline and any(row['prior_delta'] or row['prior_mask_delta']>1e-6 for row in out['raster']):
            raise AssertionError('Render output differs from the prior release')
    finally:
        pool.shutdown(wait=True)
        engine.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--take',type=Path,default=ROOT/'examples/First-Take/take.npz')
    p.add_argument('--baseline',type=Path,help='optional trusted local render.py with its sibling modules')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    benchmark(args)
