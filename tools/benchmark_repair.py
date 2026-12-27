"""Compare one-pass CUDA repair with bidirectional tracking and a fresh decode.

Measures the unrefined shot. The serial arm only times the two compute stages.
The pipeline arm additionally validates, copies the rest of the take, and merges
the result. The warm runs alternate order and compare all saved numeric arrays.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from desktop.workflow import Media
from gnmstudio._files import file_digest
from gnmstudio import api,repair,takes
from tools.benchmark import Monitor


def check(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    data=api.load_take(args.take)
    first,last=api.shot_bounds(data,args.anchor)
    if 'refinement' in data.meta or 'edited' in data.meta or not data.valid[args.anchor]:
        raise ValueError('Use an unedited, unrefined video and a valid anchor')
    box=data.boxes[args.anchor].copy()
    camera=data.K[args.anchor] if data.meta.get('camera_calibrated') else None
    sig=data.meta.get('signature','inference_with_camera_to_image')
    with args.source.open('rb') as f:
        src=file_digest(f,'sha256').hexdigest()
    obj=dict(source_sha256=src,quality=args.quality,frames=len(data),bounds=[first,last],
             anchor=args.anchor,runs=[])
    e=api.Engine(args.models,device='cuda',quality=args.quality)
    media=Media([args.source])
    try:
        if len(media)!=len(data) or media.size!=(data.width,data.height):
            raise ValueError('Expected parameters for the whole source video')
        def serial():
            track=repair._observations(e,media,data,first,last,args.anchor,box,lambda *_:None)
            return e.predict(media[first:last],track,camera=camera,signature=sig)
        def combined():
            result,_=e.repair_shot(media,data,args.anchor,box)
            return result
        args.output.parent.mkdir(exist_ok=True,parents=True)
        for trial in range(args.repeats+1):
            order=['serial','combined']
            if trial%2:
                order.reverse()
            row=dict(warm=bool(trial),order=order)
            results={}
            for mode in order:
                with Monitor() as monitor:
                    start=perf_counter()
                    results[mode]=serial() if mode=='serial' else combined()
                    row[mode+'_s']=perf_counter()-start
                row[mode+'_memory']=monitor.report()
            diff={}
            for k in takes.SHAPES:
                a=getattr(results['combined'],k)
                b=getattr(results['serial'],k)
                old=getattr(data,k)
                outside=np.r_[0:first,last:len(data)]
                np.testing.assert_array_equal(a[outside],old[outside],err_msg=k)
                if k=='shots':
                    b=b+data.shots[first]
                diff[k]=float(np.max(np.abs(a[first:last].astype(float)-b)))
                np.testing.assert_array_equal(a[first:last],b,err_msg=k)
            row['max_abs']=diff
            row['record']=results['combined'].meta['shot_repairs'][-1]
            obj['runs'].append(row)
            print(trial,row['serial_s'],row['combined_s'],max(diff.values()),flush=True)
        obj['hot_median_s']={k:float(np.median([r[k+'_s'] for r in obj['runs'][1:]]))
                              for k in ('serial','combined')}
        args.output.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),'utf8')
    finally:
        media.close()
        e.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path,default=ROOT/'examples/First-Take/source.mp4')
    p.add_argument('--take',type=Path,default=ROOT/'examples/First-Take/original.npz')
    p.add_argument('--anchor',type=int,default=60)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--quality',choices=['fast','review'],default='fast')
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.repeats<1:
        p.error('Need at least one warm run')
    check(args)
