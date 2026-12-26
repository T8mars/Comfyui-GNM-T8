"""Time alternating GMR signatures in one CUDA session using fixed sample crops.

Run each source release in a fresh Python process. Pass the earlier JSON as
--reference to require bitwise equality on every output and every invocation.
This isolates a projection change in the node, not continuous-video throughput.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def run(opts):
    if opts.output.exists():
        raise FileExistsError(opts.output)
    src=opts.implementation.resolve()
    sys.path.insert(0,str(src))
    from gnmstudio import api, takes, __version__
    from desktop.workflow import Media
    # Import the monitor after selecting the implementation. Its top-level
    # imports must agree with the code chosen for the measurement.
    sys.path.insert(0,str(ROOT))
    from tools.benchmark import Monitor
    if not all(Path(m.__file__).resolve().is_relative_to(src) for m in (api,takes)):
        raise RuntimeError('mixed sources')
    sample=ROOT/'examples/First-Take'
    data=api.load_take(sample/'original.npz')
    media=Media([sample/'source.mp4'])
    try:
        ix=(0,8,102,135)
        images=[media[i].copy() for i in ix]
    finally:
        media.close()
    track=api.blank(len(ix),data.width,data.height,data.fps,'batch')
    track.boxes[:]=data.boxes[list(ix)]
    track.valid[:]=True
    signatures=('inference_with_camera_to_image','inference')
    if opts.direct_first:
        signatures=signatures[::-1]
    ref=json.loads(opts.reference.read_text('utf8')) if opts.reference else {}
    baseline=ref.get('outputs',{})
    if opts.reference and set(baseline)!=set(signatures):
        raise ValueError('reference does not contain both signatures')
    meta=dict(version=__version__,indices=ix,signatures=signatures,trials=[],outputs={})
    e=api.Engine(opts.models,device='cuda')
    with Monitor() as mem:
        try:
            backend=e._get('gmr').backend
            package=Path(sys.modules[type(backend).__module__].__file__).parent
            meta['dll']=json.loads((package/'runtime.json').read_text('utf8'))
            meta['model_hash']=backend.digest
            for i in range(2+2*opts.pairs):
                sig=signatures[i%2]
                start=perf_counter()
                take=e.predict(images,track,signature=sig)
                seconds=perf_counter()-start
                if not take.valid.all():
                    raise RuntimeError('unexpected invalid frame')
                hashes={key:sha256(np.ascontiguousarray(getattr(take,key))).hexdigest()
                        for key in takes.SHAPES}
                if hashes!=meta['outputs'].setdefault(sig,hashes) or hashes!=baseline.get(sig,hashes):
                    raise AssertionError('numeric mismatch '+sig)
                row=dict(first_for_signature=i<2,signature=sig,seconds=seconds,
                         board_mib=mem.sample()[2],graphs=len(backend.plans) if hasattr(backend,'plans') else 1)
                meta['trials'].append(row)
                print(i,sig,round(seconds,4),row['board_mib'],flush=True)
            meta['median_s']=median(t['seconds'] for t in meta['trials'] if not t['first_for_signature'])
            if ref:
                meta.update(matches_reference=True,reference_s=ref['median_s'])
        finally:
            e.close()
    meta['memory']=mem.report()
    with opts.output.open('x',encoding='utf8') as f:
        json.dump(meta,f,ensure_ascii=False,indent=2,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--implementation',type=Path,default=ROOT,help='trusted local source checkout')
    p.add_argument('--reference',type=Path)
    p.add_argument('--direct-first',action='store_true')
    p.add_argument('--pairs',type=int,default=5)
    opt=p.parse_args()
    if opt.pairs<1:
        p.error('at least one pair required')
    run(opt)
