"""Compare 68 OpenXR channels on an identical timeline, shot by shot.

The report contains error statistics and peak offsets, not source frames or
the raw motion. Positive offsets mean the candidate peaks later. Peak offsets
on nearly constant curves are reported as unknown.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gnmstudio._files import file_digest
from gnmstudio import api


def compare(engine,reference,candidate,threshold=.001):
    if (len(candidate)!=len(reference) or not np.isfinite(threshold) or threshold<=0
            or candidate.first_frame!=reference.first_frame
            or not np.allclose(candidate.times,reference.times,rtol=0,atol=1.e-6)):
        raise ValueError('Expected matching frame times and a positive amplitude threshold')
    ids=np.flatnonzero(reference.valid & candidate.valid)
    if not len(ids):
        raise ValueError('No aligned valid frames')
    ref,run=map(engine.curves,(reference,candidate))
    names=ref['names']
    if (len(names)!=68 or names!=run['names'] or any(type(name)!=str or not name for name in names)
            or len(set(names))!=68):
        raise ValueError('Expected the same 68 named channels')
    a,b=[np.asarray(v['values'],np.float64) for v in (ref,run)]
    if (a.shape!=b.shape or a.shape!=(len(reference),68) or
            not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Invalid coefficient arrays')
    intervals=np.r_[0,np.flatnonzero(np.diff(reference.shots))+1,len(reference)]
    result=dict(frames=len(reference),compared=len(ids),peak_threshold=threshold,
                first_frame=reference.first_frame,
                valid_mismatches=int(np.count_nonzero(candidate.valid!=reference.valid)),
                shot_mismatches=int(np.count_nonzero(candidate.shots!=reference.shots)),
                intervals=intervals.tolist(),channels={})
    for j,key in enumerate(names):
        x,y=a[:,j],b[:,j]
        error=abs(x[ids]-y[ids])
        peaks=[]
        for start,stop in zip(intervals,intervals[1:]):
            pos=ids[np.searchsorted(ids,start):np.searchsorted(ids,stop)]
            if len(pos)<2 or min(np.ptp(x[pos]),np.ptp(y[pos]))<threshold:
                peaks.append(None)
                continue
            i1,i2=pos[np.argmax(x[pos])],pos[np.argmax(y[pos])]
            peaks.append(dict(shift_frames=int(i2-i1),shift_ms=float((reference.times[i2]-reference.times[i1])*1000.),
                              value_difference_at_reference_peak=float(y[i1]-x[i1])))
        result['channels'][key]=dict(max_abs=float(error.max()),p95_abs=float(np.percentile(error,95)),
                   mean_abs=float(error.mean()),rmse=float(np.sqrt(np.mean(error**2))),
                   worst_frame=int(ids[np.argmax(error)]),peaks=peaks)
    return result


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    engine=api.Engine(args.models)
    try:
        result=compare(engine,api.load_take(args.reference),api.load_take(args.candidate),args.threshold)
        for label,path in [('reference',args.reference),('candidate',args.candidate)]:
            with path.open('rb') as f:
                result[label+'_sha256']=file_digest(f,'sha256').hexdigest()
        with args.output.open('x',encoding='utf8') as f:
            json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    finally:
        engine.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('candidate',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--threshold',type=float,default=.001)
    run(p.parse_args())
