"""Check a single-shot solve against a matching full-length benchmark_refine.py run.

Use only locally trusted source and result files. The clip is never decoded and
neither set of input arrays is modified. Indexing is 1-based in the CLI.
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
from desktop import shot_fit
from gnmstudio._files import file_digest
from gnmstudio import api, takes
from gnmstudio.repair import shot_bounds
from tools.validate_portable import offline


def measure(source, whole, shot, index):
    first, stop = shot_bounds(source,index)
    if not (len(source)==len(whole)==len(shot)):
        raise ValueError("Length mismatch")
    errors={}
    for key in takes.SHAPES:
        before, ref, got = (getattr(t,key) for t in (source,whole,shot))
        if got.shape!=before.shape or got.shape!=ref.shape or got.dtype!=before.dtype:
            raise ValueError("Mismatched tensor "+key)
        if not np.array_equal(before[:first],got[:first]) or not np.array_equal(before[stop:],got[stop:]):
            raise ValueError("Neighbor shot changed: "+key)
        errors[key]=float(np.max(np.abs(got[first:stop].astype(float)-ref[first:stop].astype(float))))
    return dict(frames_1based=[first+1,stop], untouched=len(shot)-(stop-first), arrays=len(errors),
                max_abs_delta=errors, exact=not any(errors.values()),
                executed_steps=shot.meta["refinement"]["last_executed_steps"],
                whole_steps=whole.meta["refinement"]["executed_steps"])


def run(args):
    sys.addaudithook(offline)
    setup=json.loads((args.reference/"metrics.json").read_text("utf8"))
    with args.source.open("rb") as stream:
        signature=file_digest(stream,"sha256").hexdigest()
    if setup["input_sha256"]!=signature:
        raise ValueError("Whole-clip benchmark and target input do not match")
    source=api.load_take(args.source)
    whole=api.load_take(args.reference/"take.npz")
    if type(setup["fast_video"]) is not bool or not 1<=args.frame<=len(source) or not 0<=args.repeats<=20:
        raise ValueError("Invalid frame, preset or repeat count")
    first,stop=shot_bounds(source,args.frame-1)
    if stop-first==len(source):
        raise ValueError("The reference must contain more than one shot")
    settings=dict(steps=setup["steps"],accelerated=setup["fast_video"])
    result=dict(source_sha256=signature,preset=settings,runs=[])
    args.output.mkdir(parents=True,exist_ok=False)
    engine=api.Engine(args.models,device="cpu",threads=8)
    try:
        for i in range(args.repeats+1):
            start=perf_counter()
            local,_=shot_fit.run(engine,source,None,args.frame-1,**settings,progress=lambda *_:None)
            elapsed=perf_counter()-start
            path=args.output/f"shot-{i}.npz"
            api.save_take(path,local)
            saved=api.load_take(path)
            for key in takes.SHAPES:
                np.testing.assert_array_equal(getattr(local,key),getattr(saved,key))
            row=measure(source,whole,saved,args.frame-1)
            row.update(run=i,seconds=elapsed)
            result["runs"].append(row)
            (args.output/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
            print(i,row["frames_1based"],round(elapsed,3),row["exact"],flush=True)
    finally:
        engine.close()
    if not all(r["exact"] for r in result["runs"]):
        raise SystemExit("Non-identical arrays. Inspect metrics.json for the per-array differences.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path,help="Whole-clip benchmark directory")
    p.add_argument("output",type=Path)
    p.add_argument("--source",type=Path,default=ROOT/"examples/First-Take/original.npz")
    p.add_argument("--models",type=Path,default=ROOT/"models")
    p.add_argument("--frame",type=int,default=106)
    p.add_argument("--repeats",type=int,default=1)
    run(p.parse_args())
