"""Compare trusted, unpacked GNM releases using an alternating run order.

Run from either source checkout. Each child loads only its own copy of the
code and its own CUDA DLL. Both stay warm but only one child computes at a time.
This is measurement code. Neither product launches the other.
"""
from __future__ import annotations
import argparse
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from threading import Event,Thread
from time import perf_counter


ROOT=Path(__file__).resolve().parents[1]


def _stream_sha256(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest


def digest(p):
    with p.open('rb') as f:
        return _stream_sha256(f).hexdigest()


class Counters:
    """Anonymous board-wide counters from the first device. Never change clocks."""
    def __init__(self):
        self.lib=None
        self.handle=ct.c_void_p()
        if os.name=='nt':
            try:
                driver=ct.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/nvml.dll'))
                if not driver.nvmlInit_v2():
                    if not driver.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.handle)):
                        self.lib=driver
                    else:
                        driver.nvmlShutdown()
            except (AttributeError,OSError):
                pass

    def counter(self,name,*args):
        value=ct.c_uint()
        get=getattr(self.lib,'nvmlDeviceGet'+name,None)
        if get and not get(self.handle,*args,ct.byref(value)):
            return value.value

    def collect(self):
        while not self.stop.wait(.5):
            self.data.append(dict(graphics_mhz=self.counter('ClockInfo',0),memory_mhz=self.counter('ClockInfo',2),
                                  power_mw=self.counter('PowerUsage'),temperature_c=self.counter('Temperature',0),
                                  pstate=self.counter('PerformanceState')))

    def __enter__(self):
        self.data=[]
        if self.lib:
            self.stop=Event()
            self.thread=Thread(target=self.collect,daemon=True)
            self.thread.start()
        return self

    def __exit__(self,*_):
        if self.lib:
            self.stop.set()
            self.thread.join()
            self.lib.nvmlShutdown()

    def report(self):
        out=dict(sample_count=len(self.data))
        if self.data:
            for key in self.data[0]:
                vals=[row[key] for row in self.data if row[key] is not None]
                if vals:
                    out[key]=dict(low=min(vals),median=median(vals),high=max(vals))
        return out


def respond(row):
    print('GNM_BENCH '+json.dumps(row,separators=(',',':'),allow_nan=False),flush=True)


def worker(conf):
    src=Path(conf['root'])
    sys.path.insert(0,str(src))
    import numpy as np
    from desktop import workflow
    from gnmstudio import api,takes,__version__
    if not all(Path(m.__file__).resolve().is_relative_to(src) for m in (api,takes,workflow)):
        raise RuntimeError('mixed source trees')
    engine=api.Engine(Path(conf['models']),device='cuda',threads=8)
    media=workflow.Media([Path(conf['input'])])
    try:
        respond(dict(version=__version__,cuda_sha256=digest(src/'gnmstudio/cuda/gnm_cuda.dll'),
                     frames=len(media),width=media.size[0],height=media.size[1]))
        for message in sys.stdin:
            count=int(message)
            if count<1:
                break
            selection=media[:count]
            if len(selection)!=count:
                raise ValueError('frame count exceeds video length')
            with Counters() as counters:
                start=perf_counter()
                t,q=engine.analyze(selection,mode='video',fps=media.fps)
                elapsed=perf_counter()-start
            if q.meta.get('prediction')!='CUDA FP32' or not q.valid.any():
                raise ValueError('no valid CUDA output')
            hashes={k:sha256(np.ascontiguousarray(getattr(q,k))).hexdigest() for k in takes.SHAPES}
            respond(dict(elapsed_s=elapsed,frames=len(t),valid=int(q.valid.sum()),
                         starts=[0,*(np.flatnonzero(np.diff(q.shots))+1).tolist()],
                         tracking=q.meta.get('tracking'),tracking_acceleration=q.meta.get('tracking_acceleration'),
                         board=counters.report(),arrays=hashes))
            del q,t,selection
    finally:
        media.close()
        engine.close()


def receive(process):
    for line in process.stdout:
        if line.startswith('GNM_BENCH '):
            return json.loads(line.split(' ',1)[1])
    raise RuntimeError(f'worker exited unexpectedly ({process.wait()})')


def run(args):
    output=args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(device='cuda',threads=8,source_sha256=digest(args.video),releases={},runs=[])
    procs={}
    try:
        for label,tree in (('previous',args.previous.resolve()),('current',ROOT)):
            config=dict(root=str(tree),input=str(args.video.resolve()),models=str(args.models.resolve()))
            cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',json.dumps(config)]
            proc=procs[label]=subprocess.Popen(cmd,cwd=tree,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                              text=True,encoding='utf8',errors='replace')
            report['releases'][label]=receive(proc)
        n=report['releases']['current']['frames']
        if n<3 or report['releases']['previous']['frames']!=n:
            raise ValueError('need at least three frames and equal frame counts')
        signature=None
        for i in range(args.pairs+1):
            order=('previous','current') if i%2 else ('current','previous')
            for label in order:
                child=procs[label]
                count=n if i else min(8,n)
                child.stdin.write(str(count)+'\n')
                child.stdin.flush()
                record=receive(child)
                if i:
                    if signature is None:
                        signature=record['arrays']
                    if record['arrays']!=signature:
                        raise ValueError('array mismatch: '+', '.join(k for k,h in signature.items()
                                                                    if record['arrays'].get(k)!=h))
                report['runs'].append(dict(pair=i,label=label,**record))
                print(i,label,round(record['elapsed_s'],3),record['valid'],
                      record['board'].get('graphics_mhz'),flush=True)
                output.write_text(json.dumps(report,indent=2),'utf8')
        report['hot_median_s']=times={
            label:median(r['elapsed_s'] for r in report['runs'] if r['label']==label and r['pair'])
            for label in procs}
        report['elapsed_reduction']=1-times['current']/times['previous']
        report['array_hashes_matched']=len(signature)
        output.write_text(json.dumps(report,indent=2),'utf8')
        print(times,report['elapsed_reduction'])
    finally:
        for child in procs.values():
            child.stdin.close()
            child.wait()


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker':
        worker(json.loads(sys.argv[2]))
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument('video',type=Path)
        p.add_argument('previous',type=Path,help='Trusted source tree')
        p.add_argument('output',type=Path)
        p.add_argument('--models',type=Path,default=ROOT/'models')
        p.add_argument('--pairs',type=int,default=4)
        opt=p.parse_args()
        if opt.pairs<1:
            p.error('expected at least one measured pair')
        run(opt)
