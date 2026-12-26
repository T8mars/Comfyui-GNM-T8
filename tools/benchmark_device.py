"""Reproduce the desktop device recommendation without opening a window."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from desktop.benchmark_ui import sample
from gnmstudio.api import benchmark_device


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--threads',type=int,default=0)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    frames,fps=sample(ROOT/'examples/First-Take/source.mp4',lambda *_:None)
    def progress(i,n,msg):
        if i%16==0 and i!=progress.last:
            print(i,n,msg,flush=True)
            progress.last=i
    progress.last=-1
    row=benchmark_device(args.models,frames,fps,threads=args.threads,progress=progress)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(row,f,indent=2,allow_nan=False,ensure_ascii=False)
    print(row['recommended'],row['reason'])


if __name__=='__main__':
    main()
