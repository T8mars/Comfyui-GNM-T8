"""Check native CUDA graph lifetimes alongside an independent PyTorch allocation.

For an isolated test environment with CUDA-enabled PyTorch only. Never run from
a live ComfyUI queue. This benchmark neither clears the PyTorch cache nor changes
the host's memory policy. Free memory readings include unrelated GPU clients.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def run(args):
    import torch
    from gnmstudio import api,takes
    from desktop.workflow import Media
    from tools.benchmark import Monitor

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA-enabled PyTorch required')
    if not (0<=args.hold_mib<=4096 and 1<=args.loops<=100):
        raise ValueError('Use 0..4096 MiB and 1..100 repetitions')
    if torch.cuda.mem_get_info()[0]<(args.hold_mib+4608)*2**20:
        raise RuntimeError('Insufficient device memory for this stress check')
    cuda=torch.device('cuda:0')
    metadata=dict(torch=torch.__version__,runtime=torch.version.cuda,device=torch.cuda.get_device_name(),
                  hold_mib=args.hold_mib,loops=args.loops,quality=args.quality,samples=[])
    def sample(label):
        torch.cuda.synchronize()
        free,total=torch.cuda.mem_get_info()
        data=dict(stage=label,used_mib=(total-free)/2**20,torch_live_mib=torch.cuda.memory_allocated()/2**20,
                  torch_reserved_mib=torch.cuda.memory_reserved()/2**20)
        metadata['samples'].append(data)
        print(json.dumps(data),flush=True)
        return data
    def policy():
        return (torch.get_float32_matmul_precision(),torch.are_deterministic_algorithms_enabled(),
                torch.cuda.current_device(),torch.cuda.current_stream().cuda_stream)
    before=policy()
    stream=torch.cuda.Stream(device=cuda)
    with torch.inference_mode(),torch.cuda.stream(stream):
        guard=torch.full((args.hold_mib,1024,1024),157,device=cuda,dtype=torch.uint8)
        rng=torch.Generator(device=cuda).manual_seed(7233)
        x=torch.rand((1024,1024),device=cuda,generator=rng)
        expected=x@x
        original=guard.data_ptr()
        def test_other_client():
            if (guard.data_ptr()!=original or (args.hold_mib and any(t.item()!=157 for t in torch.aminmax(guard)))
                    or not torch.equal(x@x,expected)):
                raise AssertionError('unrelated CUDA data or compute result changed')
        test_other_client()
        initial=sample('torch_resident')
        video=Media([ROOT/'examples/First-Take/source.mp4'])
        engine=api.Engine(args.models,device='cuda',quality=args.quality)
        try:
            frames=video[97:103]
            reference=None
            with Monitor() as monitor:
                for i in range(args.loops):
                    start=perf_counter()
                    _,take=engine.analyze(frames,fps=video.fps)
                    elapsed=perf_counter()-start
                    if not take.valid.all():
                        raise AssertionError('Missing tracks')
                    if reference is None:
                        reference=take
                    else:
                        for k in takes.SHAPES:
                            np.testing.assert_array_equal(getattr(reference,k),getattr(take,k),err_msg=k)
                    test_other_client()
                    row=sample(f'run_{i+1}')
                    row['elapsed_s']=elapsed
                    if row['torch_live_mib']!=initial['torch_live_mib']:
                        raise AssertionError('unexpected changes to PyTorch tensors')
                def abort(i,n,msg):
                    if i>=3: raise InterruptedError('deliberate interruption')
                try:
                    engine.analyze(frames,fps=video.fps,progress=abort)
                except InterruptedError:
                    pass
                else:
                    raise AssertionError('cancellation ignored')
                if engine._models:
                    raise AssertionError('cancelled models retained')
                sample('after_cancel')
                _,resumed=engine.analyze(frames,fps=video.fps)
                for k in takes.SHAPES:
                    np.testing.assert_array_equal(getattr(resumed,k),getattr(reference,k),err_msg=k)
                sample('recovered')
                engine.release('track')
                sample('release_track')
                engine.release('predict')
                sample('release_prediction')
                engine.close()
                test_other_client()
                sample('closed')
            metadata['process']=monitor.report()
        finally:
            video.close()
            engine.close()
    if policy()!=before:
        raise AssertionError('caller precision, determinism, device or current stream changed')
    metadata.update(torch_guard_intact=True,torch_matmul_unchanged=True,torch_policy_unchanged=True,
                    outputs_identical=len(takes.SHAPES),interrupt_recovered=True)
    with args.output.open('x',encoding='utf8') as f:
        json.dump(metadata,f,ensure_ascii=False,indent=2,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--quality',choices=['fast','review'],default='review')
    p.add_argument('--hold-mib',type=int,default=1024)
    p.add_argument('--loops',type=int,default=10)
    run(p.parse_args())
