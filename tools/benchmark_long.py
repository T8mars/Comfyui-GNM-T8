"""Measure uninterrupted Studio analysis on repeated, independently cut video.

The local CFR source must end on a different shot from its first frame.
Remux, then check every repeated numeric result and NPZ round trip. Follow
with benchmark_export.py and verify_markers.py to check video timing and audio.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from desktop.workflow import Media,ffmpeg
from gnmstudio._files import file_digest
from gnmstudio import api,takes
from tools.benchmark import Monitor


def prepare(source,dest,copies):
    clip=Media([source])
    try:
        n,fps=len(clip),clip.fps
        if not clip.video or clip.variable_timing or n<2 or not 2<=copies<=200000//n:
            raise ValueError('Expected a CFR clip and 2+ copies totalling at most 200000 frames')
    finally:
        clip.close()
    ff=[str(ffmpeg()),'-nostdin','-loglevel','error','-n']
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part=Path(tmp)/'unit.mp4'
        subprocess.run([*ff,'-protocol_whitelist','file','-i',str(source),'-map','0:v:0','-c:v','copy',
                        '-map_metadata','-1',str(part)],check=True)
        listing=Path(tmp)/'concat.txt'
        listing.write_text('ffconcat version 1.0\n'+('file unit.mp4\nduration %.9f\n'%(n/fps))*copies,
                           encoding='ascii',newline='\n')
        subprocess.run([*ff,'-protocol_whitelist','file','-f','concat','-safe','1','-i',str(listing),
                        '-f','lavfi','-i',f'sine=frequency=440:sample_rate=48000:duration={n*copies/fps:.9f}',
                        '-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','96k',
                        '-af',"volume='if(between(mod(t,10),0.4,0.6),0.8,0.02)':eval=frame",
                        '-map_metadata','-1',str(dest)],check=True)
    return n,fps


def measure(opt):
    out=opt.output
    out.mkdir(parents=True,exist_ok=False)
    if opt.unit_frames:
        video_file=opt.input
        n=opt.unit_frames
        clip=Media([video_file])
        try:
            if not clip.video or n<2 or len(clip)!=n*opt.copies:
                raise ValueError('The input must contain the requested number of complete units')
            fps=clip.fps
        finally:
            clip.close()
    else:
        video_file=out/'source.mp4'
        n,fps=prepare(opt.input,video_file,opt.copies)
    with opt.input.open('rb') as f:
        sample=file_digest(f,'sha256').hexdigest()
    with video_file.open('rb') as f:
        digest=file_digest(f,'sha256').hexdigest()
    video=Media([video_file])
    e=api.Engine(opt.models,device=opt.device,threads=opt.threads)
    readings=[]
    row=dict(input_sha256=sample,source_sha256=digest,device=e.device,threads=e.threads,
             frames=len(video),unit_frames=n,size=video.size,fps=video.fps,copies=opt.copies,
             duration_s=len(video)/video.fps,measurements=readings,
             audio_markers={'period_s':10,'on_s':.4,'off_s':.6,'tone_hz':440,'sample_rate':48000})
    if opt.unit_frames:
        row.pop('audio_markers')
        row['prepared_source']=True
    try:
        if video.variable_timing or len(video)!=n*opt.copies or abs(fps-video.fps)>1.e-6:
            raise ValueError('Concatenation changed the timeline')
        with Monitor() as mon:
            def observe(i,total,label):
                if i and (i%min(n,150)==0 or i==total) and (not readings or readings[-1]['frame']!=i):
                    ram,peak,board=mon.sample()
                    data=dict(frame=i,elapsed_s=perf_counter()-start,ram_mib=ram,peak_mib=peak,board_mib=board)
                    readings.append(data)
                    print(data,flush=True)
            start=perf_counter()
            track,take=e.analyze(video,fps=fps,mode='video',progress=observe)
            row['elapsed_s']=perf_counter()-start
            video.bind_timing(take,0)
            del track
            e.close()
        row['memory']=mon.report()
        row['valid']=int(take.valid.sum())
        row['tracking']=take.source.get('tracking')
        for name in ('prediction','cuda_fused_graph','tensor_core'):
            if name in take.meta:
                row[name]=take.meta[name]
        row['tracking_acceleration']=take.source.get('tracking_acceleration')
        row['cuts']=np.r_[0,np.flatnonzero(np.diff(take.shots))+1].tolist()
        row['payload_bytes']=sum(getattr(take,k).nbytes for k in takes.SHAPES)
        if not take.valid.all():
            raise AssertionError('Check shot tracking before comparing results')
        api.save_take(out/'take.npz',take)
        check=api.load_take(out/'take.npz')
        for name in takes.SHAPES:
            np.testing.assert_array_equal(getattr(take,name),getattr(check,name))
        row['arrays_roundtripped']=len(takes.SHAPES)
        del check
        if opt.compare:
            reference=api.load_take(opt.compare)
            for name in takes.SHAPES:
                np.testing.assert_array_equal(getattr(take,name),getattr(reference,name),err_msg=name)
            row['arrays_matching_reference']=len(takes.SHAPES)
            del reference
        step=int(take.shots[n-1])+1
        for i in range(1,opt.copies):
            a=i*n
            np.testing.assert_array_equal(take.shots[:n]+step*i,take.shots[a:a+n])
            np.testing.assert_allclose(take.times[:n]+a/fps,take.times[a:a+n],atol=1.e-5,rtol=0)
            for name in takes.SHAPES:
                if name in ('shots','times'):
                    continue
                values=getattr(take,name)
                np.testing.assert_array_equal(values[:n],values[a:a+n])
        row.update(identical_blocks=opt.copies,shot_boundaries_match=True,time_axis_matches=True)
        print('Verified',len(take),'frames',row['elapsed_s'],flush=True)
    finally:
        e.close()
        video.close()
        (out/'metrics.json').write_text(json.dumps(row,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--device',choices=('cpu','cuda','tensor','tensor_exact','cuda_base'),default='cuda')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--unit-frames',type=int,default=0,help='Read a previously prepared stress source with this repeat length')
    p.add_argument('--compare',type=Path,help='Require identical results to the given reference take')
    p.add_argument('--copies',type=int,default=10)
    measure(p.parse_args())
