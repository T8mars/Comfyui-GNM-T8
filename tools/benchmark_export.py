"""Reproduce the Studio MP4 benchmark on a saved take and corresponding video.

Time complete exports including the audio pass. Decode every frame separately
after timing, and compare decoded hashes and time codes with a previous run.
The output directory is always new. --implementation selects trusted local code.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from unittest.mock import patch
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import av
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def _stream_sha256(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest


def digest(p):
    with p.open('rb') as f:
        return _stream_sha256(f).hexdigest()


def inspect(path,take):
    video,audio=sha256(),sha256()
    with av.open(str(path),options={'protocol_whitelist':'file'}) as c:
        stream=c.streams.video[0]
        if (stream.codec_context.width,stream.codec_context.height)!=(take.width,take.height):
            raise AssertionError('unexpected output resolution')
        has_audio=bool(c.streams.audio)
        timestamps=[]
        for frame in c.decode(video=0):
            timestamps.append(float(frame.pts*frame.time_base))
            video.update(np.ascontiguousarray(frame.to_ndarray(format='rgb24')))
        if len(timestamps)!=len(take):
            raise AssertionError('incorrect frame count')
        error=np.max(np.abs(np.asarray(timestamps)-take.times+take.times[0]))
        if error>max(.001,float(stream.time_base)):
            raise AssertionError(('incorrect video timing',error))
    samples=0
    peak=rate=0
    if has_audio:
        with av.open(str(path),options={'protocol_whitelist':'file'}) as c:
            for frame in c.decode(audio=0):
                rate=frame.sample_rate
                samples+=frame.samples
                pcm=np.ascontiguousarray(frame.to_ndarray())
                audio.update(pcm)
                peak=max(peak,float(np.max(np.abs(pcm))))
    return dict(frames=len(timestamps),max_timestamp_error_s=float(error),audio_present=has_audio,
                audio_samples=samples,audio_rate=rate,audio_peak=peak,
                audio_duration_s=(samples/rate if samples else 0),file_bytes=path.stat().st_size,
                video_rgb_sha256=video.hexdigest(),audio_pcm_sha256=audio.hexdigest() if samples else None)


def measure(opt):
    impl=opt.implementation.resolve()
    sys.path.insert(0,str(impl))
    from desktop import workflow as wf,app
    from gnmstudio import api
    from tools.benchmark import Monitor
    if not all(Path(m.__file__).resolve().is_relative_to(impl) for m in (wf,app,api)):
        raise ImportError('Mixed source trees')
    opt.output.mkdir(parents=True,exist_ok=False)
    media=wf.Media([opt.source])
    e=api.Engine(opt.models)
    try:
        take=api.load_take(opt.take)
        if len(media)!=len(take) or media.size!=(take.width,take.height):
            raise ValueError('Use a take covering the exact input video')
        with av.open(str(opt.source),options={'protocol_whitelist':'file'}) as c:
            has_audio=bool(c.streams.audio)
        report=dict(source_sha256=digest(opt.source),take_sha256=digest(opt.take),
                    frames=len(take),width=take.width,height=take.height,fps=take.fps,
                    valid=int(take.valid.sum()),cuts=np.r_[0,np.flatnonzero(np.diff(take.shots))+1].tolist(),
                    view=opt.view,runs=[])
        ref=None
        if opt.reference:
            prior=json.loads((opt.reference/'metrics.json').read_text('utf8'))
            if any(report[k]!=prior[k] for k in report if k!='runs'):
                raise ValueError('Output references come from different materials')
            ref=prior['runs'][0]['verification']
        state=dict(app.CONTROLS,view=opt.view,audio=True,size='原始画幅')
        outputs=[]
        for i in range(opt.repeats+1):
            logs=[]
            def update(count,n,msg):
                if n>1 and count%100==0:
                    row=[int(count),round(perf_counter()-start,3),*mon.sample()]
                    print(i,row,flush=True)
                    logs.append(row)
            job=wf.Export(e,api,take,state,media,0,0,len(take)-1,0,'视频 MP4',opt.output,'applied')
            baseline=(patch.object(wf.render_queue,'choose',return_value=1)
                      if opt.serial_render and hasattr(wf,'render_queue') else nullcontext())
            with baseline, Monitor() as mon:
                start=perf_counter()
                out=job.run(update)
                elapsed=perf_counter()-start
            workers=getattr(job,'render_workers',1)
            if workers not in (1,2,3) or opt.serial_render and workers != 1:
                raise AssertionError('Unexpected number of render sessions')
            report['runs'].append(dict(cold=i==0,export_s=elapsed,memory=mon.report(),
                                       render_workers=workers,measurements=logs))
            outputs.append(out/'render.mp4')
            print('run',i,'seconds',elapsed,flush=True)
        if opt.repeats:
            report['hot_median_s']=float(np.median([r['export_s'] for r in report['runs'][1:]]))
        e.close()
        for row,out in zip(report['runs'],outputs):
            row['verification']=data=inspect(out,take)
            if data['audio_present']!=has_audio:
                raise AssertionError('unexpected audio status')
            if ref is not None:
                row['matches']={k:data[k]==ref[k] for k in
                    ('frames','video_rgb_sha256','audio_present','audio_pcm_sha256','audio_rate','audio_samples')}
                print('reference comparison',row['matches'],flush=True)
            else:
                ref=data
        with (opt.output/'metrics.json').open('x',encoding='utf8') as f:
            json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
    finally:
        media.close()
        e.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('take',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--implementation',type=Path,default=ROOT)
    p.add_argument('--reference',type=Path)
    p.add_argument('--view',default='白模')
    p.add_argument('--serial-render',action='store_true',help='Measure a single frame at a time without changing other settings')
    p.add_argument('--repeats',type=int,default=1)
    args=p.parse_args()
    if args.repeats<0:
        p.error('Expected non-negative warm run count')
    measure(args)
