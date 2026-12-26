"""Local, one-job Mitsuba worker. No service, network, or saved user preferences.

The parent supplies geometry and a private shared RGBA buffer. This process owns
all LLVM/CUDA context state and ends when its input pipe closes.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys

import numpy as np


def signal(message):
    print('GNM_RENDER '+json.dumps(message, ensure_ascii=True,allow_nan=False),flush=True)


def build(mi, v, f, normals, color, degrees):
    material=mi.load_dict(dict(type='roughplastic',distribution='ggx',alpha=.29,
                               diffuse_reflectance=dict(type='rgb',value=color)))
    shape=mi.Mesh('head',mi.TensorXu(f),mi.TensorXf(v),mi.TensorXf(normals),mi.TensorXf())
    shape.set_bsdf(material)
    c=v.mean(0)
    def panel(where,size,tint,power):
        tf=mi.ScalarTransform4f.look_at(origin=c+np.asarray(where),target=c,
                                        up=(0,1,0)) @ mi.ScalarTransform4f.scale((size,size,1))
        emission=dict(type='rgb',value=[float(i*power) for i in tint])
        return dict(type='rectangle',to_world=tf,emitter=dict(type='area',radiance=emission))
    radians=math.radians(degrees)
    x,y=math.sin(radians),-math.cos(radians)
    # Every area light is outside the object. Hide emitters from direct
    # camera rays to preserve the alpha channel with wide fields of view.
    return mi.load_dict(dict(type='scene',head=shape,
        key=panel([x*.51,y*.51,-.46],.28,[1,.93,.85],5.4),
        fill=panel([.48,-.04,-.46],.25,[.71,.85,1],2.05),
        rim=panel([.24,-.32,.23],.19,[.82,.92,1],6.9),
        integrator=dict(type='path',max_depth=3,hide_emitters=True)))


def trace(mi,dr,scene,img,intrinsics,spp,backend):
    h,w,_=img.shape
    inv=np.linalg.inv(np.asarray(intrinsics,np.float64))
    if not np.isfinite(inv).all():
        raise ValueError('invalid projection')
    # Fixed-size waves bound device memory independently of resolution.
    # Use stable sample sequences over time and reduce on device before copy.
    # Keep arithmetic and random sequences consistent across devices.
    # Opaque constants let each wave and camera reuse the compiled kernel.
    capacity = (1024*1024)//spp
    matrix = [[dr.opaque(mi.Float,float(x)) for x in row] for row in inv]
    sampler=mi.load_dict(dict(type='ldsampler',sample_count=spp))
    sampler.set_samples_per_wavefront(spp)
    integrator=scene.integrator()
    flat=img.reshape(-1,4)
    last=0
    for start in range(0,w*h,capacity):
        pixels=min(capacity,w*h-start)
        n=pixels*spp
        offset=dr.opaque(mi.UInt32,start)
        sampler.seed(offset+8127,n)
        index=dr.arange(mi.UInt32,n)//spp+offset
        offsets=sampler.next_2d()
        dx,dy = mi.Float(index%w)+offsets.x,mi.Float(index//w)+offsets.y
        direction=mi.Vector3f(*(a*dx+b*dy+c for a,b,c in matrix))
        ray=mi.Ray3f(mi.Point3f(0),dr.normalize(direction))
        rgb,hit=integrator.sample(scene,sampler,ray)[:2]
        reduced=[dr.block_sum(channel,spp)*(1./spp) for channel in (rgb.x,rgb.y,rgb.z,mi.Float(hit))]
        dr.eval(*reduced)
        for k,value in enumerate(reduced):
            flat[start:start+pixels,k]=np.asarray(value)
        pc=(start+pixels)*100//(w*h)
        if pc>=last+2:
            signal({'progress':pc})
            last=pc
    if not np.isfinite(img).all():
        raise ValueError('non-finite radiance')


def main():
    from multiprocessing.shared_memory import SharedMemory
    payload=Path(sys.argv[1]).resolve()
    lib=payload/'llvm'
    sys.path.insert(0,str(payload))
    config=json.loads(sys.stdin.readline())
    width,height=config['size']
    backend=config['backend']
    if (backend not in ('llvm','cuda') or config['spp'] not in (16,64,256)
            or min(width,height)<1 or width*height>8_847_360):
        raise ValueError('invalid job')
    dll_handle=None
    if os.name=='nt':
        dll_handle=os.add_dll_directory(str(lib))
    import mitsuba as mi
    import drjit as dr
    mi.set_variant(backend+'_ad_rgb')
    mi.set_log_level(mi.LogLevel.Error)
    if backend=='llvm':
        dr.set_thread_count(config['threads'])
    shared=SharedMemory(config['buffer'])
    image=np.ndarray((height,width,4),dtype=np.float32,buffer=shared.buf)
    try:
        signal({'ready':backend, 'mitsuba':mi.__version__, 'drjit':dr.__version__})
        for command in sys.stdin:
            if command.strip()!='frame':
                raise ValueError('unknown request')
            with np.load('mesh.npz', allow_pickle=False) as data:
                scene=build(mi,data['v'],data['f'],data['ns'],config['color'],config['light'])
                trace(mi,dr,scene,image,data['k'],config['spp'],backend)
            del scene
            if config['exr']:
                mi.Bitmap(image).write('beauty.exr')
            signal({'frame':True})
    finally:
        del image
        shared.close()
        if dll_handle is not None:
            dll_handle.close()


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        signal({'failed':type(exc).__name__+' · '+str(exc)[:450]})
        raise SystemExit(2)
