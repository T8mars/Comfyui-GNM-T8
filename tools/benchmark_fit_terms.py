"""Compare every active v4 loss and the full gradient on shared video poses.

Requires the optional JAX environment. The comparison is separate from
optimisation timing and only records scalar statistics, never the observations.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnmstudio import api, fitter, fit_video


def contrast(a,b):
    ref,run = np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    if ref.shape!=run.shape or not np.isfinite(ref).all() or not np.isfinite(run).all():
        raise AssertionError('Invalid objective or gradient shape/values')
    delta = run-ref
    return dict(max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta)/max(1.e-12,np.linalg.norm(ref))))


def compare(engine, take, selection=(0, 15, 42, 65, 99)):
    import jax
    from gnmstudio._google.prediction import gnm_loader
    from gnmstudio._google.prediction.fitter import forward
    from gnmstudio._google.prediction.fitter.losses import composite, context, face_losses
    from gnmstudio._google.shape import gnm_jax

    head = engine._get('head')
    if not set(gnm_loader.FITTER_HEAD_VERTEX_GROUP_NAMES)<=set(head.vertex_group_names):
        gnm_loader.register_fitter_vertex_groups(head)
    ids = np.asarray(selection)
    if (len(ids)<3 or len(set(take.shots[ids]))!=1 or not np.all(take.valid[ids])
            or not np.all(np.diff(ids)>0)):
        raise ValueError('Use at least three increasing valid frames from a single shot')
    kind,_ = fitter._schedule('video',len(ids),250)
    layout = np.asarray(take.meta['landmark_indices'])
    obs,params = fitter._observations(head,take,ids,layout,kind)
    raw = partial(forward.landmark_fitting_forward,gnm_jnp=gnm_jax.GNM.from_gnm(head))
    base = face_losses.build_face_loss(head)
    reduced,active,count = fit_video.prepare(head,layout)
    if [x.name for x in base]!=[x.name for x in active]:
        raise AssertionError('Loss list changed')
    names = ('identity','expression','rotations','translation')
    def solve(model, terms):
        def objective(values, camera, collection):
            gnm = replace(params.gnm, **{name: replace(getattr(params.gnm,name),value=values[name]) for name in names})
            p = replace(params,gnm=gnm,camera=replace(params.camera,focal_length=
                        replace(params.camera.focal_length,value=camera))).broadcast_to(collection.batch_shape)
            prediction = model(p,collection)
            ctx = context.FittingContext(collection=collection,parameters=p,forward_output=prediction,step=100)
            output = composite.compute_total_loss(terms,ctx)
            return output.total_loss,(output.loss_terms,prediction.landmarks_2d)
        differentiate = jax.jit(jax.value_and_grad(objective,argnums=(0,1),has_aux=True))
        values = {name:getattr(params.gnm,name).value for name in names}
        (loss,(terms,pts)),(gradient,focal) = differentiate(values,params.camera.focal_length.value,obs)
        gradient['focal_length'] = focal
        result = jax.device_get((loss,terms,pts,gradient))
        differentiate.clear_cache()
        return result
    a,b = solve(raw,base),solve(reduced,active)
    loss = {key:dict(full=float(a[1][key]),compact_video=float(b[1][key]),
                     abs_delta=abs(float(a[1][key])-float(b[1][key]))) for key in a[1]}
    return dict(frames=ids.tolist(),backend=jax.default_backend(),vertices=head.num_vertices,reduced=count,
                total_loss=dict(full=float(a[0]),compact_video=float(b[0]),**contrast(a[0],b[0])),
                terms=loss,disabled=[x.name for x in base if x.weight==0.],
                projected_landmarks=contrast(a[2],b[2]),gradient={k:contrast(a[3][k],b[3][k]) for k in a[3]})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path,default=ROOT/'examples/First-Take/original.npz')
    p.add_argument('--models',type=Path,default=ROOT/'models')
    p.add_argument('--selection',type=int,nargs='+',default=[0,15,42,65,99])
    args=p.parse_args()
    engine=api.Engine(args.models)
    try:
        report=compare(engine,api.load_take(args.source),args.selection)
        with args.output.open('x',encoding='utf8') as f:
            json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        print('total',report['total_loss'],'gradient',report['gradient'],flush=True)
    finally:
        engine.close()
