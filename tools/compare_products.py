"""Compare a portable Studio and an independently installed GNM node pack.

Run 'studio' with the extracted portable interpreter, then 'node' with the
ComfyUI environment. Supply the same sample image and model library to both.
The local NPZ contains facial parameters and images. Share only the summary.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import ExitStack, contextmanager
import copy
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


@contextmanager
def chdir(path):
    original = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


def local(event, args):
    if event in ('socket.connect','socket.sendto','socket.getaddrinfo','socket.gethostbyname','socket.gethostbyaddr'):
        host=args[-1][0] if event in ('socket.connect','socket.sendto') else args[0]
        if host not in (None,'localhost','127.0.0.1','::1'):
            raise PermissionError('This verification is offline')


def differences(base, actual):
    import numpy as np
    if set(base)!=set(actual):
        raise ValueError('Different result names')
    report={}
    for key in sorted(base):
        a,b=np.asarray(base[key]),np.asarray(actual[key])
        if a.shape!=b.shape:
            raise ValueError('Different shapes for '+key)
        if a.dtype.kind in 'SU':
            if not np.array_equal(a,b):
                raise ValueError('Different names for '+key)
            continue
        delta=np.abs(a.astype(np.float64)-b.astype(np.float64)).ravel()
        if not len(delta) or not np.isfinite(delta).all():
            raise ValueError('Invalid comparison data for '+key)
        report[key]=dict(shape=list(a.shape),maximum=float(delta.max()),
                         p95=float(np.percentile(delta,95)),count=int(np.count_nonzero(delta)))
    return report


def gaze(take, curves):
    import numpy as np
    sample=copy.deepcopy(take)
    sample.expression.fill(0)
    joints=sample.meta['joints']
    eyes=[joints.index(k+'_eye') for k in ('left','right')]
    rows=[]
    for side,joint,angle,direction in (('none',None,0,None),('l',eyes[0],.16,'left'),('r',eyes[1],-.16,'right')):
        sample.rotations[:,eyes,:]=0
        if joint is not None:
            sample.rotations[0,joint,1]=angle
        row=curves(sample)
        v=np.asarray(row['values'])[0]
        names=row['names']
        moving=[name for name,val in zip(names,v) if name.startswith('eyes_look_') and abs(val)>1.e-6]
        if len([n for n in names if n.startswith('eyes_look_')])!=8:
            raise ValueError('Unexpected gaze coefficient list')
        if moving!=(['eyes_look_'+direction+'_'+side] if direction else []):
            raise ValueError('Unexpected gaze direction '+str(moving))
        rows.append(v)
    return np.array(rows)


def collect(rgb, predict, mesh, curves, draw, device):
    import numpy as np
    if rgb.shape!=(480,384,3):
        raise ValueError('Use First-Take/portrait.jpg for the fixed crops')
    results={'sample_sha':np.array(sha256(rgb.tobytes()).hexdigest())}
    shifted=np.pad(rgb[:,56:],((0,0),(0,56),(0,0)),mode='edge')
    for label,img in [('direct',rgb),('intrinsics',rgb),('automatic',rgb),('left_edge',shifted)]:
        fixed=label in ('direct','intrinsics')
        box=(44,16,347,458) if fixed else None
        camera='445,449,192,240' if label=='intrinsics' else ''
        direct=label=='direct'
        take=predict(img,box,camera,direct)
        if len(take)!=1 or not take.valid.all():
            raise ValueError('No valid output in '+label)
        expected_backend='CUDA FP32' if device in ('cuda','cuda_base') else 'LiteRT CPU'
        if device in ('tensor','tensor_exact'):
            detail=take.meta.get('tensor_core',{})
            if (detail.get('fallback_reason') or detail.get('checks')!=1
                    or detail.get('predicted_frames')!=1 or detail.get('exact')!=(device=='tensor_exact')):
                raise ValueError('Tensor Core did not complete a checked single frame')
            expected_backend='CUDA FP32' if detail['fp32_frames'] else 'CUDA Tensor Core'
        expected_signature='inference' if direct else 'inference_with_camera_to_image'
        if take.meta.get('prediction')!=expected_backend or take.meta.get('signature')!=expected_signature:
            raise ValueError('Unexpected prediction backend or GMR signature')
        if device=='cuda_base' and take.meta.get('cuda_fused_graph') is not False:
            raise ValueError('The baseline must use the original FP32 graph')
        if camera:
            np.testing.assert_array_equal(take.K[0],[[445,0,192],[0,449,240],[0,0,1]])
        for k in ('valid','boxes','identity','expression','rotations','translation','K','points','sigmas'):
            results[label+'_'+k]=getattr(take,k).copy()
        verts,tri=mesh(take)
        if verts.shape!=(17821,3) or tri.shape!=(35324,3) or tri.min()<0 or tri.max()>=len(verts):
            raise ValueError('Unexpected topology')
        results[label+'_vertices_m']=verts
        results[label+'_triangles']=tri
        mapped=curves(take)
        if len(set(mapped['names']))!=68 or np.shape(mapped['values'])!=(1,68):
            raise ValueError('Unexpected OpenXR channels')
        results[label+'_names']=np.array(mapped['names'])
        results[label+'_curves']=np.array(mapped['values'])
        if label=='automatic':
            results['gaze']=gaze(take,curves)
            for k in ('clay','depth','normal','mask','wire','contour','overlay','points','left_eye','right_eye','mouth'):
                pixels,mask=draw(take,img,k)
                if (pixels.shape!=rgb.shape or pixels.dtype!=np.uint8 or mask.shape!=rgb.shape[:-1] or
                    not mask.max()>0 or mask.max()>1 or mask.min()<0):
                    raise ValueError('Unexpected render for '+k)
                results[k+'_rgb']=pixels
                results[k+'_mask']=mask
    return results


def settings(k):
    if k in ('left_eye','right_eye','mouth'):
        return dict(mode='mask',region=k,dilate=2,feather=1)
    return dict(mode=k)


def studio(args,rgb):
    from gnmstudio import api
    import numpy as np
    home=Path(sys.executable).resolve().parents[1]
    if not (home/'GNM-Studio.exe').is_file() or not Path(api.__file__).resolve().is_relative_to(home):
        raise ValueError('Run with the portable Studio runtime')
    e=api.Engine(args.models,device=args.device,threads=8)
    try:
        def predict(img,box,camera,direct):
            track=e.track([img],mode='manual' if box else 'batch',box=box,manual=bool(box))
            return e.predict([img],track,camera=camera,signature='inference' if direct else 'inference_with_camera_to_image')
        def draw(take,img,k):
            return e.render(take,0,image=img if k in ('overlay','points') else None,**settings(k))
        results=collect(rgb,predict,e.mesh,e.curves,draw,args.device)
        results['device']=np.array(args.device)
        with args.reference.open('xb') as stream:
            np.savez(stream,**results)
        print('Reference fields',len(results))
    finally:
        e.close()


def node(args,rgb):
    import numpy as np
    if not (args.package/'gnmstudio/api.py').is_file():
        raise ValueError('Use the independently built node package')
    sys.path.insert(0,str(args.host))
    sys.argv[:]=['main.py','--cpu','--offline']
    import comfy.options
    comfy.options.enable_args_parsing()
    import folder_paths
    import torch
    spec=importlib.util.spec_from_file_location('gnm_comparison_node',args.package/'__init__.py')
    package=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=package
    spec.loader.exec_module(package)
    folder_paths.add_model_folder_path('gnm',str(args.models),is_default=True)
    extension=asyncio.run(package.comfy_entrypoint())
    registry={t.GET_SCHEMA().node_id:t for t in asyncio.run(extension.get_node_list())}
    if len(registry)!=16 or not Path(package.host.core().__file__).resolve().is_relative_to(args.package):
        raise ValueError('Expected the private core and 16 registered nodes')
    def call(name,**options):
        return registry[name].execute(**options).result
    def tensor(img):
        return torch.tensor(img,dtype=torch.float32)[None]/255
    with ExitStack() as cleanup:
        cleanup.enter_context(torch.inference_mode())
        cleanup.enter_context(patch.object(package.host,'interrupt'))
        cleanup.enter_context(patch.object(package.host,'progress',return_value=lambda *a:None))
        assets=call('GNMLoadAssets',device=args.device,threads=8)[0]
        def predict(img,box,camera,direct):
            images=tensor(img)
            track=call('GNMDetectTrack',assets=assets,images=images,mode='manual' if box else 'batch',
                       box=','.join(map(str,box)) if box else '',preview=False)[0]
            return call('GNMPredictHead',assets=assets,images=images,track=track,
                        projection='direct' if direct else 'intrinsics',camera=camera)[0]
        def mesh(take):
            native=call('GNMToMesh',assets=assets,params=take)[0]
            # glTF (+Y up, -Z forward) to camera coordinates (+Y down, +Z forward).
            return native.vertices[0].numpy()*np.array([1,-1,-1],np.float32),native.faces[0].numpy()
        def curves(take):
            return call('GNMExpressionCurves',assets=assets,params=take)[0]
        def draw(take,img,k):
            pixels,mask=call('GNMRenderPass',assets=assets,params=take,
                             images=tensor(img) if k in ('overlay','points') else None,**settings(k))
            return np.rint(pixels[0].numpy()*255).astype('uint8'),mask[0].numpy()
        results=collect(rgb,predict,mesh,curves,draw,args.device)
        results['device']=np.array(args.device)
    with np.load(args.reference,allow_pickle=False) as ref:
        checks=differences(ref,results)
    summary={'device':args.device,'python':sys.version.split()[0],'sample_rgb_sha256':str(results['sample_sha']),
             'comparisons':len(checks),'mismatches':sum(bool(v['count']) for v in checks.values()),'fields':checks}
    with args.result.open('x',encoding='utf8') as file:
        json.dump(summary,file,indent=2,allow_nan=False)
    print('Checks',len(checks),'different',summary['mismatches'],[k for k,v in checks.items() if v['count']])
    if summary['mismatches']:
        raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('product',choices=('studio','node'))
    p.add_argument('reference',type=Path)
    for key in ('sample','models','host','package','result'):
        p.add_argument('--'+key,type=Path,required=key in ('sample','models'))
    p.add_argument('--device',choices=('cpu','cuda','tensor','tensor_exact','cuda_base'),default='cpu')
    args=p.parse_args()
    if not sys.flags.isolated:
        p.error('Use each interpreter with -I -B')
    for key in ('sample','models','host','package','result','reference'):
        value=getattr(args,key)
        if value is not None:setattr(args,key,value.resolve())
    if args.product=='node' and not all((args.host,args.package,args.result)):
        p.error('Node verification requires --host, --package and --result')
    target=args.reference if args.product=='studio' else args.result
    if target.exists():
        raise FileExistsError(target)
    sys.addaudithook(local)
    os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',
                      TRANSFORMERS_OFFLINE='1',OTEL_SDK_DISABLED='true',OPENBLAS_NUM_THREADS='2')
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='pair-') as folder:
        for key in ('TMP','TEMP','TMPDIR','HF_HOME','TORCH_HOME','NUMBA_CACHE_DIR','CUDA_CACHE_PATH'):
            os.environ[key]=folder
        tempfile.tempdir=folder
        from PIL import Image
        import numpy as np
        with Image.open(args.sample) as im:
            rgb=np.array(im.convert('RGB'))
        # All paths above have already been resolved. Match the launcher's
        # working directory so LiteRT can discover its DLLs through a narrow
        # relative path, even when the unpack location contains CJK text.
        # This tool is a stand-alone process. Never change the running host.
        if args.product=='studio':
            with chdir(Path(sys.executable).resolve().parents[1]):
                studio(args,rgb)
        else:
            with chdir(Path(sys.prefix).resolve()):
                node(args,rgb)


if __name__=='__main__':
    main()
