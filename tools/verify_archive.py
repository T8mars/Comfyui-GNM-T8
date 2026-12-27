"""Check release ZIP integrity and optionally extract into a new directory.

Only local ZIP files produced by tools/package.py are intended as inputs.
"""
import argparse
import hashlib
import json
import shutil
import zipfile
import sys
from pathlib import Path, PurePosixPath

APP_NAME='GNM-Studio-Windows-x64-App.zip'
FORMATS={APP_NAME:'GNM-Studio','GNM-Studio-Windows-x64.zip':'GNM-Studio','GNM-Studio-Source.zip':'GNM',
         'ComfyUI_GNM.zip':'ComfyUI_GNM'}
REJECT={'roadmap.md','__pycache__','studio.json','diagnostics.txt','direct_url.json',
        '.git','.env','sitecustomize.py','usercustomize.py','.aws','.codex'}
BLOCK={'.log','.pyc','.pyo','.part','.nbc','.nbi','.tmp','.key','.pem','.whl','.dmp'}


def digest(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
        return h.hexdigest()


# Pinned separately from the files being verified, as in desktop.quality.
RENDER_LOCK = '1677b4a04b7fceaed96569c14538c58e7126d6d0f277f2b45e4de9c8e10a7f55'


def render_hashes(z, names, prefix, required):
    folder=prefix+'runtime/gnm_render/'
    manifest=folder+'manifest.json'
    members={name for name in names if name.startswith(folder)}
    if not members and not required:
        return {}
    if manifest not in members or z.getinfo(manifest).file_size>1024*1024:
        raise ValueError('Missing or invalid renderer manifest')
    raw=z.read(manifest)
    if hashlib.sha256(raw).hexdigest()!=RENDER_LOCK:
        raise ValueError('Renderer lock mismatch')
    hashes={folder+name:sha for name,sha in json.loads(raw)['files'].items()}
    hashes[manifest]=RENDER_LOCK
    if set(hashes)!=members:
        raise ValueError('Unexpected or incomplete isolated renderer')
    return hashes


def verify(path, output=None, *, full=False):
    top=FORMATS[path.name]
    app=path.name==APP_NAME
    offline=top=='GNM-Studio' and not app
    prefix=top+'/'
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        required=['gnmstudio/'+file for file in (
            'api.py','_compat.py','_files.py','cuda/_native.py','cuda/__main__.py','routing_types.py','assets.json','cuda/gnm_cuda.dll','cuda/EULA-NVIDIA.txt','cuda/runtime.json',
            'cuda/tensor_runtime.json','cuda/tensor.py','cuda/gnm_tensor.dll','cuda/tensor_kernels.cu','cuda/kernels.cu','cuda/exact_ops.cuh',
            'cuda/landmarks.py','render_queue.py','live_profile.py','animation.py','animation_clock.py','motion_sync.py','repair.py','fit_video.py','device_benchmark.py','mirror_vertices.npy','mirror_v4.npy',
            'yunet/LICENSE','_google/LICENSE','_google/NOTICE.txt')]
        required.extend(['README.md','NOTICE.md'])
        if top!='ComfyUI_GNM':
            required+=['gnm_update.py','desktop/update_ui.py','desktop/credits.py','gnmstudio/aux_assets.py',
                       'setup-studio.cmd','setup_studio.py','requirements-lock.txt','desktop/requirements-310.txt','desktop/gnm.ico','desktop/examples/Body-Atlas.png','desktop/examples/Body-Pose.json',
                       'desktop/photo_review.py','desktop/media_timing.py','desktop/shot_editor.py',
                       'desktop/shot_fit.py','desktop/fit_review.py','desktop/hold_analysis.py','desktop/quality.py','desktop/quality_ui.py',
                       'desktop/quality_worker.py','desktop/body_capture.py','desktop/body_blender.py',
                       'gnmstudio/body.py','gnmstudio/body_glb.py','gnmstudio/body_motion.py','gnmstudio/body_ik.py',
                       'desktop/body_camera.py','desktop/body_depth.py','gnmstudio/body_recovery.py','desktop/benchmark_ui.py','desktop/examples/Body-Motion.mp4','desktop/body_assets/LICENSE',
                       'desktop/examples/Body-Occlusion.mp4','desktop/examples/Body-Zoom.mp4',
                       'desktop/body_assets/README.md','desktop/body_motion.py','desktop/alembic_export.py',
                       'desktop/alembic/runtime.json','desktop/alembic/writer.cpp','desktop/alembic/LICENSE-Alembic.txt',
                       'desktop/alembic/LICENSE-Imath.md','desktop/live_profile_ui.py',
                       '中文使用说明.md','desktop/BODY.md','desktop/Blender_GNM.py','desktop/Blender_GNM.md','check.py']
            demo=('data/projects/' if top=='GNM-Studio' else 'examples/')+'First-Take/'
            required+=[demo+n for n in ('scene.json','source.mp4','original.npz','take.npz','card.npz',
                                       'role.npz','portrait.jpg','CREDITS.txt')]
        if top=='GNM-Studio':
            required+=['GNM-Studio.exe','gnm-release.json']
            if offline:
                required+=['runtime/python.exe','runtime/pythonw.exe','runtime/python312._pth','bin/ffmpeg.exe']
            if full or prefix+'中文使用说明.html' in names or prefix+'GNM-Demo.mp4' in names:
                required+=['中文使用说明.html','GNM-Demo.mp4']
        if top=='GNM':
            required+=['__init__.py','tools/README.md','tools/build_update.py','tools/build_linux_cuda.py','tools/portable.py','tools/package.py','tools/verify_archive.py',
                       'tools/verify_release.py','tools/validate_portable.py','tools/benchmark_signatures.py',
                       'tools/benchmark_alternating.py','tools/benchmark_long.py','tools/benchmark_export.py',
                       'tools/benchmark_refine.py','tools/benchmark_render.py','tools/benchmark_device.py',
                       'tools/comfy_queue.py','tools/body_practice.py','tools/body_focal_validate.py','tools/body_camera_validate.py','tools/body_portrait_validate.py','tools/body_depth_validate.py','tools/build_tensor.py','tools/build_cuda.py','tools/build_linux_cuda.py','tools/launcher.cs',
                       'tools/prepare_render.py','tools/benchmark_quality.py','tools/build_alembic.py','tools/live2d_parameters.py',
                       'tools/body_validate.py','tools/body_validate_blender.py','tools/body_example.py',
                       'tools/comfy_real_diffusion.py','tools/comfy_render_bench.py','tools/validate_alembic.py',
                       'tests/test_alembic.py','tests/test_body_motion.py','tests/test_comfy_motion.py',
                       'tests/test_shot_fit.py','tests/test_hold_analysis.py','tests/test_quality.py','tests/test_split_tracking.py',
                       'tests/test_body_camera.py','tests/test_body_depth.py','tests/test_body_depth_ui.py','tests/test_project_snapshot.py','tests/test_content_identity.py',
                       'tests/test_cuda_tensor.py','tests/test_tensor_modes.py','tests/test_cuda_layout.py','tests/test_acceleration.py','tests/test_ui_live.py',
                       'tests/test_comfy_integration.py','tests/test_distribution.py']
        linux = prefix+'gnmstudio/cuda/linux_x86_64/'
        linux_files = {linux+k for k in ('gnm_cuda.so','gnm_tensor.so','runtime.json','tensor_runtime.json')}
        if {n for n in names if n.startswith(linux) or n.endswith('.so')} != (set() if top=='GNM-Studio' else linux_files):
            raise ValueError('Missing or unexpected Linux shared libraries or metadata')
        if top=='ComfyUI_GNM':
            if any(name.startswith((prefix+'desktop/',prefix+'runtime/', prefix+'gnmstudio/body')) for name in names):
                raise ValueError('Unexpected Studio-only content in native plugin')
        if top!='GNM-Studio':
            if any(PurePosixPath(n).suffix.casefold() in {'.onnx','.tflite','.safetensors','.pt','.pth','.ckpt','.gguf','.bin','.exe','.pyd'}
                   or n.casefold().startswith(prefix.casefold()+'runtime/')
                   or PurePosixPath(n).name.casefold() in {'gnm_head.npz','gnm_body.npz','gnm_openxr_head.npz','python3.dll','python312.dll'}
                   for n in names):
                raise ValueError('Unexpected weight or Python runtime outside desktop offline archive')
            required += ['pyproject.toml', 'examples/Workflow-Media/练习说明.txt',
                         'examples/Workflow-Media/素材/LICENSE.txt', 'examples/Workflow-Media/素材/CREDITS.txt']
            required += ['examples/Workflow-Media/素材/'+f for f in ('portrait.png','performance.mp4','dual.mp4','audio-test.mp4')]
            if top=='GNM':
                required += ['.comfyignore','.github/workflows/publish_action.yml','docs/gnm.png','docs/gnm-studio.png']
            if len([f for f in names if f.startswith(prefix+'example_workflows/') and f.endswith('.json')]) != 8:
                raise ValueError('Missing top-level example workflows')
            node='ComfyUI_GNM/' if top=='GNM' else ''
            required+=[node+n for n in ('__init__.py','cache.py','nodes.py','extras/05_LongVideo.json','extras/06_RepairShot.json',
                       'extras/07_Animation.json','extras/08_ResumeTake.json',
                       'example_workflows/01_Portrait.json','example_workflows/02_Performance.json',
                       'example_workflows/03_Mesh.json','example_workflows/04_OpenXR.json')]
        missing={prefix+file for file in required}-set(names)
        if missing: raise ValueError(sorted(missing))
        if top in ('GNM-Studio', 'GNM'):
            batch = prefix + 'setup-studio.cmd'
            if batch not in names or z.getinfo(batch).file_size > 65536:
                raise ValueError('Missing or oversized setup-studio.cmd')
            script = z.read(batch)
            if b'\r\n' not in script or b'\n' in script.replace(b'\r\n', b''):
                raise ValueError('setup-studio.cmd requires Windows CRLF line endings')
        if len(set(n.casefold() for n in names))!=len(names):raise ValueError('Duplicate path')
        for n in names:
            p=PurePosixPath(n)
            parts=set(a.casefold() for a in p.parts)
            if (not n.startswith(prefix) or ':' in n or '\\' in n or p.as_posix()!=n
                or '..' in parts or REJECT & parts or p.suffix.casefold() in BLOCK
                or any(q.rstrip(' .')!=q for q in p.parts)
                or p.parts[1] in {'work','release'}):
                raise ValueError('Unexpected file '+n)
            if p.parts[1]=='data' and not n.startswith(prefix+'data/projects/First-Take/'):
                raise ValueError('Unexpected project '+n)
            if ((z.getinfo(n).external_attr>>16)&0o170000)==0o120000:
                raise ValueError('Symlink '+n)
        cuda=json.loads(z.read(prefix+'gnmstudio/cuda/runtime.json'))
        if cuda.get('abi')!=4:
            raise ValueError('CUDA runtime ABI mismatch')
        tensor=json.loads(z.read(prefix+'gnmstudio/cuda/tensor_runtime.json'))
        if (tensor.get('abi')!=2 or tensor.get('fp32_graph_abi')!=1 or tensor.get('fp32_abi')!=cuda['abi'] or
                tensor.get('target')!='sm_120' or tensor.get('fp32_sha256')!=cuda['sha256']):
            raise ValueError('Tensor Core and FP32 libraries do not match')
        hashes={prefix+'gnmstudio/cuda/'+name:sha for name,sha in (
            ('gnm_cuda.dll',cuda['sha256']),('gnm_tensor.dll',tensor['sha256']),
            ('exact_ops.cuh',tensor['fp32_graph_sha256']),
            ('kernels.cu',tensor['base_source_sha256']),('tensor_kernels.cu',tensor['source_sha256']))}
        if top!='GNM-Studio':
            owner=json.loads(z.read(linux+'runtime.json'))
            extra=json.loads(z.read(linux+'tensor_runtime.json'))
            if (owner.get('abi')!=4 or owner.get('source_sha256')!=tensor['base_source_sha256']
                    or owner.get('cuda')!='12.8' or extra.get('cuda')!='12.8'
                    or owner.get('targets')!=['sm_75','sm_80','sm_86','sm_89','sm_90','sm_100','sm_120','compute_80']
                    or extra.get('fp32_sha256')!=owner.get('sha256')
                    or any(extra.get(k)!=tensor[k] for k in ('abi','fp32_graph_abi','fp32_abi','target',
                                                            'source_sha256','base_source_sha256','fp32_graph_sha256'))):
                raise ValueError('Linux CUDA source or ABI mismatch')
            for so, metadata in (('gnm_cuda.so',owner),('gnm_tensor.so',extra)):
                header=z.read(linux+so)[:20]
                if not header.startswith(b'\x7fELF\x02\x01') or header[16:20]!=b'\x03\x00\x3e\x00':
                    raise ValueError('Linux CUDA library is not ELF64 x86-64')
                hashes[linux+so]=metadata['sha256']
        if top!='ComfyUI_GNM':
            abc=json.loads(z.read(prefix+'desktop/alembic/runtime.json'))
            if abc.get('abi')!=1: raise ValueError('Alembic ABI mismatch')
            hashes.update({
                prefix+'desktop/alembic/gnm_alembic.dll':abc['sha256'],
                prefix+'desktop/examples/Body-Zoom.mp4':
                    '59c0114886eea76c777a2fec4da0628e9803a2181219ba2877700492a3871c27',
                prefix+'desktop/examples/Body-Occlusion.mp4':
                    '9a151d5baf6f53fd9d9ff362a289575ec8321cadb9281fd51ffea00cbc2b8858',
                prefix+'desktop/examples/Body-Motion.mp4':'33bb099c8d35399afa59e6fd08e50772a33e3e5e22440adaa204f9a6e6c4d093',
            })
        if top=='GNM-Studio':
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
            import gnm_update as up
            raw=z.read(prefix+up.INDEX)
            info=up.validate_index(up._parse(raw))
            expected={prefix+n:h for n,h in info["files"].items()}
            if any(n in hashes and hashes[n]!=h for n,h in expected.items()):
                raise ValueError('Update and native library manifests disagree')
            hashes.update(expected)
            actual=set(names)-{prefix+up.INDEX}-set(prefix+n for n in up.SAMPLES)
            if offline:
                actual={n for n in actual if not n.startswith((prefix+'bin/',prefix+'runtime/',prefix+'models/'))
                        and not n.endswith('.onnx')}
            if actual!=set(expected):
                raise ValueError('Update manifest does not cover all programs '+str(sorted(actual^set(expected))[:3]))
            if app:
                item=up.Release(info["version"],path.stat().st_size,digest(path))
                up.inspect_archive(path,item,{**info,"version":"0.0.0"})
        if offline:
            hashes.update({
                prefix+'models/opencv/yunet/face_detection_yunet_2023mar.onnx':
                    '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
                prefix+'models/opencv/body_assets/person_detection_mediapipe_2023mar.onnx':
                    '47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f',
                prefix+'models/opencv/body_assets/pose_estimation_mediapipe_2023mar.onnx':
                    '9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f',
            })
        models=[n for n in names if n.startswith(prefix+'models/')]
        if offline:
            hashes.update(render_hashes(z,names,prefix,full))
            manifest=json.loads(z.read(prefix+'gnmstudio/assets.json'))
            for group,folder in [('head','shape'),('small','glr/edge_xxs'),('large','glr/vit_large'),
                                 ('gmr','gmr/vit_large'),('mapper','openxr/mapper')]:
                for file,expected in manifest[group]['checks'].items():
                    hashes[prefix+'models/v4_0/'+folder+'/'+file]=expected
            if len(models)!=14 or not set(models)<=hashes.keys():raise ValueError('Model set incomplete')
        elif models: raise ValueError('Models found outside desktop archive')
        if offline and {n for n in names if n.casefold().endswith('.onnx')}!={n for n in hashes if n.endswith('.onnx')}:
            raise ValueError('Unexpected auxiliary model')
        missing=set(hashes)-set(names)
        if missing: raise ValueError('Missing hashed components '+repr(sorted(missing)))
        if output is not None:
            output=output.resolve()
            output.mkdir(exist_ok=True,parents=True)
            root=output/top
            if root.exists():raise FileExistsError(root)
            if shutil.disk_usage(output).free<sum(i.file_size for i in z.infolist())+64*2**20:
                raise OSError('Insufficient disk space')
            root.mkdir()
        total=0
        for n in names:
            h=hashlib.sha256()
            target=None
            if output is not None:
                file=output/n
                file.parent.mkdir(parents=True,exist_ok=True)
                if not file.resolve().is_relative_to(root):raise ValueError(n)
                target=file.open('xb')
            try:
                with z.open(n) as member:
                    while chunk:=member.read(2**20):
                        total+=len(chunk)
                        h.update(chunk)
                        if target:target.write(chunk)
            finally:
                if target:target.close()
            if n in hashes and h.hexdigest()!=hashes[n]:raise ValueError('SHA-256 mismatch '+n)
            if target and digest(file)!=h.hexdigest():raise ValueError('After extraction '+n)
        return dict(file=path.name,sha256=digest(path),bytes=path.stat().st_size,files=len(names),
                    unpacked_bytes=total,model_files=len(models),crc='pass',
                    extracted_sha256='pass' if output is not None else 'not run')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path,nargs='+')
    parser.add_argument('--extract',type=Path)
    parser.add_argument('--full',action='store_true',help='Require complete desktop guide, movie and pinned renderer')
    opts=parser.parse_args()
    print(json.dumps([verify(path,opts.extract,full=opts.full) for path in opts.archive],indent=2))
