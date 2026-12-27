"""Build verified ZIP64 archives without including local settings or private projects."""
from pathlib import Path
import argparse, hashlib, sys, os, shutil, tempfile, zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gnmstudio import assets, aux_assets
from gnmstudio._files import file_digest
OUT=ROOT/'release'
APP=OUT/'GNM-Studio'
NODE=OUT/'ComfyUI_GNM'
DOCS=('README.md','中文使用说明.md','NOTICE.md','check.py','requirements.txt','requirements-fit.txt','requirements-lock.txt',
      'COPYING-FFmpeg.txt','gnm_update.py','setup_studio.py','setup-studio.cmd')
DEMO=('scene.json','source.mp4','card.npz','take.npz','original.npz','role.npz','portrait.jpg','CREDITS.txt')
REGISTRY=('pyproject.toml','.comfyignore','.github/workflows/publish_action.yml','docs/gnm.png','docs/gnm-studio.png')
PRACTICE=('练习说明.txt','素材/portrait.png','素材/audio-test.mp4','素材/performance.mp4',
          '素材/dual.mp4','素材/LICENSE.txt','素材/CREDITS.txt')
LINUX_CUDA={'gnm_cuda.so','gnm_tensor.so','runtime.json','tensor_runtime.json'}
EXT={'.md','.py','.cs','.txt','.json','.npy','.npz','.dll','.onnx','.cu','.cuh','.cpp','.ico'}
IGNORE={'__pycache__','.git','.venv','.pytest_cache','.idea','.vscode','.codex','.aws','.agents'}
BANNED={'roadmap.md','studio.json','diagnostics.txt','.env','direct_url.json','sitecustomize.py','usercustomize.py'}
def tree(folder,runtime=False):
    if not folder.is_dir(): raise FileNotFoundError(folder)
    for p in sorted(folder.rglob('*')):
        if not p.is_file() or set(p.parts)&IGNORE or p.name.lower() in BANNED: continue
        if p.suffix.lower() in {'.log','.pyc','.pyo','.part','.nbc','.nbi','.tmp','.whl','.dmp','.pem','.key'}: continue
        if not runtime and p.parent.name=='linux_x86_64':
            if p.parent.parent.name!='cuda' or p.name not in LINUX_CUDA:
                raise ValueError('Unexpected Linux CUDA file '+str(p))
            yield p
            continue
        if not runtime and folder.name=='desktop' and p.is_relative_to(folder/'examples'):
            if p.relative_to(folder).as_posix() in {'examples/Body-Atlas.png','examples/Body-Pose.json','examples/Body-Motion.mp4',
                                                     'examples/Body-Occlusion.mp4','examples/Body-Zoom.mp4'}:
                yield p
            continue
        if folder.name=='ComfyUI_GNM':
            practice=folder/'examples/Workflow-Media'
            if p.is_relative_to(practice):
                if p.relative_to(practice).as_posix() in PRACTICE: yield p
                continue
            if p==folder/'pyproject.toml':
                yield p
                continue
        if runtime or p.name=='LICENSE' or p.suffix in EXT: yield p
WEIGHTS={'.onnx','.tflite','.safetensors','.pt','.pth','.ckpt','.gguf','.bin'}
def source():
    yield from (ROOT/f for f in (*DOCS,'.gitignore','__init__.py',*REGISTRY))
    yield from (ROOT/'examples/Workflow-Media'/name for name in PRACTICE)
    flows=sorted((ROOT/'example_workflows').glob('*.json'))
    if len(flows)!=8: raise ValueError('Expected eight root workflows')
    for p in flows:
        original=ROOT/'ComfyUI_GNM'/('example_workflows' if p.name[:2]<='04' else 'extras')/p.name
        if original.read_bytes()!=p.read_bytes(): raise ValueError('Stale workflow '+p.name)
        yield p
    for d in ('gnmstudio','ComfyUI_GNM','desktop','tools','tests'):
        for p in tree(ROOT/d):
            if p.suffix.casefold() not in WEIGHTS: yield p
    yield from (ROOT/'examples/First-Take'/name for name in DEMO)
def desktop():
    yield from (APP/f for f in (*DOCS,'GNM-Studio.exe','bin/ffmpeg.exe','gnm-release.json'))
    guide=('中文使用说明.html','GNM-Demo.mp4')
    if any((APP/f).is_file() for f in guide):
        yield from (APP/f for f in guide)
    for d in ('gnmstudio','desktop'):
        for path in tree(APP/d):
            if path.suffix.casefold() not in WEIGHTS: yield path
    yield from tree(APP/'runtime',True)
    for key,rel in assets.REL.items():
        for name,sha in assets.files_for(key).items():
            model=APP/'models'/'v4_0'/rel/name
            if assets.digest(assets.signature(model))!=sha: raise ValueError('Model mismatch '+str(model))
            yield model
    for key, spec in aux_assets.WEIGHTS.items():
        model = APP/'models'/aux_assets.relative(key)
        if assets.digest(assets.signature(model))!=spec.sha256:
            raise ValueError('Auxiliary model mismatch '+str(model))
        yield model
    demo=APP/'data/projects/First-Take'
    for name in DEMO:
        path=demo/name
        if assets.digest(assets.signature(path))!=assets.digest(assets.signature(ROOT/'examples/First-Take'/name)):
            raise ValueError('Example changed since build: '+str(path))
        yield path
def build(name,base,top,items):
    dest=OUT/name
    if dest.exists(): raise FileExistsError('Use a new release directory. Already exists: '+str(dest))
    entries={}
    for p in items:
        if not p.is_file() or not p.resolve().is_relative_to(base.resolve()) or p.is_symlink(): raise ValueError(p)
        rel=p.relative_to(base)
        if '..' in rel.parts or set(map(str.lower,rel.parts)) & BANNED or rel.parts[0] in ('work','release'): raise ValueError(p)
        if top!='GNM-Studio' and (p.suffix.casefold() in WEIGHTS|{'.exe','.pyd'} or
                rel.parts[0].casefold() in {'runtime','models'} or p.name.casefold() in
                {'gnm_head.npz','gnm_body.npz','gnm_openxr_head.npz','python312.dll','python3.dll'}):
            raise ValueError('Unexpected weight or runtime '+str(rel))
        key=top+'/'+rel.as_posix()
        if key in entries: raise ValueError('Duplicate '+key)
        entries[key]=p
    if len({n.casefold() for n in entries})!=len(entries): raise ValueError('Case collision in '+name)
    if len(entries)<10: raise ValueError('Incomplete build '+name)
    linux = {top+'/gnmstudio/cuda/linux_x86_64/'+f for f in LINUX_CUDA}
    if {k for k in entries if '/cuda/linux_x86_64/' in k} != (set() if top=='GNM-Studio' else linux):
        raise ValueError('Missing or unexpected Linux CUDA payload in '+name)
    for rel in ('gnmstudio/cuda/_native.py','gnmstudio/_compat.py','gnmstudio/_files.py',
                'gnmstudio/cuda/gnm_cuda.dll','gnmstudio/cuda/runtime.json','gnmstudio/api.py',
                'gnmstudio/cuda/gnm_tensor.dll','gnmstudio/cuda/tensor_runtime.json','gnmstudio/cuda/tensor.py',
                'gnmstudio/cuda/tensor_kernels.cu','gnmstudio/cuda/kernels.cu','gnmstudio/cuda/exact_ops.cuh',
                'gnmstudio/cuda/landmarks.py','gnmstudio/render_queue.py','gnmstudio/live_profile.py',
                'gnmstudio/repair.py','gnmstudio/fit_video.py','gnmstudio/mirror_vertices.npy','gnmstudio/mirror_v4.npy',
                'gnmstudio/assets.json','gnmstudio/_google/LICENSE','gnmstudio/yunet/LICENSE'):
        if top+'/'+rel not in entries: raise ValueError('Missing '+rel)
    minimum=sum(p.stat().st_size for p in entries.values())+32*2**20
    if shutil.disk_usage(OUT).free<minimum:
        raise OSError(f'{OUT} 可用空间不足，建议留出 {minimum/2**30:.1f} GiB')
    print('Building',name,len(entries),'files',flush=True)
    fd,tmp=tempfile.mkstemp(dir=OUT,suffix='.part')
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for i,(key,p) in enumerate(entries.items()):
                if p.stat().st_size>256*2**20 or (i>0 and i%1000==0):
                    print('Writing',i+1,'/',len(entries),key,flush=True)
                typ=zipfile.ZIP_STORED if p.suffix in {'.mp4','.tflite','.npz','.jpg'} else zipfile.ZIP_DEFLATED
                z.write(p,key,compress_type=typ)
        with zipfile.ZipFile(tmp) as z:
            if set(z.namelist())!=set(entries) or z.testzip() is not None: raise ValueError('ZIP verification failed '+name)
        with open(tmp,'rb') as f: sha=file_digest(f,'sha256').hexdigest()
        os.rename(tmp,dest)
        print('Verified',name,dest.stat().st_size,sha,flush=True)
    finally:
        Path(tmp).unlink(missing_ok=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',choices=['source','plugin','desktop'])
    parser.add_argument('--build-dir',type=Path,default=OUT)
    parser.add_argument('--output',type=Path,default=OUT)
    opt=parser.parse_args()
    APP=opt.build_dir.resolve()/'GNM-Studio'
    NODE=opt.build_dir.resolve()/'ComfyUI_GNM'
    OUT=opt.output.resolve()
    OUT.mkdir(exist_ok=True,parents=True)
    if opt.only in (None,'plugin'):
        if (not (NODE/'gnmstudio/api.py').exists() or len(list((NODE/'example_workflows').glob('*.json')))!=8
                or not all((NODE/'extras'/f).is_file() for f in ('05_LongVideo.json','06_RepairShot.json',
                                                                   '07_Animation.json','08_ResumeTake.json'))):
            raise FileNotFoundError('Run tools/portable.py first')
        build('ComfyUI_GNM.zip',NODE,'ComfyUI_GNM',tree(NODE))
    if opt.only in (None,'source'): build('GNM-Studio-Source.zip',ROOT,'GNM',source())
    if opt.only in (None,'desktop'): build('GNM-Studio-Windows-x64.zip',APP,'GNM-Studio',desktop())
