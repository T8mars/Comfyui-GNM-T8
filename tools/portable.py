"""Build from a clean Python 3.12 venv on Windows. Intermediate files stay in work/."""
import argparse, sys, shutil, subprocess, os, filecmp
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'release/GNM-Studio'
rt=OUT/'runtime'
def skip(d,names):
    return [n for n in names if n.casefold() in {'__pycache__','.git','tests','test','.pytest_cache','idlelib','ensurepip','site-packages','venv','turtledemo','roadmap.md','studio.json','diagnostics.txt','.env','direct_url.json'} or n.endswith(('.pyc','.pyo','.log','.tmp','.part','.whl'))]
def copy(src,dst, *, ignore=skip):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if src.is_file():
        if not dst.exists() or not filecmp.cmp(src,dst,shallow=False):
            shutil.copy2(src,dst)
    else: shutil.copytree(src,dst,ignore=ignore,dirs_exist_ok=True,copy_function=shutil.copy2)
def runtime():
    if sys.prefix==sys.base_prefix or sys.version_info[:2]!=(3,12): raise SystemExit('Use the clean Python 3.12 virtual environment')
    py=Path(sys.base_prefix)
    for name in ['python.exe','pythonw.exe','python312.dll','python3.dll','vcruntime140.dll','vcruntime140_1.dll','LICENSE.txt','DLLs','Lib','tcl']:
        copy(py/name,rt/name)
    libs=Path(sys.prefix)/'Lib/site-packages'
    for d in libs.iterdir():
        if d.name.startswith(('pip-','pytest','_pytest','pluggy','iniconfig','__pycache__','pygments')) or d.name in ('pip','py.py') or d.suffix=='.whl': continue
        copy(d,rt/'Lib/site-packages'/d.name)
    (rt/'python312._pth').write_text("..\n.\nDLLs\nLib\nLib/site-packages\nimport site\n",encoding='ascii')
    copy(Path(shutil.which('ffmpeg')),OUT/'bin/ffmpeg.exe')
    launcher()
    print('Portable Python and launcher ready.',flush=True)

def launcher():
    OUT.mkdir(parents=True,exist_ok=True)
    compiler=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    subprocess.run([str(compiler),'/nologo','/target:winexe','/optimize+','/platform:x64','/codepage:65001',
                    '/reference:System.Windows.Forms.dll','/win32icon:'+str(ROOT/'desktop/gnm.ico'),
                    '/out:'+str(OUT/'GNM-Studio.exe'),str(ROOT/'tools/launcher.cs')],check=True)

def example():
    dest=OUT/'data/projects/First-Take'
    if dest.exists():
        raise FileExistsError('Build in a clean directory to protect existing projects: '+str(dest))
    for name in ('scene.json','source.mp4','card.npz','take.npz','original.npz','role.npz','portrait.jpg','CREDITS.txt'):
        copy(ROOT/'examples/First-Take'/name,dest/name)
def copy_models():
    sys.path.insert(0,str(ROOT))
    from gnmstudio import assets, aux_assets
    for key,folder in assets.REL.items():
        src=assets.resolve(assets.roots_of(ROOT/'models'), key, verify=True)
        for name in assets.files_for(key):
            copy(src if key in assets.NPZ else src/name,OUT/'models'/'v4_0'/folder/name)
    for key in aux_assets.WEIGHTS:
        src=assets.resolve(ROOT/'models', key, verify=True)
        copy(src, OUT/'models'/aux_assets.relative(key))

def skip_program_weights(folder,names):
    # Direct children of gnmstudio can be files, which bypass copytree(ignore=...).
    return skip(folder,names)+[f for f in names if f.casefold().endswith(
        ('.onnx','.tflite','.safetensors','.pt','.pth','.ckpt','.gguf','.bin'))
        or f.casefold() in {'gnm_head.npz','gnm_body.npz','gnm_openxr_head.npz'}]

def skip_windows(folder, names):
    # The Windows updater accepts only its own native files. Never put Linux
    # binaries or their manifests into an App or portable Studio update.
    return skip_program_weights(folder, names) + [n for n in names if n == "linux_x86_64" or n.endswith(".so")]


def sync_desktop():
    OUT.mkdir(parents=True,exist_ok=True)
    for f in ('desktop','gnmstudio','requirements.txt','requirements-fit.txt','README.md','中文使用说明.md','NOTICE.md','COPYING-FFmpeg.txt',
              'check.py','requirements-lock.txt','gnm_update.py','setup-studio.cmd','setup_studio.py'):
        if (ROOT/f).exists(): copy(ROOT/f,OUT/f,ignore=skip_windows)
    (OUT/'models').mkdir(exist_ok=True)

def sync_plugin():
    dest=OUT.parent/'ComfyUI_GNM'
    copy(ROOT/'ComfyUI_GNM',dest,ignore=skip_program_weights)
    # The host discovers only the top-level example_workflows directory.
    # Keep the original extras paths for existing guides and saved references.
    for flow in sorted((ROOT/'ComfyUI_GNM/extras').glob('*.json')):
        copy(flow,dest/'example_workflows'/flow.name)
    # Body motion and its helper models belong exclusively to Studio.
    core=ROOT/'gnmstudio'
    for item in core.iterdir():
        if item.name not in ('body.py','body_glb.py','body_ik.py','body_motion.py','body_recovery.py') and not skip_program_weights(core,[item.name]):
            copy(item,dest/'gnmstudio'/item.name,ignore=skip_program_weights)
    # Resolve our own module even under python -I, which omits the script directory.
    if str(ROOT) not in sys.path:
        sys.path.insert(0,str(ROOT))
    from tools.package import PRACTICE
    for filename in ('NOTICE.md', 'pyproject.toml'):
        copy(ROOT/filename,dest/filename)
    for filename in PRACTICE:
        rel=Path('examples/Workflow-Media')/filename
        copy(ROOT/rel,dest/rel)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runtime',action='store_true')
    parser.add_argument('--models',action='store_true')
    parser.add_argument('--render-runtime',type=Path,help='Private payload built by tools/prepare_render.py')
    parser.add_argument('--launcher',action='store_true')
    parser.add_argument('--example',action='store_true')
    parser.add_argument('--guide-dir',type=Path,help='include the reviewed local HTML guide and MP4')
    parser.add_argument('--only',choices=['desktop','plugin'],help='stage just one independent product')
    parser.add_argument('--output',type=Path,default=ROOT/'release')
    args=parser.parse_args()
    OUT=args.output.resolve()/'GNM-Studio'
    rt=OUT/'runtime'
    if OUT.parent==ROOT or any(OUT.parent.is_relative_to(ROOT/d) for d in ('desktop','ComfyUI_GNM','gnmstudio')):
        raise ValueError('Please select a separate build directory.')
    if args.only=='plugin' and any((args.runtime,args.models,args.example,args.launcher,args.guide_dir,args.render_runtime)):
        parser.error('Desktop packaging options cannot be used with --only plugin')
    # Preflight before touching the launcher, runtime or installed weights.
    if args.example and (OUT/'data/projects/First-Take').exists():
        raise FileExistsError('Choose a new build directory. There is already a sample project here.')
    if args.guide_dir:
        for name in ('中文使用说明.html','GNM-Demo.mp4'):
            src=args.guide_dir/name
            if not src.is_file() or src.is_symlink() or not src.stat().st_size:
                raise FileNotFoundError(src)
    if args.render_runtime:
        sys.path.insert(0,str(ROOT))
        from tools.prepare_render import verify
        verify(args.render_runtime)
        if (rt/'gnm_render').exists():
            raise FileExistsError('The renderer should be installed into a fresh staging area')
    if args.runtime: runtime()
    elif args.launcher: launcher()
    if args.render_runtime:
        shutil.copytree(args.render_runtime,rt/'gnm_render')
        verify(rt/'gnm_render')
    if args.models: copy_models()
    if args.example: example()
    if args.guide_dir:
        for name in ('中文使用说明.html','GNM-Demo.mp4'):
            copy(args.guide_dir/name,OUT/name)
    if args.only!='plugin':
        sync_desktop()
        print('Ready:',OUT)
    if args.only!='desktop':
        sync_plugin()
        print('Ready:',OUT.parent/'ComfyUI_GNM')
