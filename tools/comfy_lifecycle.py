"""Test install, upgrade and removal in one private ComfyUI source copy.

Only use trusted, unpacked distributions and a clean host checkout. Every
process, model configuration, workflow and output belongs to a new, isolated
test directory. This script never starts the supplied host in place.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile

TOOLS=Path(__file__).resolve().parent
sys.path.insert(0,str(TOOLS))
import comfy_queue as queue


def host_copy(run, source, models, sample):
    host=run/'host'
    host.mkdir()
    for directory in queue.HOST_DIRS:
        if (source/directory).is_dir():
            shutil.copytree(source/directory,host/directory,ignore=queue.IGNORE)
    for item in (*source.glob('*.py'),source/'requirements.txt',source/'LICENSE',
                 source/'alembic.ini',source/'default_workflow.json'):
        if item.is_file():shutil.copy2(item,host/item.name)
    for name in ('user','input','output','models/gnm','custom_nodes/GNMSamplerFixture'):
        (host/name).mkdir(parents=True)
    fixture=host/'custom_nodes/GNMSamplerFixture'
    unet=(TOOLS/'comfy_sampler_fixture.py').read_text('utf8')
    vae=(TOOLS/'comfy_lifecycle_vae.py').read_text('utf8')
    init=unet+'\n\n'+vae+"\nNODE_CLASS_MAPPINGS['GNMSmokeUNet']=GNMSmokeUNet\n"
    (fixture/'__init__.py').write_text(init,'utf8')
    (host/'extra_model_paths.yaml').write_text(json.dumps({'local_gnm':{'gnm':models.as_posix()}}),'utf8')
    from PIL import Image
    with Image.open(sample) as im:
        im.convert('RGB').save(host/'input/portrait.png')
    return host


def digest_pixels(path,size):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        rgb=np.array(im.convert('RGB'))
        if im.size!=size or np.ptp(rgb)==0:
            raise ValueError('Invalid output image')
    return sha256(rgb.tobytes()).hexdigest()


def sample(c,name):
    from safetensors.numpy import load_file
    import numpy as np
    def node(kind,**kw):return {'class_type':kind,'inputs':kw}
    prompt={
        '41':node('GNMSmokeUNet'),
        '42':node('EmptyLatentImage',width=128,height=160,batch_size=1),
        '44':node('KSampler',model=['41',0],positive=['41',1],negative=['41',1],latent_image=['42',0],
                  seed=17,steps=2,cfg=1.,sampler_name='euler',scheduler='normal',denoise=1.),
        '45':node('SaveLatent',samples=['44',0],filename_prefix='GNM/standard'),
        '46':node('AcceptanceSmokeVAE'),
        '47':node('VAEDecode',samples=['44',0],vae=['46',0]),
        '48':node('SaveImage',images=['47',0],filename_prefix='GNM/standard')
    }
    outputs,_=c.execute(name+'_sample',prompt)
    data=load_file(str(queue.output_file(c,outputs,45,'latents')))['latent_tensor']
    if data.shape!=(1,4,20,16) or not np.isfinite(data).all() or not np.ptp(data)>0:
        raise ValueError('Invalid sampler output')
    return dict(latent=sha256(data.tobytes()).hexdigest(),
                pixels=digest_pixels(queue.output_file(c,outputs,48),(128,160)))


def check(run,port,stage,plugin):
    import numpy as np
    import psutil
    host=run/'host'
    with (run/(stage+'-host.log')).open('xb') as log:
        p=subprocess.Popen([sys.executable,'-I','-B','-X','utf8','-u',str(TOOLS/'comfy_queue.py'),
                            '_host',str(run),str(port)],cwd=host,stdout=log,stderr=subprocess.STDOUT)
        try:
            client=queue.Queue(port,run,p)
            client.connect()
            client.audit_offline()
            available=client.request('/object_info')
            names=sorted(n for n in available if n.startswith('GNM') and n!='GNMSmokeUNet')
            is_active=plugin.is_dir()
            expected = (16 if (plugin/'extras/08_ResumeTake.json').is_file() else 13) if is_active else 0
            if len(names)!=expected:
                raise RuntimeError('Unexpected node registry '+str(names))
            row=dict(stage=stage,registered=len(names))
            if is_active:
                row['version']=queue.package_version(plugin)
                # Early extensions only declared their version in the bundled core.
                row['core_version']=queue.package_version(plugin/'gnmstudio')
                saved=run/'legacy.json'
                if not saved.exists():
                    saved.write_text(json.dumps(client.prompt(1),ensure_ascii=False),'utf8')
                workflow=json.loads(saved.read_text('utf8'))
                output,_=client.execute(stage+'_old_portrait',workflow)
                path=host/'output'/output['9']['text'][0]/'take.npz'
                queue.check_take(path,1)
                with np.load(path,allow_pickle=False) as f:
                    row['arrays']={k:sha256(f[k].tobytes()).hexdigest() for k in f.files if k!='manifest'}
                if len(row['arrays'])!=12:raise ValueError('Unexpected take arrays')
                row['control']=digest_pixels(queue.output_file(client,output,11),(384,480))
            row['ordinary']=sample(client,stage)
            row['offline']=json.loads((run/'offline.json').read_text('utf8'))
            return row
        finally:
            if p.poll() is None:
                children=psutil.Process(p.pid).children()
                for child in children:
                    cmd=child.cmdline()
                    if str(run) in cmd and '_host' in cmd:child.terminate()
                if not children:p.terminate()
                p.wait(timeout=45)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('host','previous','current','models','runs'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--sample',type=Path,default=TOOLS.parent/'examples/First-Take/portrait.jpg')
    args=parser.parse_args()
    if not sys.flags.isolated or not __debug__:
        parser.error('Use the isolated host interpreter with -I -B')
    if not (args.host/'main.py').is_file() or not (args.models/'v4_0').is_dir():
        parser.error('Use a clean ComfyUI checkout and a local model library')
    for pack in (args.previous,args.current):
        if not (pack/'gnmstudio/api.py').is_file():
            parser.error('Both packages must be standalone distributions')
    target=args.runs.resolve()
    if any(target.is_relative_to(p.resolve()) for p in [args.host,args.previous,args.current,args.models]):
        parser.error('Choose an independent output directory')
    target.mkdir(exist_ok=True,parents=True)
    run=Path(tempfile.mkdtemp(dir=target,prefix='compat-')).resolve()
    print('Private host',run,flush=True)
    queue.isolate(run)
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    host=host_copy(run,args.host.resolve(),args.models.resolve(),args.sample.resolve())
    plugin=host/'custom_nodes/ComfyUI_GNM'
    rows=[]
    for stage,pack in (('clean',None),('installed',args.previous),('upgraded',args.current),('removed',None)):
        if plugin.exists():
            archive=run/('saved-before-'+stage)
            if (plugin.resolve()!=run/'host/custom_nodes/ComfyUI_GNM' or
                plugin.is_symlink() or (getattr(plugin.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT) or archive.exists() or
                archive.resolve().parent!=run or run.parent!=target):
                raise ValueError('Unexpected temporary installation path')
            # Keep both test copies. No data or installed package is deleted.
            plugin.rename(archive)
        if pack:shutil.copytree(pack,plugin,ignore=queue.IGNORE)
        entry=check(run,queue.available_port(),stage,plugin)
        rows.append(entry)
        print(stage,entry['registered'],entry['ordinary']['pixels'][:12],flush=True)
    same=all(r['ordinary']==rows[0]['ordinary'] for r in rows)
    reused=all(rows[1][k]==rows[2][k] for k in ('arrays','control'))
    result=dict(python=sys.version.split()[0],torch=version('torch'),ordinary_equal=same,
                old_prompt_equal=reused,submissions=6,stages=rows)
    with (run/'verified.json').open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if not (same and reused):raise ValueError('Check the before and after comparisons')
    print('All four stages passed',flush=True)


if __name__=='__main__':
    main()
