"""Rebuild CUDA 12.8 FP32 kernels on Windows x64 or Linux x86_64."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import sys

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'gnmstudio/cuda'


def build():
    if sys.platform == "linux":
        sys.path.insert(0, str(ROOT))
        from tools.build_linux_cuda import build as linux_build
        return linux_build(mode="fp32")
    compiler=shutil.which('nvcc')
    if os.name!='nt' or not compiler:
        raise SystemExit('Rebuilding the optional CUDA library requires Windows and nvcc 12.8.')
    env=os.environ.copy()
    work=ROOT/'work'/'cuda-build'
    work.mkdir(exist_ok=True,parents=True)
    env.update(TEMP=str(work),TMP=str(work),VSCMD_SKIP_SENDTELEMETRY='1',
               VS_TELEMETRY_OPTIN='0',DOTNET_CLI_TELEMETRY_OPTOUT='1')
    if not shutil.which('cl'):
        vs=Path(os.environ['ProgramFiles'])/'Microsoft Visual Studio/2022'
        vc=next(vs.glob('*/VC/Auxiliary/Build/vcvars64.bat'),None)
        if not vc:
            raise SystemExit('Run from the x64 Native Tools command prompt.')
        # Query the compiler environment only. The syntax is fixed except for the VC path.
        result=subprocess.check_output(f'call "{vc}" >nul && set',shell=True,env=env)
        for line in result.decode('mbcs',errors='replace').splitlines():
            key,sep,value=line.partition('=')
            if key.upper() in ('PATH','INCLUDE','LIB','LIBPATH','VCTOOLSINSTALLDIR','WINDOWSSDKDIR') and sep:
                env[key.upper()]=value
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        dest=Path(scratch)/'gnm_cuda.dll'
        subprocess.run([compiler,'-O3','-std=c++17','-shared','--cudart','static','-Xcompiler','/MT',
                        '-gencode','arch=compute_120,code=sm_120','-gencode','arch=compute_80,code=compute_80',
                        '-o',str(dest),str(SRC/'kernels.cu')],cwd=scratch,env=env,check=True)
        digest=hashlib.sha256(dest.read_bytes()).hexdigest()
        dest.replace(SRC/dest.name)
        (SRC/'runtime.json').write_text(json.dumps({'sha256':digest,'abi':4},indent=2)+'\n','ascii')
        print('gnm_cuda.dll',digest)


if __name__=='__main__':
    build()
