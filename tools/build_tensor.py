"""Build the optional GMR FP32 graph and Tensor Core extension for ABI 4."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'gnmstudio/cuda'


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _compiler_env(work):
    env = dict(os.environ)
    env.update(TEMP=str(work), TMP=str(work), TMPDIR=str(work),
               VSCMD_SKIP_SENDTELEMETRY='1', VS_TELEMETRY_OPTIN='0',
               VS_TELEMETRY_OPTOUT='1', VCTOOLS_TELEMETRY_OPTOUT='1',
               DOTNET_CLI_TELEMETRY_OPTOUT='1')
    if not (shutil.which('cl') and env.get('INCLUDE') and env.get('LIB')):
        vs = Path(os.environ['ProgramFiles']) / 'Microsoft Visual Studio/2022'
        vc = next(vs.glob('*/VC/Auxiliary/Build/vcvars64.bat'), None)
        if vc is None:
            raise SystemExit('Run in the VS 2022 x64 Native Tools command prompt.')
        data = subprocess.check_output(f'call "{vc}" >nul && set', cwd=work, shell=True,
                                       env=env, creationflags=subprocess.CREATE_NO_WINDOW)
        for line in data.decode('mbcs', errors='replace').splitlines():
            name, sep, value = line.partition('=')
            if sep and name.upper() in ('PATH', 'INCLUDE', 'LIB', 'LIBPATH', 'VCTOOLSINSTALLDIR',
                                        'WINDOWSSDKDIR', 'VSINSTALLDIR', 'VSCMD_VER'):
                env[name.upper()] = value
    return env


def build(dest=SRC, *, work=None):
    if sys.platform == "linux":
        sys.path.insert(0, str(ROOT))
        from tools.build_linux_cuda import build as linux_build, DEFAULT
        return linux_build(DEFAULT if Path(dest).resolve() == SRC else dest, mode="tensor")
    compiler = shutil.which('nvcc')
    if os.name != 'nt' or not compiler:
        raise SystemExit('Requires Windows x64, MSVC and CUDA Toolkit 12.8.')
    owner = SRC / 'gnm_cuda.dll'
    base = json.loads((SRC / 'runtime.json').read_text('ascii'))
    if base.get('abi') != 4 or _digest(owner) != base.get('sha256'):
        raise SystemExit('The original verified CUDA ABI 4 DLL must be present.')
    dest = Path(dest).resolve()
    work = Path(work or ROOT / 'work/cuda-tensor-build').resolve()
    dest.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        scratch = Path(scratch)
        env = _compiler_env(scratch)
        src = SRC / 'tensor_kernels.cu'
        dll = scratch / 'gnm_tensor.dll'
        result = subprocess.run(
            [compiler, '-O3', '-std=c++17', '-shared', '--cudart', 'static',
             '-Xcompiler', '/MT', '--use-local-env', '-gencode', 'arch=compute_120,code=sm_120',
             '-o', str(dll), str(src)],
            cwd=scratch, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise SystemExit(result.stdout.decode('mbcs', errors='replace'))
        if _digest(owner) != base['sha256']:
            raise RuntimeError('The ABI 4 DLL changed while compiling the optional accelerator.')
        data = dict(abi=2, fp32_abi=4, target='sm_120', sha256=_digest(dll),
                    fp32_graph_abi=1, fp32_graph_sha256=_digest(SRC / 'exact_ops.cuh'),
                    fp32_sha256=base['sha256'], source_sha256=_digest(src),
                    base_source_sha256=_digest(SRC / 'kernels.cu'))
        # Publish only these two optional files. A stale or incomplete pair
        # automatically disables acceleration, preserving the existing FP32 path.
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            staged = Path(tmp) / dll.name
            shutil.copyfile(dll, staged)
            if _digest(staged) != data['sha256']:
                raise RuntimeError('Failed to stage the Tensor Core library.')
            metadata = staged.with_name('tensor_runtime.json')
            metadata.write_text(json.dumps(data, indent=2) + '\n', encoding='ascii')
            staged.replace(dest / staged.name)
            metadata.replace(dest / metadata.name)
        print('gnm_tensor.dll', data['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=SRC)
    parser.add_argument('--work', type=Path)
    options = parser.parse_args()
    build(options.output, work=options.work)
