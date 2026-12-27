"""Build the optional isolated Studio renderer from pinned local files.

No network, import hook, installer, registry or system path changes. Read
tools/README.md for the input layout. Each input must pass SHA-256 before
any archive is opened. See NOTICE.md for software and license locations.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile

LOCK = '1677b4a04b7fceaed96569c14538c58e7126d6d0f277f2b45e4de9c8e10a7f55'
LOCK_310 = '33df750b5d45c06c8b4becb8a3f4b3283e6b02a11e89664d3ba3827f7f1fb5fb'
WHEELS = {
    'mitsuba-3.10.0-cp310-abi3-win_amd64.whl': '3735c8891ac1a857c331d826c6144aeef584decef37459edc38a828a30d087ae',
    'drjit-1.6.0-cp310-abi3-win_amd64.whl': '30a35e5787c57228b1a8e6df0067faed975f5febe4bf962dff3cd5689e37b640',
    'nanobind_backend-1.0.0-cp312-cp312-win_amd64.whl': '9b1502e3f160358feff92f60a634e198c76754f50a60fdacd9a8b5dccbe5d9d0',
}
WHEELS_310 = {
    **{k: v for k, v in WHEELS.items() if '-abi3-' in k},
    'nanobind_backend-1.0.0-cp310-cp310-win_amd64.whl': 'e27e34cb764d0dbb07319e3e956be3e08392e55f1e778c823f2f3951246bfd4c',
}
RENDER_TARGETS = {'3.12': (WHEELS, LOCK), '3.10': (WHEELS_310, LOCK_310)}
LLVM = {
    'LLVM-C.dll':'1d3ba60274a0506cad8080d428250b763c92e51a12679ebc6bdfe51f9c022e56',
    'zlib.dll':'60c49bbb5ef31b5c46e159b1fffa4ce806d1ca0bbc51c065d22cb3987c6ca108',
    'zstd.dll':'fcc1dc71b7df5489e37a78abab9c31d763570d55e93c67f388058c41c0d7b8df',
    'LICENSE-LLVM-C.txt':'8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee',
    'LICENSE-zlib.txt':'e32ff4e00d9d94930537635291da39e7e612703334bf6fde8c7f1686fe8a45a2',
    'LICENSE-zstd.txt':'7055266497633c9025b777c78eb7235af13922117480ed5c674677adc381c9d8',
}
LICENSE = {'LICENSE-nanobind.txt':'f305091a4e57805870b217a28ea4b1f16610eece8457d2370f822a9696b75836'}
TOP = {'drjit','mitsuba','nanobind_backend','nanobind_backend.libs',
       'drjit-1.6.0.dist-info','mitsuba-3.10.0.dist-info','nanobind_backend-1.0.0.dist-info'}


def _stream_sha256(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest


def digest(path):
    with path.open('rb') as f:
        return _stream_sha256(f).hexdigest()


def files(root):
    return {p.relative_to(root).as_posix():digest(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p != root/'manifest.json'}


def verify(root, *, version='3.12'):
    packages, lock = RENDER_TARGETS[version]
    manifest = root/'manifest.json'
    if root.is_symlink() or not manifest.is_file() or any(p.is_symlink() for p in root.rglob('*')):
        raise ValueError('Expected a self-contained render directory')
    if digest(manifest) != lock:
        raise ValueError('Renderer manifest differs from the reviewed release')
    data = json.loads(manifest.read_text('utf8'))
    if (data['wheels'] != packages or data['files'] != files(root)
            or not (root/'mitsuba/cuda_ad_rgb.pyd').is_file()
            or not (root/'mitsuba/llvm_ad_rgb.pyd').is_file()
            or not (root/'drjit/_drjit_ext.pyd').is_file()):
        raise ValueError('Incomplete or modified renderer')
    for folder, hashes in ((root/'llvm', LLVM), (root, LICENSE)):
        for name, sha in hashes.items():
            if digest(folder/name) != sha:
                raise ValueError('Renderer file changed: '+name)
    return data


def build(wheels, llvm, out, *, version='3.12'):
    packages, _ = RENDER_TARGETS[version]
    if out.exists():
        raise FileExistsError('Please provide a new destination directory')
    for folder, checks in ((wheels, {**packages, **LICENSE}), (llvm, LLVM)):
        for name, sha in checks.items():
            p = folder/name
            if p.is_symlink() or digest(p) != sha:
                raise ValueError('Renderer input mismatch: '+name)
    out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        tmp = Path(scratch)/'payload'
        (tmp/'llvm').mkdir(parents=True)
        for name in LLVM:
            shutil.copyfile(llvm/name,tmp/'llvm'/name)
        for name in LICENSE:
            shutil.copyfile(wheels/name,tmp/name)
        for name in packages:
            with ZipFile(wheels/name) as wheel:
                for member in wheel.infolist():
                    p = PurePosixPath(member.filename)
                    if member.is_dir() or not p.parts or p.parts[0] not in TOP:
                        continue
                    if ('..' in p.parts or ':' in str(p) or '\\' in str(p)
                            or ((member.external_attr >> 16)&0o170000)==0o120000):
                        raise ValueError(member.filename)
                    if ('include' in p.parts or 'cmake' in p.parts or p.name in
                            {'RECORD', 'entry_points.txt'} or p.suffix in {'.lib','.pyi','.h','.exe'}):
                        continue
                    # Only CPU/CUDA RGB and the scalar support module are used.
                    if p.suffix=='.pyd' and p.parent.as_posix()=='mitsuba' and (
                            'spectral' in p.name or 'mono' in p.name):
                        continue
                    path = tmp/p
                    path.parent.mkdir(exist_ok=True,parents=True)
                    with wheel.open(member) as src, path.open('xb') as dst:
                        shutil.copyfileobj(src,dst)
        data = dict(schema=1,wheels=packages,files=files(tmp))
        (tmp/'manifest.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='ascii',newline='\n')
        verify(tmp, version=version)
        tmp.rename(out)
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('wheels',type=Path)
    ap.add_argument('llvm',type=Path)
    ap.add_argument('destination',type=Path)
    ap.add_argument('--python-version', choices=tuple(RENDER_TARGETS), default='3.12')
    args=ap.parse_args()
    result=build(args.wheels,args.llvm,args.destination,version=args.python_version)
    print('Verified',len(result['files']),'files',digest(args.destination/'manifest.json'))
