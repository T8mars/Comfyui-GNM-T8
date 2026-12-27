"""Local-only discovery. Downloads are a separate explicit operation."""
from pathlib import Path
from functools import lru_cache
import hashlib, json, os, shutil, tempfile, urllib.request
from contextlib import contextmanager
from contextvars import ContextVar

from . import aux_assets

_digest_check = ContextVar('gnm_digest_check', default=None)


@contextmanager
def verify_interrupt(check):
    """Let a host cancel long checks without changing other sessions or threads."""
    token = _digest_check.set(check)
    try:
        yield
    finally:
        _digest_check.reset(token)

MANIFEST=json.loads(Path(__file__).with_name("assets.json").read_text("utf8"))
REL=dict(head='shape',body='shape',openxr='shape',small='glr/edge_xxs',
         large='glr/vit_large',gmr='gmr/vit_large',mapper='openxr/mapper')
NPZ=dict(head='gnm_head.npz',body='gnm_body.npz',openxr='gnm_openxr_head.npz')
PACKS={'basic':('head','small','gmr','mapper'),'all':tuple(REL),'predict':('gmr',),'shape':('head',)}
LABELS=dict(head='头部网格',body='身体模型',openxr='OpenXR 头部',small='小 GLR',large='大 GLR',gmr='GMR 三维预测',mapper='表情映射')
LABELS.update({key: spec.label for key, spec in aux_assets.WEIGHTS.items()})


def download_keys(pack):
    """Translate an explicit download selection without changing runtime dependency groups."""
    if pack == 'body_capture':
        return aux_assets.BODY
    if pack == 'body':
        return ('body', *aux_assets.BODY)
    if pack == 'basic':
        return (*PACKS['basic'], 'yunet')
    if pack == 'all':
        if aux_assets.desktop_available():
            return (*PACKS['all'], 'yunet', *aux_assets.BODY)
        return (*(k for k in PACKS['all'] if k != 'body'), 'yunet')
    if pack not in LABELS and pack not in PACKS:
        raise ValueError('未知模型 '+str(pack))
    return PACKS.get(pack, (pack,))


def model_url(key, name, source='mirror'):
    """Use only known relative paths. Digests never come from the download server."""
    if source not in ('mirror', 'upstream'):
        raise ValueError('未知下载来源，请选择 mirror 或 upstream')
    if key not in LABELS or name not in files_for(key):
        raise ValueError('未知模型文件')
    if key in aux_assets.WEIGHTS:
        if source == 'upstream':
            return aux_assets.WEIGHTS[key].upstream + name
        return aux_assets.MIRROR + aux_assets.relative(key).as_posix()
    if source == 'upstream':
        return MANIFEST['head' if key in NPZ else key]['url'] + name
    return aux_assets.MIRROR + 'v4_0/' + REL[key] + '/' + name


def roots_of(roots):
    if isinstance(roots,(str,os.PathLike)): roots=[roots]
    result=tuple(dict.fromkeys(Path(p).expanduser().resolve() for p in roots if p))
    if not result: raise ValueError('请选择有效的 GNM 模型目录')
    return result

def files_for(key):
    if key in aux_assets.WEIGHTS:
        spec=aux_assets.WEIGHTS[key]
        return {spec.name: spec.sha256}
    if key in NPZ: return {NPZ[key]:MANIFEST['head']['checks'][NPZ[key]]}
    return MANIFEST[key]['checks']

def candidates(root, key):
    m=MANIFEST['head' if key in NPZ else key]
    origin=m['url'].split('/v4_0/')[-1]
    repo=m['url'].split('/')[4]
    # Also accept a selected shape folder and an explicitly selected model
    # directory. Both GMR and large GLR have a folder named vit_large.
    if key in NPZ and root.name=='shape':
        yield root
    elif key not in NPZ and root.name in (Path(origin).name,Path(REL[key]).name):
        if root.name!='vit_large' or root.parent.name==Path(REL[key]).parent.name:
            yield root
        elif root.parent.name not in ('gmr','glr') and (root/'metadata.json').is_file():
            if digest(signature(root/'metadata.json'))==files_for(key)['metadata.json']:
                yield root
    for parent in (root,root/repo,root/'google'/repo):
        for base in (parent/'v4_0',parent):
            yield base/REL[key]
            yield base/origin
    for cache in (root,root/'hub',root/('models--google--'+repo)):
        snaps=cache/'snapshots' if cache.name=='models--google--'+repo else cache/('models--google--'+repo)/'snapshots'
        if snaps.is_dir():
            for d in sorted(snaps.iterdir(),reverse=True):
                yield d/'v4_0'/origin
    for local in aux_assets.mirror_copies(root):
        yield local/'v4_0'/REL[key]

@lru_cache(maxsize=1)
def _windows_clock():
    """Get the NT file change clock, distinct from Python's Windows birth time."""
    import ctypes as ct
    import time
    from ctypes import wintypes as wt

    class BasicInfo(ct.Structure):
        _fields_ = [(name, ct.c_int64) for name in ('created', 'accessed', 'written', 'changed')]
        _fields_.append(('attributes', wt.DWORD))

    kernel = ct.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.DWORD, wt.HANDLE]
    create.restype = wt.HANDLE
    read = kernel.GetFileInformationByHandleEx
    read.argtypes = [wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD]
    read.restype = wt.BOOL
    # Use the same coarse Windows tick as NTFS, not the precise timer used
    # by time.time_ns(). Two writes can receive an identical ChangeTime.
    now = kernel.GetSystemTimeAsFileTime
    now.argtypes = [ct.POINTER(ct.c_uint64)]
    now.restype = None
    close = kernel.CloseHandle
    close.argtypes = [wt.HANDLE]
    close.restype = wt.BOOL
    invalid = wt.HANDLE(-1).value

    def query(path):
        # FILE_READ_ATTRIBUTES, share read/write/delete, OPEN_EXISTING.
        handle = create(os.fsdecode(path), 0x80, 7, None, 3, 0, None)
        if handle == invalid:
            return None
        try:
            info = BasicInfo()
            tick = ct.c_uint64()
            # Never cache a new revision while another close can still share
            # its timestamp. Existing files take the first pass, with no wait.
            for attempt in range(24):
                if not read(handle, 0, ct.byref(info), ct.sizeof(info)) or info.changed <= 0:
                    return None
                now(ct.byref(tick))
                if info.changed != tick.value:
                    return (info.changed - 116444736000000000) * 100
                if check := _digest_check.get():
                    check()
                if attempt < 23:
                    time.sleep(.001)
            # An active writer or a stalled clock needs the content fallback.
            return None
        finally:
            close(handle)
    return query


def file_revision(path, stat=None):
    """An opaque revision for a regular file, also detecting restored mtimes.

    A filesystem without an independent change clock must not silently reuse
    a verified model. Fall back to an uncached content read or propagate I/O
    errors. The result is for equality checks, not a wall clock for display.
    """
    if os.name != 'nt':
        return (os.stat(path) if stat is None else stat).st_ctime_ns
    try:
        stamp = _windows_clock()(path)
    except InterruptedError:
        raise
    except (ImportError, AttributeError, OSError):
        stamp = None
    if stamp is not None:
        return stamp
    return -1 - int(_digest_file(path), 16)


def signature(p):
    stat=p.stat()
    return (str(p),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino,file_revision(p,stat))

@lru_cache(maxsize=256)
def digest(sig):
    return _digest_file(sig[0])


def _digest_file(path):
    check = _digest_check.get()
    with open(path,'rb') as f:
        if check is None and hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        if check is not None:
            check()
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4194304), b''):
            h.update(block)
            if check is not None:
                check()
        return h.hexdigest()

def _folders(roots,key):
    if key in aux_assets.WEIGHTS:
        for path in aux_assets.candidates(roots,key):
            yield path.parent
        return
    seen=set()
    for root in roots:
        for folder in candidates(root,key):
            if folder in seen:
                continue
            seen.add(folder)
            yield folder

def _find(roots,key):
    """Prefer a complete copy in model-path order over a partial download."""
    files=files_for(key)
    partial=None
    for folder in _folders(roots,key):
        present=[(folder/name).is_file() for name in files]
        if all(present):
            return folder
        if partial is None and any(present):
            partial=folder
    return partial

def resolve(roots,key,verify=True):
    roots=roots_of(roots)
    if key in aux_assets.WEIGHTS:
        return aux_assets.locate(roots,key,verify=verify)[0]
    files=files_for(key)
    folder=_find(roots,key)
    if folder is not None:
        paths=[folder/name for name in files]
        for p in paths:
            if not p.is_file(): raise FileNotFoundError(f'{LABELS[key]} 缺少 {p}')
            if verify and digest(signature(p))!=files[p.name]:
                raise ValueError(f'{LABELS[key]} 校验失败，检查版本或改用完整目录：{p}')
        return paths[0] if key in NPZ else folder
    expected=roots[0]/'v4_0'/REL[key]/next(iter(files))
    raise FileNotFoundError(f'{LABELS[key]} 未找到，建议位置 {expected}')

def auxiliary_revision(roots, key='yunet'):
    """Track configured and portable candidates once per new job, never for every frame."""
    result=[]
    for path in aux_assets.candidates(roots,key):
        try:
            if path.is_file():
                result.append(signature(path))
        except OSError:
            result.append((str(path),'unavailable'))
    return tuple(result)


def fingerprint(roots,scope='all'):
    roots=roots_of(roots)
    parts=[tuple(map(str,roots))]
    keys=PACKS.get(scope,(scope,))
    if scope == 'body_capture':
        keys=aux_assets.BODY
    if 'small' in keys or 'large' in keys:
        parts.append(auxiliary_revision(roots))
    for key in keys:
        if key in aux_assets.WEIGHTS:
            parts.append(auxiliary_revision(roots,key))
            continue
        try:
            p=resolve(roots,key,False)
            parts.extend(signature(p if key in NPZ else p/name) for name in files_for(key))
        except OSError as e: parts.append(str(e))
    return hashlib.sha256(repr(parts).encode()).hexdigest()

def report(roots,verify=False,*,include_body=True):
    # An explicit integrity check re-reads even files whose stat fields did not change.
    if verify:
        digest.cache_clear()
    lines=['GNM v4.0 · '+('SHA-256 核验' if verify else '目录检查（加载时校验 SHA-256）')]
    for k in REL:
        if k == 'body' and not include_body:
            continue
        try: lines.append(f'✓ {LABELS[k]}   {resolve(roots,k,verify)}')
        except (OSError,ValueError) as e: lines.append(('○ ' if k in ('large','body','openxr') else '× ')+str(e))
    lines.append('OpenCV 辅助组件')
    keys=('yunet', *aux_assets.BODY) if include_body and aux_assets.desktop_available() else ('yunet',)
    for k in keys:
        try:
            path=resolve(roots,k,verify)
            status='已核验' if verify else '已找到'
            lines.append(f'● {LABELS[k]} · {status} · {path.name}')
        except (OSError,ValueError) as e:
            lines.append(('× ' if k=='yunet' else '○ ')+str(e))
    return '\n'.join(lines)

@contextmanager
def _lock(folder):
    # Advisory lock is released by the OS if a download is interrupted.
    file=folder/'.gnm-download.lock'
    with file.open('a+b') as f:
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def download(roots,pack='basic',progress=None,*,source='mirror'):
    roots=roots_of(roots)
    if source not in ('mirror','upstream'):
        raise ValueError('未知下载来源，请选择 mirror 或 upstream')
    keys=download_keys(pack)
    def notify(done,msg):
        if progress: progress(done,len(keys)*100,msg)
    for i,k in enumerate(keys):
        notify(i*100,'校验 '+LABELS[k])
        try:
            resolve(roots,k)
            continue
        except FileNotFoundError: pass
        existing=_find(roots,k)
        if existing is not None and (not existing.is_relative_to(roots[0]) or
                'snapshots' in existing.parts or not existing.resolve().is_relative_to(roots[0])):
            raise FileNotFoundError(f'已有模型目录不完整，请在原目录补齐或选择其他目录：{existing}')
        if k in aux_assets.WEIGHTS:
            folder=roots[0]/aux_assets.relative(k).parent
        else:
            base=roots[0] if roots[0].name=='v4_0' else roots[0]/'v4_0'
            folder=existing or base/REL[k]
        if (not folder.resolve().is_relative_to(roots[0])
                or 'snapshots' in (s.casefold() for s in folder.resolve().parts)):
            raise ValueError('模型目标超出已选目录或是只读快照，请直接指定实际模型根目录')
        folder.mkdir(parents=True,exist_ok=True)
        with _lock(folder), tempfile.TemporaryDirectory(dir=folder,prefix='.gnm-') as stage:
            checks=files_for(k)
            for name,sha in checks.items():
                path=folder/name
                if path.exists() and digest(signature(path))!=sha:
                    raise ValueError(f'已有文件校验不匹配，请改用新目录：{path}')
            for j,(name,sha) in enumerate(checks.items()):
                path=folder/name
                if path.exists():
                    continue
                tmp=Path(stage)/name
                cached=next((d/name for d in _folders(roots,k)
                             if (d/name).is_file() and digest(signature(d/name))==sha),None)
                if cached is not None:
                    shutil.copyfile(cached,tmp)
                    if digest(signature(tmp))!=sha: raise ValueError('本地复制校验失败：'+name)
                    notify(i*100+int((j+1)*99/len(checks)),f'复用已校验的本地文件 · {name}')
                    continue
                url=model_url(k,name,source)
                with urllib.request.urlopen(url,timeout=30) as r,tmp.open("xb") as f:
                    total=int(r.headers.get("Content-Length",0))
                    for chunk in iter(lambda:r.read(2**20),b''):
                        if k in aux_assets.WEIGHTS and f.tell()+len(chunk)>aux_assets.WEIGHTS[k].size:
                            raise ValueError(f'下载校验失败：{name}')
                        f.write(chunk)
                        frac=min(1,f.tell()/total) if total else 0
                        notify(i*100+int((j+frac)*100/len(checks)),f'{LABELS[k]} · {name}  {f.tell()/2**20:.1f} MiB')
                if digest(signature(tmp))!=sha: raise ValueError(f'下载校验失败：{name}')
            notify((i+1)*100-1,'发布已校验文件 · '+LABELS[k])
            for tmp in Path(stage).iterdir():
                dest=folder/tmp.name
                if not dest.exists(): tmp.rename(dest)
            resolve(roots,k)
    notify(len(keys)*100,'下载并校验完成')
