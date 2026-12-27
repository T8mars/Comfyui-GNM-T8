"""Read-only local verification for both GNM delivery manifests. Python 3.10+."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import sys

PACKAGES = {'GNM-Studio-Windows-x64.zip', 'GNM-Studio-Source.zip', 'ComfyUI_GNM.zip'}
UPDATE = 'GNM-Studio-Windows-x64-App.zip'
EXPANDED = '验收记录/展开文件.sha256'
MAIN = 'SHA256SUMS.txt'


def _read_manifest(root, filename, expected=None):
    file = _local_file(root, filename)
    if file.stat().st_size > 16 * 1024 * 1024:
        raise ValueError('校验清单超出读取范围')
    raw = file.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected.lower():
        raise ValueError('清单摘要不符，请保留原目录并核对另一份交付副本。')
    rows = {}
    seen = set()
    for index, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        item = re.fullmatch(r'([0-9a-fA-F]{64})  (.+)', line)
        if not item:
            raise ValueError(f'{filename} 第 {index} 行格式有误')
        value, name = item.groups()
        if name.casefold() in seen:
            raise ValueError(f'{filename} 有重复条目')
        seen.add(name.casefold())
        rows[name] = value.lower()
    return rows


def _local_file(root, name):
    path = PurePosixPath(name)
    if (not path.parts or path.is_absolute() or path.as_posix() != name or
            '..' in path.parts or any(c in name for c in ':\\\x00') or
            any(p.rstrip('. ') != p or PureWindowsPath(p).is_reserved() for p in path.parts)):
        raise ValueError('清单包含无效相对路径')
    file = root
    for part in path.parts:
        file = file / part
        info = file.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f'请在原始解压目录核对，检测到链接 {name}')
    return file


def verify(root, archives_only=False, expected=None):
    root = root.resolve(strict=True)
    rows = _read_manifest(root, MAIN, expected)
    if not PACKAGES.issubset(rows):
        raise ValueError('主清单未列全基础发行包')
    packages = PACKAGES | ({UPDATE} if UPDATE in rows else set())
    if archives_only:
        rows = {name: rows[name] for name in sorted(packages)}
    else:
        if EXPANDED not in rows:
            raise ValueError('主清单缺少展开文件清单')
        expanded = _read_manifest(root, EXPANDED, rows.pop(EXPANDED))
        for folder in ('GNM-Studio/', 'ComfyUI_GNM/'):
            if not any(name.startswith(folder) for name in expanded):
                raise ValueError('缺少程序目录记录 '+folder)
        if (any(name.startswith(('GNM-Studio/', 'ComfyUI_GNM/')) for name in rows)
                or any(not name.startswith(('GNM-Studio/', 'ComfyUI_GNM/')) for name in expanded)):
            raise ValueError('两份清单的目录范围不符')
        rows.update(expanded)
    errors = 0
    count = len(rows)
    for i, (name, digest) in enumerate(rows.items(), 1):
        file = _local_file(root, name)
        if name in packages or i == count or i % 1000 == 0:
            print(f'正在核对 {i}/{count}  {name}', flush=True)
        try:
            with file.open('rb') as f:
                h = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(block)
                if h.hexdigest() == digest:
                    continue
            print('内容已变化  '+name)
        except OSError:
            print('缺失或无法读取  '+name)
        errors += 1
    if errors:
        raise ValueError(f'发现 {errors} 个异常文件，未修改任何文件。')
    print(f'核对通过，共 {count} 个文件'+('及展开文件清单。' if not archives_only else '。'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='按随附清单检查文件完整性，不改动目录。')
    parser.add_argument('root', type=Path, nargs='?', default=Path(__file__).resolve().parent)
    parser.add_argument('--archives-only', action='store_true', help='只核对清单中的发行 ZIP')
    parser.add_argument('--manifest-sha256', help='另行核对主清单的已知 SHA-256')
    args = parser.parse_args()
    try:
        verify(args.root, args.archives_only, args.manifest_sha256)
    except (OSError, ValueError) as err:
        print('核对未通过。', err, file=sys.stderr)
        sys.exit(1)
