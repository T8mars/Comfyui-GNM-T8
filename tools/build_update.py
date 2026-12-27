"""Build a weight-free Studio release asset and index a clean Windows staging tree.

Run portable.py --only desktop --example --launcher first in a new build
directory. Use the SAME staging tree (including its launcher) for the full
offline package. Never point this tool at an installed user copy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gnmstudio import __version__
from gnmstudio._files import is_junction
import gnm_update as up
from tools import package


def collect(app):
    """No recursive scan of the user's data, cache, library, or runtime."""
    items = {f: app / f for f in (*package.DOCS, "GNM-Studio.exe")}
    for name in ("中文使用说明.html", "GNM-Demo.mp4"):
        if (app / name).is_file():
            items[name] = app / name
    for folder in ("gnmstudio", "desktop"):
        for src in package.tree(ROOT / folder):
            if src.suffix.lower() in package.WEIGHTS or "linux_x86_64" in src.parts:
                continue
            rel = src.relative_to(ROOT).as_posix()
            items[rel] = app / rel
    hashes = {}
    for rel, path in sorted(items.items()):
        up.check_name(rel)
        if up._target(app, rel) != path or not path.is_file():
            raise ValueError("Missing program file " + rel)
        hashes[rel] = up.digest(path)
        if rel not in {"GNM-Studio.exe", "中文使用说明.html", "GNM-Demo.mp4"} and up.digest(ROOT / rel) != hashes[rel]:
            raise ValueError("Stale build file " + rel)
    # cmd.exe can lose characters after a UTF-8 code page switch in
    # LF-only scripts. Reject an invalid installer before creating the ZIP.
    batch = items["setup-studio.cmd"].read_bytes()
    if b"\r\n" not in batch or b"\n" in batch.replace(b"\r\n", b""):
        raise ValueError("setup-studio.cmd requires Windows CRLF line endings")
    native_terms = {
        "gnmstudio/cuda/EULA-NVIDIA.txt", "gnmstudio/dxc/LICENSE-LLVM.txt",
        "gnmstudio/dxc/LICENSE-MS.txt", "desktop/alembic/LICENSE-Alembic.txt",
        "desktop/alembic/LICENSE-Imath.md", "desktop/body_assets/LICENSE",
        "gnmstudio/_google/NOTICE.txt",
    }
    missing = (native_terms | up.NATIVE) - hashes.keys()
    if missing:
        raise ValueError("Missing library or notice " + repr(sorted(missing)))
    sample = {}
    for rel in sorted(up.SAMPLES):
        dest = up._target(app, rel)
        source = ROOT / "examples/First-Take" / dest.name
        if up.digest(dest) != up.digest(source):
            raise ValueError("Changed example " + rel)
        sample[rel] = dest
    return items, hashes, sample


def build(build_dir, output):
    app = build_dir.resolve() / "GNM-Studio"
    if not app.is_dir() or app.is_symlink() or is_junction(app) or (app / up.STATE).exists():
        raise ValueError("Use a fresh, isolated staging tree")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / up.ASSET
    if bundle.exists() or output.is_relative_to(app):
        raise ValueError("Choose a separate empty output directory")
    items, hashes, sample = collect(app)
    index = up.validate_index({"repository": up.REPOSITORY, "format": up.PROTOCOL, "python": "3.12-x64",
                               "version": __version__, "files": hashes})
    manifest = app / up.INDEX
    encoded = (json.dumps(index, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if manifest.exists():
        if up._target(app, up.INDEX).read_bytes() != encoded:
            raise ValueError("Refusing to overwrite a different release manifest")
    else:
        with manifest.open("xb") as fh:
            fh.write(encoded)
    package.OUT = output
    paths = {**items, **sample, up.INDEX: manifest}
    package.build(up.ASSET, app, up.TOP.rstrip("/"), [paths[k] for k in sorted(paths)])
    release = up.Release(__version__, bundle.stat().st_size, up.digest(bundle))
    verified = up.inspect_archive(bundle, release, {**index, "version": "0.0.0"})
    if verified != up.installed(app) or verified != index:
        raise ValueError("Release manifest mismatch")
    up._verify(app, hashlib.sha256(encoded).hexdigest(), verify_version=release.version)
    print(f"Verified {release.version} | {len(hashes)} program files | {len(sample)} install-only samples")
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    build(opts.build_dir, opts.output or opts.build_dir)
