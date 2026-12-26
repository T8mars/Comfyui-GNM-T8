"""Verified OpenCV weights and an opt-in model installer. No network on import or discovery."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import NamedTuple


class Weight(NamedTuple):
    folder: str
    name: str
    size: int
    sha256: str
    label: str
    upstream: str


MIRROR = "https://huggingface.co/t8star/GNM-Comfy/resolve/main/"
_ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/"
WEIGHTS = {
    "yunet": Weight("yunet", "face_detection_yunet_2023mar.onnx", 232589,
                    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
                    "YuNet 多人选脸", "https://huggingface.co/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/"),
    "person": Weight("body_assets", "person_detection_mediapipe_2023mar.onnx", 11990159,
                     "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f",
                     "身体动作 · 人物检测", _ZOO + "person_detection_mediapipe/"),
    "pose": Weight("body_assets", "pose_estimation_mediapipe_2023mar.onnx", 5557238,
                   "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f",
                   "身体动作 · 姿态估计", _ZOO + "pose_estimation_mediapipe/"),
}
BODY = ("person", "pose")
CORE = Path(__file__).resolve().parent
DESKTOP = CORE.parent / "desktop"


def desktop_available():
    """The standalone node has no Body capture operator."""
    return (DESKTOP / "body_capture.py").is_file()


def mirror_copies(root):
    """Recognise a local mirror checkout or a pre-existing Hub cache. Never scan unrelated locations."""
    yield root / "GNM-Comfy"
    yield root / "t8star" / "GNM-Comfy"
    slug = "models--t8star--GNM-Comfy"
    for cache in (root, root / "hub"):
        snapshots = (cache if cache.name == slug else cache / slug) / "snapshots"
        if snapshots.is_dir():
            yield from sorted(snapshots.iterdir(), reverse=True)


def relative(key):
    spec = WEIGHTS[key]
    return Path("opencv") / spec.folder / spec.name


def _paths(root, key):
    spec = WEIGHTS[key]
    yield root / relative(key)
    yield root / spec.folder / spec.name
    yield root / spec.name
    # Also accept the top directory of an older portable installation.
    yield root / ("gnmstudio" if key == "yunet" else "desktop") / spec.folder / spec.name
    if root.name == "v4_0":
        yield root.parent / relative(key)
    # An older portable installation kept auxiliary weights next to the
    # program. ComfyUI users normally share just its models directory.
    models = root.parent if root.name == "v4_0" else root
    if (models.name.casefold() == "models"
            and (models.parent / "gnm-release.json").is_file()
            and (models.parent / "GNM-Studio.exe").is_file()):
        yield models.parent / ("gnmstudio" if key == "yunet" else "desktop") / spec.folder / spec.name
    for copy in mirror_copies(root):
        yield copy / relative(key)


def candidates(roots, key):
    if isinstance(roots, (str, os.PathLike)):
        roots = (roots,)
    spec = WEIGHTS[key]
    seen = set()
    extra = os.environ.get("GNM_AUX_DIR", "").strip()
    for root in (*roots, extra):
        if not root:
            continue
        for path in _paths(Path(root).expanduser(), key):
            if path not in seen:
                seen.add(path)
                yield path
    # Keep bundled auxiliaries available when Studio is pointed at a shared
    # GNM-only library, including offline installations upgraded from v1.5.
    local = CORE.parent / "models" / relative(key)
    if local not in seen and (CORE.parent / "gnm-release.json").is_file():
        yield local
    bundled = (CORE if key == "yunet" else DESKTOP) / spec.folder / spec.name
    if bundled not in seen:
        yield bundled


def checked_bytes(path, key):
    """Verify the exact bytes given to OpenCV, including when a file changes during a read."""
    spec = WEIGHTS[key]
    try:
        with Path(path).open("rb") as stream:
            data = stream.read(spec.size + 1)
    except OSError as exc:
        raise ValueError(f"缺少或无法读取{spec.label}组件 {spec.name}") from exc
    if len(data) != spec.size or hashlib.sha256(data).hexdigest() != spec.sha256:
        raise ValueError(f"{spec.label}校验失败，请恢复原文件 {spec.name} 或选择其他模型目录")
    return data


def locate(roots, key, *, verify=True):
    """Prefer an intact local copy. Never treat a corrupt file as a download target."""
    spec = WEIGHTS[key]
    bad = None
    for path in candidates(roots, key):
        if path.is_file():
            try:
                if verify:
                    return path, checked_bytes(path, key)
                if path.stat().st_size == spec.size:
                    return path, None
            except (ValueError, OSError):
                pass
            bad = path
    if bad is not None:
        raise ValueError(f"{spec.label}校验失败，请检查版本并恢复 {spec.name} 或改用其他模型目录")
    group = "yunet" if key == "yunet" else "body_capture"
    raise FileNotFoundError(f"缺少{spec.label}组件。请在模型根目录放置 {relative(key).as_posix()}，"
                            f"或用模型工具选择 {group} 下载。")


def _main():
    import argparse
    import sys

    # Running this script directly also works inside an installed custom node,
    # with isolated Python and without importing ComfyUI or the desktop.
    if __package__:
        from . import assets
    else:
        sys.path.insert(0, str(CORE.parent))
        from gnmstudio import assets

    parser = argparse.ArgumentParser(description="检查指定 GNM 模型组。仅 --download 允许访问所选下载源。")
    parser.add_argument("--models", type=Path, action="append", required=True,
                        help="模型根目录。可重复指定，缺失文件只写入首个目录。")
    choices = ["basic", "all", "yunet", "head", "openxr", "small", "large", "gmr", "mapper"]
    if desktop_available():
        choices += ["body", "body_capture"]
    parser.add_argument("--pack", choices=choices, default="basic")
    parser.add_argument("--source", choices=("mirror", "upstream"), default="mirror")
    parser.add_argument("--download", action="store_true", help="明确允许从所选来源下载缺件并验证 SHA-256")
    args = parser.parse_args()
    try:
        if args.download:
            def progress(done, total, message):
                print(f"{done * 100 // total:3d}%  {message}", flush=True)
            assets.download(args.models, args.pack, progress, source=args.source)
        missing = False
        for key in assets.download_keys(args.pack):
            try:
                assets.resolve(args.models, key)
                print(f"已核验  {assets.LABELS[key]}")
            except (OSError, ValueError) as exc:
                print(str(exc), file=sys.stderr)
                missing = True
        return int(missing)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"处理模型失败，{exc}\n")


if __name__ == "__main__":
    raise SystemExit(_main())
