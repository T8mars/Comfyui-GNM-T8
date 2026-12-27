"""Small host boundary. These functions do not alter the interpreter or sys.path."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path, PureWindowsPath
from shutil import rmtree

AUTO = "auto"
LATEST = "@latest"


def core():
    return core_module("api")


def core_module(name):
    """Load an optional module from the same private package as the engine."""
    from importlib import import_module
    home = Path(__file__).parent
    if (home / "gnmstudio").is_dir():
        return import_module(".gnmstudio." + name, package=__package__)
    # ComfyUI can load a whole repository as one package under any local
    # folder name. Keep the sibling engine private to that repository.
    if (__package__ and __package__.endswith(".ComfyUI_GNM")
            and (home.parent / "gnmstudio" / "api.py").is_file()):
        return import_module("..gnmstudio." + name, package=__package__)
    return import_module("gnmstudio." + name)


def register_paths():
    try:
        import folder_paths
    except ImportError:
        return
    folder_paths.add_model_folder_path("gnm", os.path.join(folder_paths.models_dir, "gnm"))


def roots():
    try:
        import folder_paths
    except ImportError:
        return {}
    # Keep the user's root order. Do not expose machine-specific full paths
    # in saved workflow widgets.
    paths = list(dict.fromkeys(Path(p).resolve() for p in folder_paths.get_folder_paths("gnm")))
    return {f"{i} · {p.name or 'models'}": p for i, p in enumerate(paths, 1)}


def resolve_roots(alias):
    options = roots()
    if alias == AUTO and options:
        return list(options.values())
    if alias not in options or not options[alias].is_dir():
        raise ValueError("GNM 模型目录已变更或不可用。请刷新节点，重新选择 root。")
    return [options[alias]]


def cache_tag(*parts):
    """ComfyUI embeds IS_CHANGED values in saved images, videos and meshes."""
    data = json.dumps(parts, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def display_report(text, paths):
    """Show aliases and model-relative paths in Preview Any, never local roots."""
    labels = {path: label for label, path in roots().items()}
    for path in sorted(paths, key=lambda p: len(str(p)), reverse=True):
        label = "[" + labels.get(path, "gnm") + "]"
        # OSError text can use the escaped Windows spelling of a path.
        for value in (str(path).replace("\\", "\\\\"), str(path), path.as_posix()):
            text = text.replace(value, label)
    return text


def interrupt():
    import comfy.model_management as management
    management.throw_exception_if_processing_interrupted()


def progress():
    from comfy.utils import ProgressBar
    bar = ProgressBar(1)

    def step(done, total, message=""):
        interrupt()
        bar.update_absolute(int(done), max(1, int(total)))

    interrupt()
    return step


def _checked(base: Path, relative: str) -> Path:
    normalized = relative.replace("\\", "/")
    def reserved(part):
        if hasattr(os.path, "isreserved"):
            return os.path.isreserved(part)
        return PureWindowsPath(part).is_reserved()

    if (not normalized.isprintable() or ":" in normalized
            or any(part in ("", ".", "..") or part.rstrip(" .") != part
                   or reserved(part) for part in normalized.split("/"))):
        raise ValueError("仅支持指定目录下的相对路径。")
    path = (base / normalized).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError("所选路径超出允许的目录。")
    return path


def output_root():
    import folder_paths
    return _checked(Path(folder_paths.get_output_directory()), "GNM")


@contextmanager
def temporary_video():
    """Leave completed videos under the host's temp lifetime, never incomplete outputs."""
    import folder_paths
    from . import cache
    base = Path(folder_paths.get_temp_directory()).resolve()
    base.mkdir(parents=True, exist_ok=True)
    handle, path = tempfile.mkstemp(prefix="gnm_", suffix=".mp4.part", dir=base)
    os.close(handle)
    staging = Path(path)
    target = staging.with_suffix("")
    try:
        yield staging, target
        if staging.is_symlink() or not staging.is_file():
            raise ValueError("视频临时文件不可用。")
        interrupt()
        if os.name == "nt":
            staging.rename(target)  # Windows never replaces an existing target.
        else:
            # POSIX rename would replace an existing file or dangling link.
            os.link(staging, target)
            staging.unlink()
        # A rename on Windows and link-count changes on POSIX advance the
        # file's change clock. Remember the final file, not the staging name.
        cache.published(target, cache.output_snapshot(target), "video")
    finally:
        staging.unlink(missing_ok=True)


def take_file(source, file):
    import folder_paths
    if source not in ("output/GNM", "input"):
        raise ValueError("请选择 input 或 output/GNM 目录。")
    if not isinstance(file, str) or not file.strip():
        raise ValueError("请在 file 填写 NPZ 文件名或输出目录快捷名。")
    file = file.strip()
    base = output_root() if source == "output/GNM" else Path(folder_paths.get_input_directory())
    if file in (LATEST, "@role", "@animation"):
        if source != "output/GNM":
            raise ValueError("请指定 input 下的 NPZ 文件。")
        pattern = {"@role": "role_*/take.npz", "@animation": "animation_source_*/take.npz",
                   LATEST: "*/take.npz"}[file]
        choices = [f for f in base.glob(pattern) if not f.parent.name.startswith(".")
                   and f.resolve().is_relative_to(base) and f.is_file()]
        if not choices:
            message = {"@role": "还没有角色卡，请先运行示例 01。",
                       "@animation": "没有 animation_source 表演，请先运行示例 07。",
                       LATEST: "尚未保存任何参数，请先运行示例 01 或 05。"}[file]
            raise FileNotFoundError(message + "也可选择 input 并填写 NPZ 相对路径。")
        return max(choices, key=lambda f: (f.stat().st_mtime_ns, f.parent.name))
    path = _checked(base, file)
    if path.suffix.lower() != ".npz" or not path.is_file():
        raise FileNotFoundError(f"在 {source} 找不到指定的 .npz 角色卡或表演文件。")
    return path


def digest(path, *, check=None):
    # A long take can be several GiB. Retain a complete content fingerprint
    # for same-name replacements while honoring queue cancellation.
    result = hashlib.sha256()
    check = interrupt if check is None else check
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 ** 2):
            check()
            result.update(chunk)
    return result.hexdigest()


@contextmanager
def new_output(prefix: str, *, kind="take"):
    """Publish a complete take or curve set, never expose partial files."""
    from . import cache
    prefix = prefix.strip()
    if not re.fullmatch(r"[\w -]{1,64}", prefix):
        raise ValueError("名称限 1～64 个中文、字母、数字、空格、下划线或短横线。")
    base = output_root()
    base.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_"
    staging = Path(tempfile.mkdtemp(prefix="." + name, dir=base))
    target = base / staging.name[1:]
    try:
        yield staging, f"GNM/{target.name}"
        snapshot = cache.output_snapshot(staging, check=interrupt)
        interrupt()
        if os.path.lexists(target):
            raise FileExistsError(target)
        staging.rename(target)
        cache.published(target, snapshot, kind)
    finally:
        if staging.exists() and staging.resolve().parent == base and not staging.is_symlink():
            rmtree(staging)
