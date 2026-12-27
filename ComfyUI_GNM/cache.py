"""Queue-local source digests and bounded checks for published output files.

The host supplies only constants to fingerprint_inputs, even when a VIDEO
socket is connected. Inspect the active prompt's native file links read-only.
Never patch ComfyUI's loader, cache, prompt data or execution methods.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from secrets import token_hex
import stat
import threading
import weakref

from . import host

_lock = threading.RLock()
_digests = weakref.WeakKeyDictionary()
_batches = {}


def _context():
    """A legacy host may lack either of the context accessors."""
    try:
        from comfy_execution.progress import get_progress_state
        from comfy_execution.utils import get_executing_context
    except ImportError:
        return None, None
    current = get_executing_context()
    if current is None:
        return None, None
    state = get_progress_state()
    prompt = getattr(state, "dynprompt", None)
    if (not getattr(current, "node_id", None) or not getattr(current, "prompt_id", None)
            or getattr(state, "prompt_id", None) != current.prompt_id
            or not hasattr(prompt, "has_node") or not prompt.has_node(current.node_id)):
        return None, None
    return prompt, current.node_id


def output_requested(index):
    """Avoid polling unrelated model groups when the report has no consumers."""
    prompt, node_id = _context()
    if prompt is None or not callable(getattr(prompt, "all_node_ids", None)):
        return True
    for child in prompt.all_node_ids():
        for link in prompt.get_node(child).get("inputs", {}).values():
            if (isinstance(link, (list, tuple)) and len(link) == 2
                    and link[0] == node_id and link[1] == index):
                return True
    return False


def text_input(port):
    """Only follow built-in literal text. Never run a connected node to probe its cache."""
    prompt, node_id = _context()
    if prompt is None:
        return None
    link = prompt.get_node(node_id)["inputs"].get(port)
    if (not isinstance(link, (list, tuple)) or len(link) != 2 or link[1] != 0
            or not isinstance(link[0], str) or not prompt.has_node(link[0])):
        return None
    upstream = prompt.get_node(link[0])
    if upstream["class_type"] not in ("PrimitiveString", "PrimitiveStringMultiline"):
        return None
    value = upstream["inputs"].get("value")
    return value if isinstance(value, str) else None


def fresh_key():
    """An unknown source must run again. Keep NaN and local paths out of metadata."""
    return token_hex(32)


def check_pending():
    # ComfyUI catches *all* fingerprint exceptions and retries the node.
    # Its usual throw_exception_if_processing_interrupted clears the request.
    # Leave the flag set for the host's execution loop instead.
    try:
        from comfy.model_management import processing_interrupted
    except ImportError:
        return
    if processing_interrupted():
        raise InterruptedError("正在取消队列。")


def file_revision(path):
    """The change-clock fallback may read file contents on some filesystems."""
    assets = host.core_module("assets")
    with assets.verify_interrupt(host.interrupt):
        return assets.file_revision(path)


def content(path, *, video=False, fingerprint=False):
    """At most one full read per unchanged local file per live queue prompt."""
    check = check_pending if fingerprint else host.interrupt
    check()
    path = Path(path).resolve()
    prompt, _ = _context()
    assets = host.core_module("assets")
    with assets.verify_interrupt(check):
        before = assets.signature(path)
        if prompt is not None:
            try:
                with _lock:
                    known = _digests.setdefault(prompt, {})
                    if path in known:
                        previous, result = known[path]
                        if before != previous:
                            raise ValueError("排队期间输入文件已改变，请重新排队。")
                        return result
            except TypeError:
                prompt = None
        if video:
            value = host.core().video_content_hash(path, check=check)
        else:
            value = host.digest(path, check=check)
        if before != assets.signature(path):
            raise ValueError("校验期间文件已改变，请重新排队。")
        if prompt is not None:
            with _lock:
                known[path] = before, value
        return value


def _native_video(prompt, node_id, port, fingerprint):
    import folder_paths
    seen = set()
    while node_id not in seen:
        seen.add(node_id)
        link = prompt.get_node(node_id)["inputs"].get(port)
        if not isinstance(link, (tuple, list)) or len(link) != 2 or not prompt.has_node(link[0]):
            break
        node_id = link[0]
        parent = prompt.get_node(node_id)
        kind = parent["class_type"]
        if kind == "LoadVideo":
            name = parent["inputs"].get("file")
            if not isinstance(name, str):
                break
            relative, base = folder_paths.annotated_filepath(name)
            path = host._checked(Path(base or folder_paths.get_input_directory()), relative)
            return host.cache_tag("video", content(path, video=True, fingerprint=fingerprint))
        if kind in ("Video Slice", "VideoTrim", "VideoCrop"):
            port = "video"
        elif kind == "GNMTakeRange" and link[1] == 1:
            port = "source"
        elif kind == "GNMRenderVideo":
            # Its own fingerprint checks its source and temporary output.
            return host.cache_tag("native_render")
        else:
            break
    return None


def video_key(port):
    """Follow only known native file routes. Unknown upstreams must re-execute."""
    prompt, node_id = _context()
    key = _native_video(prompt, node_id, port, True) if prompt is not None else None
    return key or fresh_key()


def image_origin(*, fingerprint=True):
    """Only the specific Get Video Components → IMAGE connection is identifiable."""
    prompt, node_id = _context()
    if prompt is None:
        return None
    link = prompt.get_node(node_id)["inputs"].get("images")
    if (isinstance(link, (tuple, list)) and len(link) == 2 and link[1] == 0 and prompt.has_node(link[0])
            and prompt.get_node(link[0])["class_type"] == "GetVideoComponents"):
        return _native_video(prompt, link[0], "video", fingerprint)
    return None


def check_image_batch(images):
    """Do not let an unchanged upstream object hide a replaced file/audio track.

    Compare object identity, never tensor equality. A fresh decode may be
    pixel-identical after an audio-only edit. Keep no strong tensor reference.
    """
    key = image_origin(fingerprint=False)
    if not key:
        return None
    token = id(images)

    def discard(ref):
        with _lock:
            if _batches.get(token, (None,))[0] is ref:
                del _batches[token]

    with _lock:
        previous = _batches.get(token)
        if previous is not None and previous[0]() is images:
            if previous[1] != key:
                raise ValueError("原片内容或音轨已变，但宿主仍提供 Get Video Components 旧批次。"
                                 "请给新视频改名并在 Load Video 重选，或改用示例 05 直接分析 VIDEO。")
            return "same_batch_and_file"
        try:
            _batches[token] = weakref.ref(images, discard), key
        except TypeError:
            return "unknown_batch"
    return "first_observation"


def take_check(path, source, *, fingerprint=False):
    """An input NPZ remains portable. A local take with a manifest must match."""
    value = content(path, fingerprint=fingerprint)
    manifest = path.with_name("manifest.json")
    if source != "output/GNM" or path.name.lower() != "take.npz" or not os.path.lexists(manifest):
        return value, None
    if (manifest.is_symlink() or not manifest.is_file() or manifest.resolve().parent != path.parent.resolve()
            or manifest.stat().st_size > 16 * 1024**2):
        raise ValueError("参数清单不可用，无法校验 take.npz。")
    raw = manifest.read_bytes()
    try:
        detail = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("无法读取 manifest.json，请核对与参数文件配套的校验清单。") from exc
    if (not isinstance(detail, dict) or detail.get("format") != "GNM Studio"
            or detail.get("manifest_version") != 1 or detail.get("file") != "take.npz"
            or detail.get("sha256") != value):
        raise ValueError("take.npz 与 manifest.json 的 SHA-256 校验不一致，请恢复完整输出目录。"
                         "如需有意导入其他 NPZ，请将它单独放入 input 后载入。")
    return value, hashlib.sha256(raw).hexdigest()


# Old results can still be live in the host's LRU when an output is moved.
# Store no images, tensors or file contents. Bound state even with long queues.
_outputs = {}
_epochs = {}
_MAX_OUTPUTS = 128


def output_snapshot(path, *, check=None):
    """Detect in-place edits even if a sync tool preserves size and mtime."""
    assets = host.core_module("assets")

    def revision(file, info):
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("输出目录中存在非常规文件。")
        return info.st_size, info.st_mtime_ns, info.st_ino, assets.file_revision(file, info)

    is_junction = host.core_module("_files").is_junction

    def inventory(directory):
        with os.scandir(directory) as entries:
            for index, item in enumerate(entries):
                if check is not None and index % 32 == 0:
                    check()
                if item.is_symlink() or is_junction(item):
                    raise ValueError("输出目录内包含链接。")
                if item.is_dir(follow_symlinks=False):
                    yield from inventory(item.path)
                else:
                    info = item.stat(follow_symlinks=False)
                    yield os.path.relpath(item.path, path), revision(item.path, info)

    if path.is_symlink() or is_junction(path):
        raise ValueError("输出路径为链接。")
    # On filesystems without an independent change clock, file_revision
    # verifies the contents. Allow that read to be interrupted too.
    with assets.verify_interrupt(check):
        if path.is_file():
            if check is not None:
                check()
            return revision(path, path.stat())
        return host.cache_tag(sorted(inventory(path)))


def published(target, snapshot, kind):
    with _lock:
        if len(_outputs) >= _MAX_OUTPUTS:
            # Invalidate older keys when evicting the files that protected them.
            _outputs.clear()
            _epochs.clear()
        _outputs[target] = (kind, snapshot)


def output_key(kind):
    """An unchanged queue may reuse a completed result, never a missing one."""
    import folder_paths
    base = Path(folder_paths.get_temp_directory()).resolve() if kind == "video" else host.output_root()
    with _lock:
        for path, (group, expected) in list(_outputs.items()):
            if group != kind or path.parent != base:
                continue
            try:
                current = output_snapshot(path, check=check_pending)
            except InterruptedError:
                raise
            except (OSError, ValueError, RecursionError):
                current = None
            if current != expected:
                del _outputs[path]
                _epochs[kind] = token_hex(16)
        return host.cache_tag(kind, str(base), _epochs.setdefault(kind, token_hex(16)))
