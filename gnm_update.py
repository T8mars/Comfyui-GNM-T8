"""GNM Studio's portable launcher and updater. Python 3.10+ stdlib only.

Updates are opt-in and come from one public GitHub repository. The running UI
may stage a download. Only this launcher, before importing the engine or Tk,
may modify installed code. No settings, projects, runtimes or weights are part
of an update. See tools/build_update.py for the matching package format.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile


REPOSITORY = "T8mars/Comfyui-GNM-T8"
HOME = "https://github.com/" + REPOSITORY
FEED = "https://api.github.com/repos/" + REPOSITORY + "/releases/latest"
ASSET = "GNM-Studio-Windows-x64-App.zip"
TOP = "GNM-Studio/"
INDEX = "gnm-release.json"
STATE = ".gnm-update"
PROTOCOL = 1
MIB = 1024**2
MAX_ZIP = 160 * MIB
MAX_EXPANDED = 300 * MIB
MAX_JSON = MIB
CHANNELS = {"manual", "notify", "auto"}
ROOT_FILES = frozenset((
    "GNM-Studio.exe", "gnm_update.py", "setup-studio.cmd", "setup_studio.py",
    "check.py", "中文使用说明.md", "中文使用说明.html", "GNM-Demo.mp4", "NOTICE.md", "README.md",
    "requirements.txt", "requirements-fit.txt", "requirements-lock.txt", "COPYING-FFmpeg.txt",
))
REQUIRED = frozenset((
    "GNM-Studio.exe", "gnm_update.py", "requirements-lock.txt", "setup_studio.py", "setup-studio.cmd",
    "gnmstudio/__init__.py", "gnmstudio/api.py", "gnmstudio/assets.json", "gnmstudio/aux_assets.py",
    "desktop/app.py", "desktop/update_ui.py", "desktop/credits.py", "desktop/components.py",
    "desktop/workflow.py", "gnmstudio/_google/LICENSE", "gnmstudio/yunet/LICENSE", "NOTICE.md",
))
BODY_DEMOS = frozenset("desktop/examples/" + f for f in (
    "Body-Atlas.png", "Body-Pose.json", "Body-Motion.mp4", "Body-Occlusion.mp4", "Body-Zoom.mp4",
))
# The sample is available in a fresh installation but is never extracted during an update.
SAMPLES = frozenset("data/projects/First-Take/" + f for f in (
    "scene.json", "source.mp4", "card.npz", "take.npz", "original.npz", "role.npz",
    "portrait.jpg", "CREDITS.txt",
))
NATIVE = frozenset((
    "gnmstudio/dxc/dxcompiler.dll", "gnmstudio/dxc/dxil.dll", "gnmstudio/cuda/gnm_cuda.dll",
    "gnmstudio/cuda/gnm_tensor.dll", "desktop/alembic/gnm_alembic.dll",
))
_HOSTS = {"api.github.com", "github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}
_VERSION = re.compile(r"(?:0|[1-9][0-9]{0,5})(?:\.(?:0|[1-9][0-9]{0,5})){2}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class UpdateError(ValueError):
    """An actionable update failure. Never include a signed URL or credentials."""


def version(value):
    if not isinstance(value, str) or not _VERSION.fullmatch(value):
        raise UpdateError("更新版本号无效。只接受正式版。")
    return tuple(int(n) for n in value.split("."))


def digest(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def _valid_hash(value):
    return isinstance(value, str) and bool(_DIGEST.fullmatch(value))


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise UpdateError("更新清单含重复字段。")
        result[key] = value
    return result


def _parse(raw):
    if len(raw) > MAX_JSON:
        raise UpdateError("更新清单超过大小限制。")
    try:
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_pairs)
    except (ValueError, RecursionError) as e:
        raise UpdateError("更新清单格式无效。") from e
    if not isinstance(data, dict):
        raise UpdateError("无法识别更新清单。")
    return data


def _read(p):
    with p.open("rb") as stream:
        return _parse(stream.read(MAX_JSON + 1))


def _write(path, data):
    _atomic(path, (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode())


_ANY = object()


def _atomic(path, data, expected=None, *, before=_ANY):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".gnm-", suffix=".tmp", delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if expected is not None and digest(temp) != expected:
            raise UpdateError("落盘后校验失败。")
        for n in range(8):
            try:
                if before is not _ANY and _existing(path) != before:
                    raise UpdateError(f"文件已被其他进程修改，已停止替换 {path.name}。")
                os.replace(temp, path)
                break
            except PermissionError:
                if n == 7:
                    raise
                time.sleep(.12 * (n + 1))
    finally:
        temp.unlink(missing_ok=True)


def _relative(name):
    if (not isinstance(name, str) or not name or len(name) > 230 or
            any(c in name for c in '\\:*?"<>|~') or any(ord(c) < 32 for c in name)):
        raise UpdateError("更新文件名无效。")
    p = PurePosixPath(name)
    if (p.is_absolute() or not p.parts or p.as_posix() != name or
            any(a in {".", ".."} or a.rstrip(" .") != a or a.startswith(".") or
                PureWindowsPath(a).is_reserved() or a.casefold() in {
                    "__pycache__", "roadmap.md", "studio.json", "sitecustomize.py",
                    "usercustomize.py", "direct_url.json"} for a in p.parts)):
        raise UpdateError("更新路径无效。")
    return p


def check_name(name):
    p = _relative(name)
    if name in ROOT_FILES or name in NATIVE or name in BODY_DEMOS:
        return
    if (len(p.parts) > 1 and p.parts[0] in {"desktop", "gnmstudio"}
            and not name.startswith("desktop/examples/")
            and (p.suffix in {".py", ".md", ".json", ".txt", ".ico", ".cu", ".cuh", ".cpp"}
                 or p.name == "LICENSE" or name in {"gnmstudio/mirror_v4.npy", "gnmstudio/mirror_vertices.npy"}
                 or (name.startswith("gnmstudio/_google/prediction/data/fitter/vertex_groups/")
                     and p.suffix == ".npz"))):
        return
    raise UpdateError("更新包含未授权的文件类型或目录。")


def _target(root, relative):
    """Reject reparse points (including junctions) at every existing component."""
    p = root
    for part in relative.split("/"):
        if part in {"", ".", ".."} or "/" in part or "\\" in part or ":" in part:
            raise UpdateError("目录无效。")
        p = p / part
        try:
            info = p.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise UpdateError("更新路径含符号链接或联接点，请使用独立目录。")
    return p


def state_dir(root, create=True):
    p = _target(root, STATE)
    if create:
        p.mkdir(exist_ok=True)
    return p


def _state(root, name):
    return _target(state_dir(root, False), name)


def validate_index(data):
    if (not isinstance(data, dict) or data.get("repository") != REPOSITORY or
            type(data.get("format")) is not int or data["format"] != PROTOCOL or
            data.get("python") != "3.12-x64"):
        raise UpdateError("安装包、更新格式或运行环境不匹配。请到发布页查看说明。")
    version(data.get("version"))
    files = data.get("files")
    if not isinstance(files, dict) or not REQUIRED.issubset(files) or len(files) > 1800:
        raise UpdateError("程序文件清单不完整。")
    if any(not isinstance(s, str) for s in files) or len({s.casefold() for s in files}) != len(files):
        raise UpdateError("文件名大小写冲突。")
    for name, value in files.items():
        check_name(name)
        if not _valid_hash(value):
            raise UpdateError("程序文件摘要无效。")
    return data


def installed(root):
    return validate_index(_read(_target(root, INDEX)))


@dataclass(frozen=True)
class Release:
    version: str
    size: int
    sha256: str

    def __post_init__(self):
        version(self.version)
        if type(self.size) is not int or not 0 < self.size <= MAX_ZIP or not _valid_hash(self.sha256):
            raise UpdateError("GitHub 发布附件缺失大小或 SHA-256 校验值。")

    @property
    def url(self):
        return f"{HOME}/releases/download/v{self.version}/{ASSET}"

    @classmethod
    def from_receipt(cls, obj):
        return cls(obj.get("version"), obj.get("size"), obj.get("sha256"))


def release_metadata(data):
    if not isinstance(data, dict):
        raise UpdateError("GitHub 发布信息无效。")
    tag = data.get("tag_name")
    if (not isinstance(tag, str) or not tag.startswith("v") or data.get("draft") is not False
            or data.get("prerelease") is not False or not isinstance(data.get("assets"), list)):
        raise UpdateError("未找到适用的正式版本。")
    matches = [x for x in data["assets"] if isinstance(x, dict) and x.get("name") == ASSET]
    if len(matches) != 1 or matches[0].get("state") != "uploaded":
        raise UpdateError("此版本尚未提供桌面更新包。")
    item = matches[0]
    value = item.get("digest")
    if not isinstance(value, str) or not value.startswith("sha256:"):
        raise UpdateError("GitHub 没有提供 SHA-256，已停止更新。")
    result = Release(tag[1:], item.get("size"), value[7:])
    if item.get("browser_download_url") != result.url:
        raise UpdateError("更新附件来源与指定仓库不一致。")
    return result


def _official(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.netloc not in _HOSTS or "\\" in url:
        raise UpdateError("更新连接离开了可信的 GitHub 下载域名。")


class _GitHubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _official(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url, *, timeout):
    _official(url)
    headers = {"User-Agent": "GNM-Studio-Updater", "Accept": "application/octet-stream"}
    if url == FEED:
        headers["Accept"] = "application/vnd.github+json"
    try:
        stream = urllib.request.build_opener(_GitHubRedirect()).open(
            urllib.request.Request(url, headers=headers), timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise UpdateError("暂时无法访问 GitHub，可能已达请求次数限制。稍后可重试。") from None
        raise UpdateError(f"GitHub 返回 HTTP {exc.code}，请稍后重试。") from None
    except OSError:
        raise UpdateError("无法连接 GitHub。可继续离线使用，稍后再试。") from None
    try:
        _official(stream.geturl())
        if stream.status != 200:
            raise UpdateError("更新服务器未返回完整文件。")
        return stream
    except BaseException:
        stream.close()
        raise


def latest():
    with _open(FEED, timeout=12) as f:
        return release_metadata(_parse(f.read(MAX_JSON + 1)))


def inspect_archive(bundle, release, current, *, check_files=True):
    """Validate the complete ZIP before committing any changes. No extractall."""
    if bundle.stat().st_size != release.size or digest(bundle) != release.sha256:
        raise UpdateError("下载长度或 SHA-256 校验失败，原程序未改动。")
    if version(release.version) <= version(current["version"]):
        raise UpdateError("仅允许安装较新的正式版本。")
    with zipfile.ZipFile(bundle) as z:
        entries = z.infolist()
        if len(entries) > 1900 or sum(i.file_size for i in entries) > MAX_EXPANDED:
            raise UpdateError("更新包内容超过大小限制。")
        names = set()
        for i in entries:
            if (i.orig_filename != i.filename or not i.filename.startswith(TOP) or i.flag_bits & 1 or
                    i.is_dir() or stat.S_IFMT(i.external_attr >> 16) not in {0, stat.S_IFREG} or
                    i.external_attr & 0x400 or i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or i.file_size > 64 * MIB):
                raise UpdateError("更新包包含不支持的归档条目。")
            name = i.filename[len(TOP):]
            if name not in SAMPLES and name != INDEX:
                check_name(name)
            if name in names:
                raise UpdateError("更新包包含重复文件。")
            names.add(name)
        if INDEX not in names or z.getinfo(TOP + INDEX).file_size > MAX_JSON:
            raise UpdateError("更新包缺少清单。")
        incoming = validate_index(_parse(z.read(TOP + INDEX)))
        if incoming["version"] != release.version or names - SAMPLES != set(incoming["files"]) | {INDEX}:
            raise UpdateError("发布版本、清单和实际文件不一致。")
        # Protocol 1 still identifies the bundled 3.12 runtime. A program-only
        # 3.10 install has a different lock and must never inherit a changed ABI.
        lock = "desktop/requirements-310.txt"
        if (incoming["files"]["requirements-lock.txt"] != current["files"]["requirements-lock.txt"]
                or (sys.version_info[:2] == (3, 10)
                    and current["files"].get(lock) != incoming["files"].get(lock))):
            raise UpdateError("新版需要更新运行环境。请在独立目录安装新版，已有环境保持不变。")
        if check_files:
            for name, expected in incoming["files"].items():
                data = z.read(TOP + name)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise UpdateError("程序文件校验失败，请重试。")
                if name.endswith(".py"):
                    compile(data, name, "exec", dont_inherit=True)
        return incoming


@contextmanager
def _lock(path, shared=False):
    """Cross-process lock released by the OS even if a process crashes."""
    with path.open("a+b") as handle:
        if os.name == "nt":
            import ctypes
            import msvcrt
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            native = ctypes.c_void_p(msvcrt.get_osfhandle(handle.fileno()))
            overlap = (ctypes.c_void_p * 5)()
            if not kernel.LockFileEx(native, 1 if shared else 3, 0, 1, 0, ctypes.byref(overlap)):
                raise UpdateError("另一个工作室正在使用此目录，请关闭后重试。")
        else:
            import fcntl
            try:
                flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
                fcntl.flock(handle, flags | fcntl.LOCK_NB)
            except BlockingIOError:
                raise UpdateError("另一个工作室正在使用此目录，请关闭后重试。") from None
        yield


def settings(root):
    try:
        choice = _read(_state(root, "preferences.json")).get("mode")
        if isinstance(choice, str) and choice in CHANNELS:
            return choice
    except (OSError, ValueError):
        pass
    return "manual"


def set_settings(root, mode):
    if not isinstance(mode, str) or mode not in CHANNELS:
        raise UpdateError("请选择更新方式。")
    state_dir(root)
    _write(_state(root, "preferences.json"), {"mode": mode})


def pending(root):
    p = _state(root, "pending.json")
    if not p.exists():
        return None
    data = _read(p)
    if data.get("action") == "upgrade":
        Release.from_receipt(data)
    elif data.get("action") == "rollback":
        version(data.get("version"))
        _backup_name(data.get("backup"))
    else:
        raise UpdateError("待处理更新记录无效。")
    return data


def _backup_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"backup-[0-9a-f]{32}", name):
        raise UpdateError("版本备份标识无效。")
    return name


def _receipt(root, obj):
    state_dir(root)
    _write(_state(root, "pending.json"), obj)


def _bundle(root, item):
    if not _valid_hash(item.sha256):
        raise UpdateError("更新摘要无效。")
    return _state(root, item.sha256 + ".zip")


def _remove_bundle(root, item):
    p = _bundle(root, item)
    if p.is_file() and p.stat().st_size == item.size and digest(p) == item.sha256:
        p.unlink()


def cancel_pending(root):
    state_dir(root)
    with _lock(_state(root, "stage.lock")):
        record = pending(root)
        if record is None:
            return
        _state(root, "pending.json").unlink()
        if record["action"] == "upgrade":
            _remove_bundle(root, Release.from_receipt(record))


def stage(root, item, progress=None, cancel=None):
    """Download to this installation only. Readers cannot see a partial ZIP."""
    state = state_dir(root)
    with _lock(_state(root, "stage.lock")):
        if pending(root):
            raise UpdateError("已安排下次启动时更新，请先取消或重新启动。")
        current = installed(root)
        if version(item.version) <= version(current["version"]):
            raise UpdateError("当前版本已是最新。")
        if shutil.disk_usage(state).free < item.size + 64 * MIB:
            raise UpdateError("整合包所在磁盘可用空间不足。")
        dest = _bundle(root, item)
        if not (dest.is_file() and dest.stat().st_size == item.size and digest(dest) == item.sha256):
            # One private scratch file under stage.lock. A killed process can
            # leave it behind. Never sweep unrelated .part files.
            temp = _state(root, "gnm-studio-download.part")
            temp.unlink(missing_ok=True)
            with temp.open("xb") as output:
                try:
                    with _open(item.url, timeout=30) as stream:
                        total = 0
                        while True:
                            if cancel and cancel.is_set():
                                raise UpdateError("已取消下载。")
                            chunk = stream.read(256 * 1024)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > item.size:
                                raise UpdateError("下载长度超出发布记录。")
                            output.write(chunk)
                            if progress:
                                progress(total, item.size)
                        output.flush()
                        os.fsync(output.fileno())
                except BaseException:
                    output.close()
                    temp.unlink(missing_ok=True)
                    raise
            try:
                inspect_archive(temp, item, current)
                os.replace(temp, dest)
            finally:
                temp.unlink(missing_ok=True)
        else:
            inspect_archive(dest, item, current)
        if cancel and cancel.is_set():
            _remove_bundle(root, item)
            raise UpdateError("已取消下载。")
        _receipt(root, {"action": "upgrade", "version": item.version, "size": item.size, "sha256": item.sha256})


def _load_plan(root, folder):
    folder = _backup_name(folder)
    try:
        plan = _read(_state(root, folder + "/plan.json"))
    except (OSError, ValueError) as error:
        raise UpdateError(f"无法读取版本备份，请核对 {STATE}/{folder}/plan.json。") from error
    version(plan.get("from"))
    version(plan.get("to"))
    rows = plan.get("files")
    if (not isinstance(rows, dict) or INDEX not in rows or len(rows) > 3601 or
            len({n.casefold() for n in rows}) != len(rows)):
        raise UpdateError("更新备份清单无效。")
    for name, pair in rows.items():
        if name != INDEX:
            check_name(name)
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or any(x is not None and not _valid_hash(x) for x in pair)):
            raise UpdateError("备份校验记录无效。")
    if plan.get("prior") is not None:
        _backup_name(plan["prior"])
    if not all(rows[INDEX]):
        raise UpdateError("备份缺少版本清单。")
    return plan


def previous(root):
    p = _state(root, "last-good.json")
    if not p.is_file():
        return None
    saved = _read(p)
    plan = _load_plan(root, saved.get("backup"))
    if (plan["to"] != installed(root)["version"] or
            plan["files"][INDEX][1] != digest(_target(root, INDEX))):
        return None
    return {"version": plan["from"], "backup": saved["backup"], "action": "rollback"}


def optional_previous(root):
    # A user may have archived an old backup. It is never a prerequisite
    # for upgrading a fully verified installation. Active recovery and an
    # explicit rollback still require the original, intact plan.
    try:
        return previous(root)
    except (OSError, ValueError):
        return None


def schedule_restore(root):
    state_dir(root)
    with _lock(_state(root, "stage.lock")):
        if pending(root):
            raise UpdateError("已有待处理更新。")
        backup = previous(root)
        if not backup:
            raise UpdateError("未找到与当前版本匹配的备份。")
        _receipt(root, backup)


def _existing(path):
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > 64 * MIB:
        raise UpdateError(f"目标已被占用，请先备份并移走 {path.name}。")
    return digest(path)


def _verify(root, expected_index, *, verify_version=None):
    path = _target(root, INDEX)
    if _existing(path) != expected_index:
        raise UpdateError("安装清单发生变化，请确认当前目录没有其他写入。")
    release = installed(root)
    if verify_version is not None and release["version"] != verify_version:
        raise UpdateError("程序版本与更新记录不匹配。")
    for rel, expected in release["files"].items():
        if _existing(_target(root, rel)) != expected:
            raise UpdateError(f"文件与版本清单不一致，已保留本地更改。请核对 {rel}。")
    if _existing(path) != expected_index:
        raise UpdateError("核验期间安装清单发生变化。")


def _backup(root, name, src, dst, incoming_index, original_index):
    before, after = src["files"], dst["files"]
    if len({n.casefold() for n in before.keys() | after.keys()}) != len(before.keys() | after.keys()):
        raise UpdateError("不支持仅改变大小写的文件重命名。")
    rows = {}
    required = 64 * MIB
    for rel in sorted(before.keys() | after.keys()):
        original = _target(root, rel)
        have, new = _existing(original), after.get(rel)
        if have != before.get(rel):
            raise UpdateError(f"检测到本地修改，未覆盖 {rel}。请备份后再更新。")
        if have == new:
            continue
        rows[rel] = [have, new]
        if have:
            required += original.stat().st_size
    if original_index != _existing(_target(root, INDEX)):
        raise UpdateError("准备备份时安装清单已改变，未安装更新。")
    rows[INDEX] = [original_index, hashlib.sha256(incoming_index).hexdigest()]
    if shutil.disk_usage(root).free < required + MAX_EXPANDED:
        raise UpdateError("整合包所在磁盘空间不足，无法建立升级备份。")
    folder = _state(root, name)
    folder.mkdir()
    _state(root, "last-good.json")  # Refuse a junction even if history is optional.
    prior = optional_previous(root)
    plan = {"files": rows, "from": src["version"], "to": dst["version"],
            "prior": prior["backup"] if prior else None}
    for rel, (old, _) in rows.items():
        if old:
            _atomic(_target(folder, "files/" + rel), _target(root, rel).read_bytes(), old)
    _write(folder / "plan.json", plan)
    return plan


def _order(rows):
    # Replace the self-contained launcher last. On interruption either copy
    # can recover from the same journal before loading application modules.
    return sorted(rows, key=lambda n: (2 if n == "gnm_update.py" else 1 if n == INDEX else 0, n))


def _restore(root, folder, *, partial):
    plan = _load_plan(root, folder)
    files = plan["files"]
    suppliers = {}
    journal = _state(root, "recover.json")
    rollback = not partial or _read(journal).get("action") == "rollback"
    if not partial:
        # Never start a user-requested rollback across local edits, including
        # files common to both versions.
        _verify(root, files[INDEX][1], verify_version=plan["to"])
    for rel, (old, new) in files.items():
        current = _existing(_target(root, rel))
        if not partial and current != new:
            raise UpdateError(f"恢复前检测到其他更改，已保留 {rel}。请先备份再处理。")
        if old is not None and (current == new or rel == INDEX):
            backup = _state(root, folder + "/files/" + rel)
            if _existing(backup) != old:
                raise UpdateError(f"上个版本的备份不完整。请核对 {folder}/files/{rel}。")
            suppliers[rel] = backup
    snapshot = validate_index(_read(suppliers[INDEX]))
    if snapshot["version"] != plan["from"] or any(
            old != snapshot["files"].get(rel) for rel, (old, _) in files.items() if rel != INDEX):
        raise UpdateError("旧版本和备份清单不一致。")
    if not partial:
        _write(journal, {"backup": folder, "action": "rollback"})
    # If another tool edits a file mid-transaction, leave the edit alone and
    # roll back every file that is still ours. Report the mismatch explicitly.
    for rel in _order(files):
        path = _target(root, rel)
        old, new = files[rel]
        have = _existing(path)
        if have == old:
            continue
        if have != new:
            if partial:
                continue
            raise UpdateError(f"文件被其他进程更改，恢复已暂停。请核对 {rel}。")
        if old is None:
            path.unlink()
        else:
            _atomic(path, suppliers[rel].read_bytes(), old, before=new)
    expected = {**snapshot["files"], **{key: pair[0] for key, pair in files.items()}}
    edits = [rel for rel, value in expected.items() if _existing(_target(root, rel)) != value]
    if edits:
        message = f"检测到 {len(edits)} 项本地修改，已保留并恢复其他程序文件。请先核对 {edits[0]}。"
    else:
        prefix = "上次启动或安装未完成，" if partial else ""
        message = prefix + "已恢复版本 " + plan["from"] + "。"
    # Keep the journal until all cleanup is durable. A second interruption
    # must resume recovery, never reinstall the very same failed update.
    set_settings(root, "manual")
    _state(root, "pending.json").unlink(missing_ok=True)
    previous_version = _state(root, "last-good.json")
    if not rollback and plan.get("prior"):
        _write(previous_version, {"backup": plan["prior"]})
    else:
        previous_version.unlink(missing_ok=True)
    _result(root, message + "自动更新已暂停。")
    journal.unlink()
    return plan["from"]


def _apply(root, item):
    with _target(root, INDEX).open("rb") as stream:
        original_index = stream.read(MAX_JSON + 1)
    if len(original_index) > MAX_JSON:
        raise UpdateError("更新清单超过大小限制。")
    base = validate_index(_parse(original_index))
    base_hash = hashlib.sha256(original_index).hexdigest()
    bundle = _bundle(root, item)
    incoming = inspect_archive(bundle, item, base)
    name = "backup-" + uuid.uuid4().hex
    with zipfile.ZipFile(bundle) as z:
        manifest = z.read(TOP + INDEX)
        if _parse(manifest) != incoming:
            raise UpdateError("更新包在安装前发生变化。")
        plan = _backup(root, name, base, incoming, manifest, base_hash)
        _write(_state(root, "recover.json"), {"backup": name, "action": "upgrade"})
        for rel in _order(plan["files"]):
            old, new = plan["files"][rel]
            path = _target(root, rel)
            if _existing(path) != old:
                raise UpdateError(f"文件被其他进程更改，更新已中止。请核对 {rel}。")
            if new is None:
                path.unlink()
            else:
                _atomic(path, z.read(TOP + rel), new, before=old)
    _verify(root, plan["files"][INDEX][1], verify_version=item.version)
    # Keep recover.json until the new UI is actually initialised.
    return name


def _message(error):
    if isinstance(error, UpdateError):
        return str(error)
    if isinstance(error, PermissionError):
        return "无法更换程序文件，请关闭其他实例并确认整合包目录可写。"
    if isinstance(error, OSError):
        return "无法读写更新文件。请检查磁盘空间、权限和其他正在运行的实例。"
    return "更新包校验或安装失败，请重新下载。"


def _result(root, message):
    try:
        _write(_state(root, "result.json"), {"message": message, "time": int(time.time())})
    except OSError:
        pass


def last_result(root):
    try:
        return str(_read(_state(root, "result.json")).get("message", ""))[:300]
    except (ValueError, OSError):
        return ""


def _recover(root):
    journal = _state(root, "recover.json")
    try:
        folder = _backup_name(_read(journal).get("backup"))
    except (OSError, ValueError) as error:
        raise UpdateError(f"无法读取恢复记录，请核对 {STATE}/recover.json，保留备份后重新解压程序。") from error
    _restore(root, folder, partial=True)


def prepare(root):
    """Run under the exclusive session lock. A failed first launch rolls back."""
    with _lock(_state(root, "stage.lock")):
        journal = _state(root, "recover.json")
        if journal.exists():
            _recover(root)
            return None
        try:
            job = pending(root)
            if job is None:
                return None
            if job["action"] == "rollback":
                if previous(root) != job:
                    raise UpdateError("备份和当前安装版本不匹配。")
                set_settings(root, "manual")
                _restore(root, job["backup"], partial=False)
                return None
            item = Release.from_receipt(job)
            folder = _apply(root, item)
            _state(root, "pending.json").unlink()
            return (folder, item)
        except Exception as err:
            if journal.exists():
                _recover(root)
            else:
                set_settings(root, "manual")
                _state(root, "pending.json").unlink(missing_ok=True)
                _result(root, _message(err) + " 未执行版本切换，自动更新已暂停。")
            return None


def confirm(root, change):
    if change is None:
        return
    folder, item = change
    journal = _state(root, "recover.json")
    if _read(journal).get("backup") != folder:
        raise UpdateError("启动确认与安装记录不一致。")
    plan = _load_plan(root, folder)
    _verify(root, plan["files"][INDEX][1], verify_version=item.version)
    _write(_state(root, "last-good.json"), {"backup": folder})
    journal.unlink()
    _result(root, "已成功更新到 " + item.version + "。可在软件更新中回退。")
    try:
        _remove_bundle(root, item)
    except OSError:
        pass


def _main():
    # Only this fixed path can take part in updates. No URL, path or Python
    # expression is taken from the application's command line.
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    os.chdir(root)
    state_dir(root)
    running = _state(root, "session.lock")
    needs = any(_state(root, x).exists() for x in ("recover.json", "pending.json"))
    with _lock(running, shared=not needs):
        change = prepare(root) if needs else None
        # A second process might have finished staging between the initial
        # check and this lock. It will be picked up next time, never mid-run.
        if not needs and _state(root, "recover.json").exists():
            raise UpdateError("检测到未完成的更新，请关闭所有工作室窗口并重新启动。")
        from desktop.app import main
        main(on_ready=lambda: confirm(root, change))


if __name__ == "__main__":
    try:
        _main()
    except Exception as exc:
        message = (_message(exc) if isinstance(exc, UpdateError)
                   else f"启动失败（{type(exc).__name__}）。请核对安装目录和依赖，再重新启动。")
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "GNM Studio", 0x10)
        raise
