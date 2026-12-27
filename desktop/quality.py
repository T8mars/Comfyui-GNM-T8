"""Studio-only path tracing. Geometry enters an isolated, single-job child process."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from gnmstudio._files import file_digest
import json
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCK_310 = "33df750b5d45c06c8b4becb8a3f4b3283e6b02a11e89664d3ba3827f7f1fb5fb"
LOCK = "1677b4a04b7fceaed96569c14538c58e7126d6d0f277f2b45e4de9c8e10a7f55"
STILL = "Mitsuba · 当前帧"
SEQUENCE = "Mitsuba · 透明 PNG 序列"
MOVIE = "Mitsuba · 选段 MP4"
MODES = (STILL, SEQUENCE, MOVIE)
DEVICES = {"auto": "自动选择", "cuda": "NVIDIA CUDA", "llvm": "CPU · LLVM"}
MATERIALS = {
    "porcelain": ("象牙白", [.66, .62, .56]),
    "celadon": ("青瓷", [.24, .56, .52]),
    "terracotta": ("陶土", [.68, .30, .17]),
    "slate": ("石墨", [.116, .148, .195]),
}
SAMPLES = {16: "预览 · 16", 64: "标准 · 64", 256: "精细 · 256"}
DEFAULT = dict(backend="auto", material="porcelain", spp=64, exr=False)
MAX_PIXELS = 8_847_360


class RenderError(RuntimeError):
    pass


def options(value=None):
    if value is None:
        return DEFAULT.copy()
    if not isinstance(value, dict) or set(value) - DEFAULT.keys():
        raise ValueError("精渲设置格式无效")
    opt = {**DEFAULT, **value}
    for key, choices, cls in (("backend", DEVICES, str), ("material", MATERIALS, str),
                              ("spp", SAMPLES, int), ("exr", (True, False), bool)):
        if type(opt[key]) is not cls or opt[key] not in choices:
            raise ValueError("精渲设置超出范围")
    return opt


def valid_range(take, first, last, gap):
    """Match takes._fill without running a model or copying the full Take on Tk."""
    return 0 <= first <= last < len(take) and unresolved_frame(take, first, last, gap) is None


def unresolved_frame(take, first, last, gap):
    """Index of the first unusable frame in an in-bounds inclusive interval."""
    flags = take.valid[first:last+1]
    if flags.all():
        return None
    gap = int(gap)
    if gap <= 0 or take.mode != "video":
        return first + int(np.argmin(flags))
    # Include both anchors even if the selected interval is inside a hole.
    low = max(0, first-gap)
    ids = np.flatnonzero(take.valid[low:last+gap+1]) + low
    if not len(ids) or ids[0] > first:
        return first
    a, b = ids[:-1], ids[1:]
    needed = (a < last) & (b > first) & (b-a > 1)
    a, b = a[needed], b[needed]
    bad = (b-a > gap+1) | (take.shots[a] != take.shots[b]) | ~(take.times[b] > take.times[a])
    if bad.any():
        return max(first, int(a[np.argmax(bad)]) + 1)
    return max(first, int(ids[-1]) + 1) if ids[-1] < last else None


def runtime():
    installed = ROOT / "runtime/gnm_render"
    if (ROOT / "runtime/python312._pth").exists() or installed.is_dir():
        return installed
    return Path(os.getenv("GNM_RENDER_RUNTIME") or installed).resolve()


def digest(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def verify(root, progress=None):
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise RenderError("缺少 Mitsuba 离线组件。请使用完整桌面包，仍可正常使用常规预览和导出")
    if root.is_symlink() or manifest.is_symlink():
        raise RenderError("精渲目录或清单为链接，请从原始压缩包恢复运行环境")
    version = sys.version_info[:2]
    expected = {(3, 10): LOCK_310, (3, 12): LOCK}.get(version)
    actual = digest(manifest)
    if actual in (LOCK_310, LOCK) and actual != expected:
        raise RenderError(f"精渲组件与 Python {version[0]}.{version[1]} 不匹配，请使用同版本组件或完整离线包")
    if actual != expected:
        raise RenderError("精渲组件清单已改变，请从原始压缩包恢复运行环境")
    files = json.loads(manifest.read_text("utf8"))["files"]
    for i, (name, expected) in enumerate(files.items()):
        if i % 50 == 0 and progress:
            progress(0, 1, "正在检查本地精渲组件")
        item = root / name
        if (not item.is_file() or item.is_symlink() or not item.resolve().is_relative_to(root.resolve())
                or digest(item) != expected):
            raise RenderError("精渲组件缺失或校验失败，请恢复 " + name)
    unexpected = next((p for p in root.rglob("*") if p.is_file() and
                       p.suffix.lower() in {".py", ".pyd", ".dll", ".pth"} and
                       p.relative_to(root).as_posix() not in files), None)
    if unexpected:
        raise RenderError("发现清单外的精渲组件，请检查 " + unexpected.name)
    return len(files)


def environment(root, scratch, cache):
    cache.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        "SYSTEMROOT", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "SYSTEMDRIVE",
        "PROCESSOR_IDENTIFIER", "CUDA_VISIBLE_DEVICES", "COMSPEC"}}
    system = Path(env.get("SystemRoot", os.environ.get("SystemRoot", r"C:\Windows")))
    env.update(PATH=os.pathsep.join(map(str, (root/"llvm", system/"System32", system))),
               HOME=str(cache), USERPROFILE=str(cache), LOCALAPPDATA=str(cache), APPDATA=str(cache),
               TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch),
               DRJIT_LIBLLVM_PATH=str(root/"llvm/LLVM-C.dll"), DRJIT_CACHE_DIR=str(cache/"drjit"),
               XDG_CACHE_HOME=str(cache), OPTIX_CACHE_PATH=str(cache/"optix"), CUDA_CACHE_PATH=str(cache/"cuda"),
               OPENBLAS_NUM_THREADS="1", DO_NOT_TRACK="1", OTEL_SDK_DISABLED="true",
               HF_HUB_OFFLINE="1", HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1")
    for folder in ("cuda", "drjit", "optix"):
        (cache / folder).mkdir(exist_ok=True)
    return env


class Session:
    """A single child and one reusable, fixed-size RGBA buffer per export."""
    def __init__(self, root, scratch, cache, config):
        self.scratch = scratch
        self.reply = queue.Queue()
        self.tail = deque(maxlen=3)
        self.config = config
        self.proc = self.reader = self.block = self.image = None
        self.env = environment(root, scratch, cache)
        self.root = root

    def __enter__(self):
        w, h = self.config["size"]
        try:
            self.block = SharedMemory(create=True, size=w*h*16)
            self.image = np.ndarray((h, w, 4), dtype="f", buffer=self.block.buf)
            py = Path(sys.executable)
            if py.name.lower() == "pythonw.exe":
                py = py.with_name("python.exe")
            worker = Path(__file__).with_name("quality_worker.py").resolve()
            self.proc = subprocess.Popen([str(py), "-I", "-B", "-X", "utf8", "-u", str(worker), str(self.root)],
                        env=self.env, cwd=self.scratch, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        encoding="utf8", errors="replace", text=True, bufsize=1)
            self.reader = threading.Thread(target=self._pump, name="GNM-Quality", daemon=True)
            self.reader.start()
            self._send(json.dumps(dict(self.config, buffer=self.block.name), allow_nan=False))
            return self
        except BaseException:
            self.close(abort=True)
            raise

    def _pump(self):
        try:
            for line in self.proc.stdout:
                if line.startswith("GNM_RENDER "):
                    self.reply.put(json.loads(line[11:]))
                else:
                    self.tail.append(line.strip()[-180:])
        finally:
            self.reply.put(None)

    def _send(self, line):
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise RenderError("无法向精渲进程提交任务") from exc

    def wait(self, event, heartbeat):
        until = time.monotonic() + 240
        pct = 0
        while True:
            heartbeat(pct)
            try:
                message = self.reply.get(timeout=.10)
            except queue.Empty:
                if time.monotonic() >= until:
                    raise RenderError("精渲长时间无响应，可降低采样或更换精渲设备")
                continue
            if message is None:
                raise RenderError("精渲进程提前结束。" + " ".join(self.tail)[-270:])
            if "failed" in message:
                raise RenderError("精渲未能完成。" + message["failed"])
            if event in message:
                return message
            if "progress" in message:
                pct = int(message["progress"])
                until = time.monotonic() + 240

    def frame(self, vertices, faces, k, heartbeat):
        from gnmstudio.render import _normals
        v, f = np.ascontiguousarray(vertices, np.float32), np.ascontiguousarray(faces, np.uint32)
        if (v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or
                not len(v) or not len(f) or f.max() >= len(v) or not np.isfinite(v).all() or
                k.shape != (3, 3) or not np.isfinite(k).all() or abs(np.linalg.det(k)) < 1.e-10):
            raise ValueError("当前网格或相机矩阵无效")
        normals = _normals(v, f, compiled=False).astype(np.float32)
        np.savez(self.scratch/"mesh.npz", v=v, f=f, k=k, ns=normals)
        self._send("frame")
        self.wait("frame", heartbeat)
        return self.image

    def close(self, abort=False):
        try:
            if self.proc is not None:
                if abort and self.proc.poll() is None:
                    self.proc.terminate()
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
                if self.reader is not None and self.reader.is_alive():
                    self.reader.join(timeout=5)
                self.proc.stdout.close()
        finally:
            if self.block is not None:
                self.image = None
                self.block.close()
                self.block.unlink()
                self.block = None

    def __exit__(self, typ, *args):
        self.close(abort=typ is not None)


def projection(take, i, width, height):
    scale = min(width/take.width, height/take.height)
    a = np.array([[scale, 0, (width - take.width*scale)/2],
                  [0, scale, (height - take.height*scale)/2],
                  [0, 0, 1]], np.float32)
    return a @ take.K[i]


def display(img, transparent=False):
    """Convert linear premultiplied radiance to display sRGB with straight PNG alpha."""
    height, width = img.shape[:2]
    out = np.empty((height, width, 4 if transparent else 3), np.uint8)
    # Limit transient arrays to a few rows, even for a full UHD still.
    for start in range(0, height, 96):
        sl = slice(start, start+96)
        rgba = img[sl]
        alpha = np.clip(rgba[:,:,3:], 0, 1)
        x = np.maximum(rgba[:,:,:3], 0) / np.maximum(alpha, 1.e-8)
        x = x * (1.55 / (1 + 1.25*x))
        if transparent:
            out[sl,:,3:] = np.rint(alpha*255).astype(np.uint8)
        else:
            y = np.arange(start, start+len(rgba), dtype=np.float32)[:,None,None] / max(height-1, 1)
            bg = np.array([.051, .069, .092], np.float32) * (1.28-.85*y)
            x = x*alpha + bg*(1-alpha)
        srgb = np.where(x < .0031308, x*12.92, 1.055*np.power(x, 1/2.4)-.055)
        out[sl,:,:3] = np.rint(np.clip(srgb, 0, 1)*255).astype(np.uint8)
    return out

def render(export, folder, progress):
    from PIL import Image
    from desktop import workflow as wf
    take, state = export.take, export.state
    opt = options(state.get("quality_render"))
    single = export.fmt == STILL
    movie = export.fmt == MOVIE
    first, last = (export.current, export.current) if single else (export.first, export.last)
    if not np.all(take.valid[first:last+1]):
        raise ValueError("精渲选段有无效帧，请先补齐短缺口或调整选段")
    width, height = wf.SIZES[state["size"]]
    width, height = width or take.width, height or take.height
    if not (min(width, height) > 0 and width*height <= MAX_PIXELS):
        raise ValueError("精渲支持最高 4K 画幅，请在输出面板中降低分辨率")
    audio = bool(movie and export.media is not None and export.media.video and state.get("audio", True))
    if audio:
        export.media.verify_video_file(progress=progress)
        export.media.verify_timing(take, export.offset)
    clock = wf.movie_clock(take, first, last) if movie else None
    root = runtime()
    progress(0, 1, "正在检查本地精渲组件")
    verify(root, progress)
    cache = ROOT/"data/cache/quality" if (ROOT/"runtime/python312._pth").exists() else (
        Path(os.environ.get("GNM_RENDER_CACHE") or tempfile.gettempdir())/"gnm-render")
    config = dict(size=[width, height], color=MATERIALS[opt["material"]][1], spp=opt["spp"],
                  threads=max(1, min(32, int(export.engine.threads))), light=float(state.get("light", -42)),
                  exr=opt["exr"] and single)
    result = dict(**opt, size=config["size"], light=config["light"], linear_exr=config["exr"],
                  png_alpha="straight" if not movie else None, requested_audio=audio, max_depth=3)
    if config["exr"]:
        result["exr_alpha"] = "premultiplied"
    total = last-first+1
    writer = None
    session = None
    with tempfile.TemporaryDirectory(prefix=".render-", dir=folder) as name, ExitStack() as stack:
        scratch = Path(name).resolve()
        try:
            for ordinal, index in enumerate(range(first, last+1)):
                def tick(pct, label="Mitsuba 精渲"):
                    progress(ordinal*100+pct, total*100,
                             f"{label}  ·  {ordinal+1}/{total}  ·  {pct}%")
                tick(0)
                v, f = export.engine.mesh(take, index=index, **export.camera(index))
                k = projection(take, index, width, height)
                if session is None:
                    devices = ("cuda", "llvm") if opt["backend"] == "auto" else (opt["backend"],)
                    for device in devices:
                        def starting(pct):
                            tick(pct, DEVICES[device]+"  ·  初始化")
                        try:
                            with ExitStack() as trial:
                                session = trial.enter_context(Session(root, scratch, cache,
                                                                      dict(config, backend=device)))
                                ready = session.wait("ready", starting)
                                raw = session.frame(v, f, k, tick)
                                stack.enter_context(trial.pop_all())
                            result.update(actual=ready["ready"], mitsuba=ready["mitsuba"], drjit=ready["drjit"])
                            break
                        except RenderError as exc:
                            if device == devices[-1]:
                                raise RenderError(DEVICES[device]+" · "+str(exc)+
                                                  "。可改用其他精渲设备或常规导出") from exc
                            result["fallback"] = "CUDA → LLVM"
                            tick(0, "显卡不可用，正在切换 CPU")
                else:
                    raw = session.frame(v, f, k, tick)
                tick(100, DEVICES[result["actual"]]+"  ·  正在写入")
                if movie:
                    if writer is None:
                        writer = export.movie_writer(folder, width, height, clock, progress)
                    writer.add(display(raw))
                else:
                    stem = "transparent" if single else f"frame_{index + export.offset + 1:06d}"
                    Image.fromarray(display(raw, True)).save(folder/(stem+".png"))
                    if single:
                        Image.fromarray(display(raw)).save(folder/"preview.png")
                        if config["exr"]:
                            shutil.move(str(scratch/"beauty.exr"), str(folder/"beauty.exr"))
                del raw
        except BaseException:
            if writer is not None:
                writer.finish(cancel=True)
            raise
        if writer is not None:
            writer.finish()
    return result
