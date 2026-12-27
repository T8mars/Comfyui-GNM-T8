"""Resolve only bundled, verified libraries for the current process ABI."""
from __future__ import annotations

import ctypes as ct
import json
import platform
from pathlib import Path
import sys

from .. import assets


def target(system, machine, pointer_bytes):
    if pointer_bytes == 8 and machine.casefold() in ("amd64", "x86_64"):
        if system == "win32":
            return "", ".dll"
        if system == "linux":
            return "linux_x86_64", ".so"
    raise RuntimeError("内置 CUDA 计算库支持 Windows x64 和 Linux x86_64，请切换 CPU 或自动模式。")


def library_paths():
    subdir, suffix = target(sys.platform, platform.machine(), ct.sizeof(ct.c_void_p))
    folder = Path(__file__).resolve().parent / subdir
    return folder / ("gnm_cuda" + suffix), folder / ("gnm_tensor" + suffix)


def verified_library(*, tensor=False):
    stock, accelerator = library_paths()
    path = accelerator if tensor else stock
    manifest = path.with_name("tensor_runtime.json" if tensor else "runtime.json")
    try:
        if path.is_symlink() or manifest.is_symlink() or path.parent.is_symlink():
            raise ValueError("Unexpected link")
        spec = json.loads(manifest.read_text("ascii"))
        if (not isinstance(spec, dict) or spec.get("abi") != (2 if tensor else 4)
                or spec.get("sha256") != assets.digest(assets.signature(path))):
            raise ValueError("ABI or checksum mismatch")
        if tensor and (spec.get("fp32_graph_abi") != 1 or spec.get("fp32_abi") != 4
                       or spec.get("target") != "sm_120" or stock.is_symlink()
                       or spec.get("fp32_sha256") != assets.digest(assets.signature(stock))):
            raise ValueError("Mismatched FP32 library")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"CUDA 组件 {path.name} 缺失或校验未通过，请重新解压同一版本的完整节点包或程序包。") from exc
    try:
        # Absolute filenames and RTLD_LOCAL keep both ABI 4 implementations
        # private. Never modify LD_LIBRARY_PATH, PATH, or Torch's CUDA flags.
        return ct.CDLL(str(path))
    except OSError as exc:
        hint = ("请检查 Linux x86_64、glibc 和目录的可执行挂载权限。"
                if path.suffix == ".so" else "请检查 Windows x64 环境。")
        raise RuntimeError(f"无法加载 {path.name}。{hint} {exc}") from exc
