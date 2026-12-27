"""Rebuild the bundled Linux x86_64 CUDA libraries from the checked-in kernels.

Use CUDA Toolkit 12.8 and GCC on Linux. The binaries use static cudart, no
PyTorch or Python C ABI, and never need compilation at node import time.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gnmstudio" / "cuda"
DEFAULT = SRC / "linux_x86_64"
FP32_TARGETS = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120", "compute_80")
SYMBOLS = ("gnm_error", "gnm_create_v2", "gnm_select", "gnm_run", "gnm_destroy")
TENSOR_SYMBOLS = ("gnm_tensor_supported", "gnm_tensor_create_v2", "gnm_tensor_select",
                  "gnm_tensor_bytes", "gnm_tensor_run", "gnm_tensor_restore", "gnm_tensor_destroy")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_one(compiler, stage, *, tensor, sysroot=None):
    name = "gnm_tensor" if tensor else "gnm_cuda"
    source = "tensor_kernels.cu" if tensor else "kernels.cu"
    library = stage / (name + ".so")
    flags = ["-O3", "-std=c++17", "--shared", "--cudart", "static",
             "-Xcompiler", "-fPIC,-fvisibility=hidden", "-Xlinker", "-Bsymbolic-functions"]
    if sysroot is not None:
        # Only affect this build. Use a matching x86_64 sysroot for a lower
        # glibc baseline than the workstation's. Never bundle system libraries.
        sysroot = Path(sysroot).resolve(strict=True)
        if not (sysroot / "usr/lib64/libc.so").is_file() or not (sysroot / "lib64/libc.so.6").is_file():
            raise ValueError("Expected a complete x86_64 lib64 development sysroot")
        flags += [f"-Xcompiler=--sysroot={sysroot}", f"-Xlinker=--sysroot={sysroot}",
                  f"-L{sysroot}/usr/lib64", f"-L{sysroot}/lib64"]
    if not tensor:
        for arch in FP32_TARGETS:
            if arch == "sm_120":
                continue
            # SM 8.x and later can all use the same conservative FP32 path.
            # Keep the SM 12.0 build identical to the Windows kernel target.
            major = "75" if arch == "sm_75" else "80"
            flags.extend(["-gencode", f"arch=compute_{major},code={arch}"])
    flags.extend(["-gencode", "arch=compute_120,code=sm_120"])
    env = dict(os.environ, TMPDIR=str(stage), TEMP=str(stage), TMP=str(stage))
    subprocess.run([compiler, *flags, "-o", library.name, str(SRC / source)],
                   cwd=stage, env=env, check=True)
    raw = library.read_bytes()
    if not raw.startswith(b"\x7fELF\x02\x01") or raw[16:20] != b"\x03\x00\x3e\x00":
        raise ValueError(f"{library.name} is not an x86_64 shared library")
    # The driver is not required to check the exported C ABI.
    handle = ctypes.CDLL(str(library))
    for symbol in SYMBOLS + (TENSOR_SYMBOLS if tensor else ()):
        getattr(handle, symbol)
    return library


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", "ascii")


def build(dest=DEFAULT, *, mode="both", sysroot=None):
    if sys.platform != "linux" or platform.machine() not in ("x86_64", "amd64"):
        raise SystemExit("Run this build on Linux x86_64.")
    nvcc = shutil.which("nvcc")
    if not nvcc or "release 12.8," not in subprocess.check_output([nvcc, "--version"], text=True):
        raise SystemExit("Build with CUDA Toolkit 12.8 (nvcc). NVIDIA drivers alone suffice for inference.")
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    files = ("kernels.cu", "exact_ops.cuh", "tensor_kernels.cu")
    hashes = {k: digest(SRC / k) for k in files}
    with tempfile.TemporaryDirectory(dir=dest) as work:
        stage = Path(work)
        output = []
        if mode != "tensor":
            stock = compile_one(nvcc, stage, tensor=False, sysroot=sysroot)
            base = dict(abi=4, sha256=digest(stock), targets=FP32_TARGETS,
                        source_sha256=hashes["kernels.cu"], cuda="12.8")
            save(stage / "runtime.json", base)
            output.extend((stock, stage / "runtime.json"))
        else:
            stock = dest / "gnm_cuda.so"
            base = json.loads((dest / "runtime.json").read_text("ascii"))
            if (base.get("abi") != 4 or base.get("sha256") != digest(stock)
                    or base.get("source_sha256") != hashes["kernels.cu"]):
                raise ValueError("Rebuild the matching Linux FP32 library first.")
        if mode != "fp32":
            accelerator = compile_one(nvcc, stage, tensor=True, sysroot=sysroot)
            save(stage / "tensor_runtime.json", dict(
                abi=2, fp32_abi=4, target="sm_120", sha256=digest(accelerator),
                fp32_graph_abi=1, fp32_graph_sha256=hashes["exact_ops.cuh"],
                fp32_sha256=base["sha256"], source_sha256=hashes["tensor_kernels.cu"],
                base_source_sha256=hashes["kernels.cu"], cuda="12.8"))
            output.extend((accelerator, stage / "tensor_runtime.json"))
        if digest(stock) != base["sha256"] or any(digest(SRC / k) != hashes[k] for k in files):
            raise RuntimeError("The library or kernel sources changed while building")
        for item in output:
            print(item.name, digest(item), flush=True)
            item.replace(dest / item.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--mode", choices=("both", "fp32", "tensor"), default="both")
    parser.add_argument("--sysroot", type=Path, help="Optional x86_64 development sysroot with lib64")
    args = parser.parse_args()
    build(args.output, mode=args.mode, sysroot=args.sysroot)
