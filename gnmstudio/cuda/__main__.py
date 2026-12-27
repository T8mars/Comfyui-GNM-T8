"""Offline CUDA diagnostic. Run python -m gnmstudio.cuda from the package root."""
from __future__ import annotations

import argparse
import ctypes as ct
import json
from pathlib import Path
import platform
import sys

from . import _library
from ._native import library_paths
from .tensor import _load_library


def driver_info():
    # Never load a driver or touch a CUDA context at ComfyUI discovery time.
    try:
        driver = (ct.WinDLL("nvcuda.dll", winmode=0x800) if sys.platform == "win32"
                  else ct.CDLL("libcuda.so.1"))
    except OSError as exc:
        raise RuntimeError("未找到 NVIDIA 驱动。请检查 nvidia-smi 和容器 GPU 挂载。") from exc

    def checked(name, *args):
        code = getattr(driver, name)(*args)
        if code:
            raise RuntimeError(f"{name} 返回 {code}。请检查驱动、CUDA_VISIBLE_DEVICES 和 GPU 权限。")

    checked("cuInit", 0)
    version, count = ct.c_int(), ct.c_int()
    checked("cuDriverGetVersion", ct.byref(version))
    checked("cuDeviceGetCount", ct.byref(count))
    if not count.value:
        raise RuntimeError("当前进程没有可见的 NVIDIA 显卡。")
    devices = []
    for index in range(count.value):
        device, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        name = ct.create_string_buffer(256)
        checked("cuDeviceGet", ct.byref(device), index)
        checked("cuDeviceGetName", name, len(name), device)
        checked("cuDeviceComputeCapability", ct.byref(major), ct.byref(minor), device)
        devices.append(dict(index=index, name=name.value.decode("utf-8", "replace"),
                            sm=10 * major.value + minor.value))
    return dict(driver_api=version.value, devices=devices)


def predict(roots, image, device, compare_cpu=False, portable_crops=False):
    import numpy as np
    from PIL import Image
    from ..api import Engine
    from .. import assets, aux_assets

    if image is None:
        home = Path(__file__).resolve().parents[2]
        image = next((p for p in (home / "examples/Workflow-Media/素材/portrait.png",
                                  home / "data/projects/First-Take/portrait.jpg") if p.is_file()), None)
        if image is None:
            raise ValueError("未找到示例照片，请用 --image 指定一张正面照。")
    with Image.open(image) as fp:
        frame = np.asarray(fp.convert("RGB"))
    # Check the small detector before reserving any model or GPU memory.
    # The packaged example uses automatic face selection like workflow 01.
    try:
        aux_assets.locate(assets.roots_of(roots), "yunet")
        for key in ("small", "gmr", "head"):
            assets.resolve(roots, key)
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"基础模型不完整。请检查 --models 下的 v4_0 和 opencv/yunet。{exc}") from exc
    engine = Engine(roots, device=device, threads=4, portable_crops=portable_crops)
    try:
        _, take = engine.analyze([frame], mode="batch")
        if not take.valid.all() or not all(np.isfinite(v).all() for v in (
                take.identity, take.expression, take.rotations, take.translation)):
            raise RuntimeError("样片未得到有效头部，请检查原片及本地模型。")
        tensor = take.meta.get("tensor_core", {})
        if device.startswith("tensor") and not tensor.get("active"):
            raise RuntimeError(tensor.get("fallback_reason") or "Tensor Core 已回退，请改用 cuda。")
        backend = "CUDA Tensor Core" if device == "tensor" else "CUDA FP32"
        if take.meta.get("prediction") != backend:
            raise RuntimeError("本次预测未在所选 CUDA 后端执行。")
        result = dict(prediction=backend, tracking=take.meta.get("tracking"),
                      portable_crops=take.meta.get("portable_crops", False),
                      fused_graph=take.meta.get("cuda_fused_graph", False),
                      tensor_checks=tensor.get("checks", 0), valid_frames=int(take.valid.sum()))
    finally:
        engine.close()
    if compare_cpu:
        # Keep peak use low on shared GPU hosts. Do not retain the CUDA
        # engine or its weights while initializing the reference engine.
        del engine
        reference = Engine(roots, device="cpu", threads=4, portable_crops=portable_crops)
        try:
            _, cpu = reference.analyze([frame], mode="batch")
            if not cpu.valid.all() or cpu.meta.get("prediction") != "LiteRT CPU":
                raise RuntimeError("无法取得有效的 CPU 参考结果。")
            delta = {}
            for key in ("identity", "expression", "rotations", "translation", "K", "points", "boxes"):
                left = np.asarray(getattr(take, key), dtype=np.float64)
                right = np.asarray(getattr(cpu, key), dtype=np.float64)
                if left.shape != right.shape or not left.size or not np.isfinite(left - right).all():
                    raise RuntimeError(f"CPU 与 GPU 结果无法比较，请检查 {key}。")
                delta[key] = float(np.max(np.abs(left - right)))
            result["cpu_max_abs"] = delta
        finally:
            reference.close()
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--library-only", action="store_true", help="只检查动态库，不要求 GPU")
    group.add_argument("--models", type=Path, help="本地模型根目录（含 v4_0 和 opencv/yunet），实测一帧，不下载文件")
    cli.add_argument("--image", type=Path, help="自选图片，默认使用随包样片")
    cli.add_argument("--device", choices=("cuda", "cuda_base", "tensor", "tensor_exact"), default="cuda")
    cli.add_argument("--compare-cpu", action="store_true", help="释放 GPU 模型后再用 CPU 实测，报告各项最大绝对差")
    cli.add_argument("--portable-crops", action="store_true", help="使用跨平台裁剪对齐自动跟踪框")
    args = cli.parse_args(argv)
    if args.portable_crops and not args.models:
        cli.error("--portable-crops 需配合 --models 使用")
    if args.compare_cpu and not args.models:
        cli.error("--compare-cpu 需配合 --models 使用")
    if args.image and not args.models:
        cli.error("--image 需配合 --models 使用")
    report = dict(system=sys.platform, machine=platform.machine(),
                  python=platform.python_version(), inference=None)
    try:
        _library()
        _load_library()
        report["libraries"] = [p.name for p in library_paths()]
        if not args.library_only:
            report.update(driver_info())
        if args.models:
            report["inference"] = predict(args.models, args.image, args.device, args.compare_cpu, args.portable_crops)
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError, MemoryError) as exc:
        report["error"] = str(exc)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int("error" in report)


if __name__ == "__main__":
    raise SystemExit(main())
