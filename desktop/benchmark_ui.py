"""Offline device comparison. Keep staged settings separate from the open project."""
from __future__ import annotations

from gnmstudio._files import file_digest
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

from desktop import components as ui
from desktop import workflow as wf


def sample(path, progress, *, tensor=False):
    """Use only the bundled First-Take sample, never the current project or export."""
    progress(0, 1, "检查内置样片")
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError("缺少内置样片 First-Take/source.mp4。请从原始发行包恢复示例文件。")
    if path.stat().st_size != 1710662:
        raise ValueError("内置样片内容已更换。请从原始发行包恢复 First-Take/source.mp4。")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != "75d87c26d254b01d97f1e5d3c313f2bf386da7d0c2dcc773fb77ab09ff2ed655":
        raise ValueError("内置样片内容已更换。为便于比较，请从原始发行包恢复 First-Take/source.mp4。")
    media = wf.Media([path], progress=progress)
    try:
        images = []
        for i in (range(84, 116) if tensor else range(96, 104)):
            progress(0, 1, f"读取示例第 {i+1} 帧")
            images.append(media[i].copy())
        return images, media.fps
    finally:
        media.close()


def start(studio, settings_dialog, pending, root):
    if studio.busy or studio.previewing or studio.closing:
        studio.status("请等待当前任务或预览结束", True)
        return
    if studio.body_open():
        messagebox.showerror("本机测速", "身体摆姿正在使用模型，请关闭该窗口后再测速。", parent=settings_dialog)
        return
    directory = pending["model"].strip()
    try:
        models = (root / directory).resolve()
        if not directory or not models.is_dir():
            raise ValueError("模型目录不存在，请检查路径。测速不会联网下载模型。")
        threads = int(pending["threads"])
    except (OSError, ValueError) as error:
        messagebox.showerror("本机测速", str(error), parent=settings_dialog)
        return
    mode = wf.DEVICES.get(pending["device"])
    tensor = mode in ("tensor", "tensor_exact")
    if tensor:
        name = "Tensor Core 逐帧核验" if mode == "tensor_exact" else "Tensor Core 加速"
        text = (f"只读内置样片第 85–116 帧。对比 CUDA FP32 与{name}。"
                "每种模式都计入跟踪和精度保护的耗时。\n")
    else:
        name = "基础 CUDA FP32" if mode == "cuda_base" else "CUDA"
        text = f"只读取内置样片第 97–104 帧。对比 CPU 和 {name}。\n"
    text += ("使用当前填写的模型目录和线程数。快速定位、常规内存。每种模式首次运行一次，热运行三次。\n\n"
             "测速前会释放本工作室的计算缓存，保留工程和当前画面。"
             "全程离线，设置不会自动保存。可用底部的「取消」停止。\n\n现在开始吗？")
    if not messagebox.askyesno("本机测速", text, parent=settings_dialog):
        return
    # askyesno runs a nested event loop. A pending preview may have started.
    if studio.busy or studio.previewing or studio.closing or studio.body_open():
        studio.status("当前模型正在使用，请等待结束或关闭身体摆姿窗口后再测速", True)
        return
    source = Path(studio.demo_path).with_name("source.mp4")
    settings_dialog.destroy()
    if studio.preview_job is not None:
        studio.root.after_cancel(studio.preview_job)
    studio.preview_job, studio.preview_wanted = None, False
    def run(progress):
        studio.apply_cache()
        images, fps = sample(source, progress, tensor=tensor)
        progress(0, 1, "准备独立测速")
        if studio.engine is not None:
            studio.engine.close()
        studio.engine = studio.curve_cache = studio.edit_cache = None
        if studio.media is not None:
            studio.media.clear_cache()
        if tensor:
            return studio.api.benchmark_tensor(str(models), images, fps=fps, threads=threads,
                                               progress=progress, exact=mode == "tensor_exact")
        options = {"standard": True} if mode == "cuda_base" else {}
        return studio.api.benchmark_device(str(models), images, fps=fps, threads=threads, progress=progress, **options)
    def done(data):
        if not studio.closing:
            (tensor_result if tensor else result)(studio, data, pending)
    studio.submit("本机测速", run, done, on_abort=lambda: studio.settings(pending))


def result(studio, data, pending):
    pop = studio.dialog("本机测速")
    pop.benchmark = data
    cuda = data.get("cuda_hot_s") is not None
    choice = "CUDA" if data["recommended"] == "cuda" and cuda else "CPU"
    standard = data.get("standard_cuda", False)
    name = "基础 CUDA" if standard else "CUDA"
    width = ui.pixels(pop, 482)
    title = tk.Frame(pop, bg=ui.PANEL)
    title.pack(fill="x")
    ui.label(title, "本机测速", size=13, bold=True).pack(side="left")
    ui.label(title, "建议使用 "+(name if choice=="CUDA" else choice), size=11, bold=True, fg=ui.ACCENT).pack(side="right")
    ui.label(pop, f"内置双镜头样片   ·   第 97–104 帧   ·   快速定位   ·   常规内存   ·   {data['threads']} 线程",
             fg=ui.SUB, size=8).pack(fill="x", pady=(4, 10))
    table = tk.Frame(pop, bg=ui.BG, padx=8, pady=7)
    table.pack(fill="x")
    table.columnconfigure((0, 1, 2, 3), weight=1)
    for col, text in enumerate(("推理设备", "首次耗时", "热运行中位", "相对 CPU")):
        ui.label(table, text, fg=ui.SUB, size=8).grid(row=0, column=col, sticky="w", padx=6, pady=(0, 4))
    def value(key, unit, places):
        item = data.get(key)
        if item is None:
            return "—"
        text = f"{item:.{places}f}"
        if item != 0 and float(text) == 0:
            text = f"{item:.3g}"
        return text+unit
    for row, device in enumerate(("cpu", "cuda"), 1):
        times = data.get("times_s", {}).get(device, ())
        columns = (name if device == "cuda" else "CPU", value(device+"_cold_s", " 秒", 3),
                   value(device+"_hot_s", " 秒", 3), "1.00×" if device == "cpu" else value("speedup", "×", 2))
        for col, text in enumerate(columns):
            cell = ui.label(table, text, fg=ui.ACCENT if col == 3 and row == 2 else ui.TEXT)
            cell.grid(row=row, column=col, sticky="w", padx=6, pady=4)
            if times:
                ui.tooltip(cell, "各轮耗时（秒）  " + " / ".join(f"{t:.4f}" for t in times))
    ui.label(pop, "每种设备热运行三次。首次包含模型加载。样片解码、渲染和质量核对另计。",
             fg=ui.SUB, size=8).pack(fill="x", pady=(6, 8))
    ui.label(pop, "数值对照", bold=True).pack(fill="x")
    compare = tk.Frame(pop, bg=ui.PANEL)
    compare.pack(fill="x")
    peaks = data.get("peaks_checked", 0)
    delta = value("peak_shift", " 帧", 0) if peaks else "—"
    rows = (("CPU 有效帧", f"{data['valid']} / {data['frames']}"),
            ("两端可比帧", str(data.get("aligned", 0)) if cuda else "—"),
            ("顶点最大距离", value("vertex_max_mm", " mm", 6)),
            ("OpenXR 最大差", value("openxr_max", "", 7)),
            ("眼口峰值偏移", delta),
            ("核对峰值数", str(peaks) if cuda else "—"))
    compare.columnconfigure((1, 3), weight=1)
    for i, (metric, number) in enumerate(rows):
        r, c = i//2, i%2*2
        ui.label(compare, metric, fg=ui.SUB).grid(row=r, column=c, sticky="w", pady=3, padx=(0, 8))
        ui.label(compare, number).grid(row=r, column=c+1, sticky="w", pady=3)
    if cuda:
        same = "一致" if data.get("observations_match") else "有差异"
        repeat = "一致" if data.get("repeatable") else "有差异"
        ui.label(pop, f"定位、相机与时序{same}   ·   同设备重复结果{repeat}   ·   平坦曲线不计峰值",
                 fg=ui.SUB, size=8).pack(fill="x", pady=(4, 0))
    ui.line(pop, 8)
    reason = " ".join(str(data.get("reason", "")).split())
    explanation = ui.label(pop, reason if len(reason) <= 156 else reason[:153]+"…", wraplength=width,
                           fg=ui.ACCENT if choice == "CUDA" else ui.WARN, justify="left")
    explanation.pack(fill="x", pady=(0, 4))
    if len(reason) > 156:
        ui.tooltip(explanation, reason)
    ui.label(pop, "只代表本次样片表现。选择设备后请在「模型与设置」中确认保存。",
             fg=ui.SUB, size=8).pack(fill="x", pady=(0, 10))
    def back(device=None):
        pop.destroy()
        if device is not None:
            pending["device"] = next(k for k, value in wf.DEVICES.items() if value == device)
        studio.settings(pending)
    pop.bind("<Escape>", lambda _e: back())
    pop.protocol("WM_DELETE_WINDOW", back)
    ui.button(pop, "返回设置", back, "subtle").pack(side="left")
    select = ui.button(pop, "选择 "+name, lambda: back("cuda_base" if standard else "cuda"), "primary" if choice == "CUDA" else "normal")
    select.pack(side="right")
    ui.enabled(select, cuda)
    ui.button(pop, "选择 CPU", lambda: back("cpu"), "primary" if choice == "CPU" else "normal").pack(
        side="right", padx=7)


def tensor_result(studio, data, pending):
    """Keep measured results separate from choices. Settings still require Save."""
    from statistics import median
    pop = studio.dialog("本机测速")
    pop.benchmark = data
    mode = data["requested"]
    exact = mode == "tensor_exact"
    good = data["within_limits"] and not data.get("fallback")
    width = ui.pixels(pop, 496)
    header = tk.Frame(pop, bg=ui.PANEL)
    header.pack(fill="x")
    ui.label(header, "Tensor Core 与 CUDA FP32", size=13, bold=True).pack(side="left")
    badge = "已回退" if data.get("fallback") else "精度检查通过" if good else "建议使用 FP32"
    ui.label(header, badge, fg=ui.ACCENT if good else ui.WARN, bold=True).pack(side="right")
    ui.label(pop, f"内置双镜头样片   ·   第 85–116 帧   ·   常规内存   ·   {data['threads']} 线程",
             fg=ui.SUB, size=8).pack(fill="x", pady=(3, 9))
    table = tk.Frame(pop, bg=ui.BG, padx=7, pady=7)
    table.pack(fill="x")
    table.columnconfigure((0, 1, 2, 3), weight=1)
    for j, title in enumerate(("模式", "首次", "热中位", "相对 FP32 吞吐")):
        ui.label(table, title, fg=ui.SUB, size=8).grid(row=0, column=j, sticky="w", padx=7)
    for i, key in enumerate(("cuda", mode), 1):
        values = data["times_s"][key]
        ratio = data["speedup"]
        row = (("CUDA FP32" if key=="cuda" else "逐帧核验" if exact else "Tensor Core"),
               f"{values[0]:.3f} 秒", f"{median(values[1:]):.3f} 秒",
               "1.00×" if i == 1 else f"{ratio:.2f}×" if ratio is not None else "—")
        for j, v in enumerate(row):
            cell = ui.label(table, v, fg=ui.ACCENT if j==3 and i==2 else ui.TEXT)
            cell.grid(row=i, column=j, sticky="w", padx=7, pady=4)
            ui.tooltip(cell, "每轮耗时（秒）  " + " / ".join(f"{t:.4f}" for t in values))
    ui.label(pop, "热运行各三轮，包含定位和精度核验。样片解码与结果对照另计。",
             fg=ui.SUB, size=8).pack(fill="x", pady=(5, 9))
    info = data["tensor_runs"][0]
    ui.label(pop, "首轮结果与实际计算方式", bold=True).pack(fill="x")
    ui.label(pop, f"保留 Tensor Core {info['tensor_frames']} 帧   ·   保留 FP32 {info['fp32_frames']} 帧"
             f"   ·   对照 {info['checks']} 帧", fg=ui.SUB).pack(fill="x", pady=3)
    if data["aligned"]:
        ui.label(pop, f"顶点最大差 {data['vertex_max_mm']:.6f} mm   ·   OpenXR 最大差 {data['openxr_max']:.8f}").pack(fill="x")
    shift = f"{data['peak_shift']} 帧" if data.get("peaks_checked") else "—"
    same = "是" if data["identical"] else "否"
    ui.label(pop, f"12 组数组逐值相同   {same}      ·      眼口峰值最大偏移   {shift}").pack(fill="x", pady=3)
    if exact:
        ui.label(pop, f"原始输出有差异 {info['different_checks']} 帧。逐帧核验会保留精确值。",
                 fg=ui.SUB, size=8).pack(fill="x")
    ui.line(pop, 8)
    reason = " ".join(str(data["reason"]).split())
    explain = ui.label(pop, reason[:175], fg=ui.ACCENT if good else ui.WARN, wraplength=width, justify="left")
    explain.pack(fill="x")
    ui.tooltip(explain, reason)
    ui.label(pop, "仅代表当前样片。返回设置后仍需手动保存。", fg=ui.SUB, size=8).pack(fill="x", pady=(4, 10))
    def back(choice=None):
        pop.destroy()
        if choice:
            pending["device"] = next(k for k, v in wf.DEVICES.items() if v == choice)
        studio.settings(pending)
    pop.bind("<Escape>", lambda _e: back())
    pop.protocol("WM_DELETE_WINDOW", back)
    ui.button(pop, "返回设置", back, "subtle").pack(side="left")
    action = ui.button(pop, "选择逐帧核验" if exact else "选择 Tensor Core", lambda: back(mode),
                       "primary" if data["recommended"] == mode else "normal")
    action.pack(side="right")
    ui.enabled(action, good)
    ui.button(pop, "选择 CUDA", lambda: back("cuda"),
              "primary" if data["recommended"] == "cuda" else "normal").pack(side="right", padx=7)
