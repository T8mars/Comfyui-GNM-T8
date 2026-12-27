"""Modeless video-to-Body editor. Tk owns controls, one worker owns heavy I/O and rendering."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from desktop import components as ui
from desktop import body_capture, body_depth
from desktop.body import return_focus
from desktop.body_stage import MOVIE, Stage, stamp
from gnmstudio import body_glb
from gnmstudio.body_motion import Motion

_SMOOTHING = {"关闭": 0, "轻微": 1, "标准": 2, "较强": 4, "强": 6}
_TRANSFER_HELP = "取回一帧，在身体摆姿中调整。\n返回此处写回该帧的关节旋转。"


def _capture(model, base, texture, source, first, last, radius, stable, progress, *,
             depth_mode='auto', focal_px=None, model_roots=()):
    signature = stamp(source)
    take = body_capture.analyze(source, model, base, first=first, last=last, radius=radius,
                                stabilize=stable, depth_mode=depth_mode, focal_px=focal_px, progress=progress,
                                assets=model_roots)
    if signature != stamp(source):
        raise ValueError("分析期间原片发生变化，请重新选择")
    return Stage(model, base, texture, take, (source, signature))


def _open(model, texture, path, progress):
    motion = Motion.load(path, progress)
    return Stage(model, motion.pose(0), texture, motion)


def _progress(messages, cancel):
    last = 0.
    def report(done, total, text):
        nonlocal last
        if cancel.is_set():
            raise InterruptedError("任务已取消")
        now = time.monotonic()
        if done in (0, total) or now - last >= .05:
            messages.put((done, max(total, 1), text))
            last = now
    return report


class MotionEditor:
    def __init__(self, parent):
        self.parent = parent
        self.model = parent.model
        win = self.win = tk.Toplevel(parent.win, bg=ui.BG)
        win.title("GNM Studio   /   视频动作")
        width = min(ui.pixels(win, 1180), max(740, win.winfo_screenwidth() - 48))
        height = min(ui.pixels(win, 770), max(460, win.winfo_screenheight() - 94))
        win.geometry(f"{width}x{height}")
        win.minsize(min(width, ui.pixels(win, 810)), min(height, ui.pixels(win, 535)))
        self.closed = self.changed = self.playing = False
        self.session = self.motion = self.path = self.last_output = None
        self.frame = self.first = self.last = 0
        self.history, self.future = [], []
        self._take_token = object()
        self._revision = self._saved_revision = object()
        self.inspector = None
        self.review = np.empty(0, int)
        self.screen = self.drag = self.render_job = self.operation = self.timer = None
        self.pending = False
        self.yaw, self.pitch, self.zoom = 0., 0., 1.
        self.all_buttons, self.take_buttons = [], []
        self.status = tk.StringVar(win)
        self.clip = tk.StringVar(win, "尚未选片")
        self.summary = tk.StringVar(win, "单人全身  ·  建议固定机位")
        self.position = tk.StringVar(win, "—")
        self.badge = tk.StringVar(win, "当前角色")
        self.selection = tk.StringVar(win, "按 Shift 拖动时间线可设置导出范围")
        self.transfer = tk.StringVar(win, _TRANSFER_HELP)
        self.view = tk.StringVar(win, "材质")
        self.modes = {"材质": "material", "白模": "clay", "法线": "normal", "线框": "wire"}
        self.speed = tk.StringVar(win, "1×")
        self.samples = {"原地挥手": MOVIE, "变焦与后退": MOVIE.with_name("Body-Zoom.mp4"),
                        "局部遮挡": MOVIE.with_name("Body-Occlusion.mp4")}
        self.exercise = tk.StringVar(win, "原地挥手")
        self.start_at = tk.StringVar(win, "1")
        self.end_at = tk.StringVar(win, "")
        self.strength = tk.StringVar(win, "标准")
        self.radii = _SMOOTHING.copy()
        self.depth_mode = tk.StringVar(win, next(iter(body_depth.MODES)))
        self.focal = tk.StringVar(win, "")
        self.steady = tk.BooleanVar(win, True)
        self.compare = tk.BooleanVar(win, True)
        self.overlay = tk.BooleanVar(win, True)
        self.skeleton = tk.BooleanVar(win, False)
        self.material = tk.StringVar(win, "运动服图集")
        self._layout()
        self.canvas.focus_set()
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Destroy>", lambda e: self.close(False, force=True) if e.widget == win else None)
        for key, cmd in (("<space>", self.toggle), ("<Left>", lambda: self.step(-1)),
                         ("<Right>", lambda: self.step(1)), ("<Home>", lambda: self.seek(self.first)),
                         ("<End>", lambda: self.seek(self.last)), ("<Control-s>", self.save),
                         ("<Control-o>", self.load), ("<Control-e>", self.export),
                         ("<Control-z>", self.undo), ("<Control-y>", self.redo), ("<Control-Shift-Z>", self.redo),
                         ("<Escape>", self.cancel)):
            win.bind(key, lambda e, command=cmd: self.key(e, command))
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gnm-body-motion")
        self._start(Stage, (self.model, parent.pose.copy(), parent.texture), self._ready,
                    "正在准备当前角色", cancellable=False)
        self.timer = win.after(15, self.poll)

    def action(self, parent, label, fn, style="normal", *, take=False, **opts):
        btn = ui.button(parent, label, fn, style, **opts)
        (self.take_buttons if take else self.all_buttons).append(btn)
        return btn

    def _layout(self):
        win = self.win
        header = tk.Frame(win, bg=ui.PANEL, pady=8)
        header.pack(fill="x")
        ui.label(header, "视频动作", size=12, bold=True).pack(side="left", padx=(14, 12))
        self.sample_box = ui.combo(header, self.exercise, self.samples, width=10)
        self.sample_box.pack(side="left", padx=(0, 3))
        self.all_buttons.append(self.sample_box)
        self.example_button = self.action(header, "试用示例", self.example, "accent",
                                           hint="使用当前角色分析选定示例。可试挥手、镜头拉近时后退或被遮住的手脚。")
        self.example_button.pack(side="left", padx=3)
        self.open_button = self.action(header, "打开动作", self.load, icon="folder",
                                        hint="打开已保存的身体动作 NPZ · Ctrl+O")
        self.open_button.pack(side="left", padx=3)
        self.export_button = self.action(header, "导出动画 GLB", self.export, "primary", take=True,
                                          icon="export", hint="选段骨骼动画，含当前颜色图集 · Ctrl+E")
        self.export_button.pack(side="right", padx=(3, 12))
        self.save_button = self.action(header, "保存动作", self.save, take=True, icon="save",
                                        hint="保存完整动作 NPZ，含所有关节和当前帧修改 · Ctrl+S")
        self.save_button.pack(side="right", padx=3)

        footer = tk.Frame(win, bg=ui.PANEL)
        footer.pack(side="bottom", fill="x", pady=(2, 0))
        self.cancel_button = ui.button(footer, "取消任务", self.cancel, "subtle", hint="停止分析或导出 · Esc")
        self.cancel_button.pack(side="right", padx=(3, 10), pady=3)
        self.progress = ttk.Progressbar(footer, maximum=1., length=ui.pixels(win, 130))
        self.progress.pack(side="right", padx=3)
        self.status_label = ui.label(footer, textvariable=self.status, width=1, fg=ui.ACCENT, padx=14)
        self.status_label.pack(fill="x", expand=True, pady=8)
        ui.tooltip(self.status_label, lambda: self.status.get())
        self.status_label.bind("<Button-1>", self.reveal)

        side = self.side = ui.ScrollArea(win)
        side.configure(width=ui.pixels(win, 290))
        side.pack_propagate(False)
        side.pack(side="right", fill="y", padx=(1, 0), pady=(2, 0))
        panel = side.body
        ui.label(panel, "视频分析", bold=True, size=10, fg=ui.ACCENT).pack(fill="x", pady=(2, 6))
        self.choose_button = self.action(panel, "选取全身视频", self.choose, icon="import",
                                          hint="建议只保留一人，手脚均在画面内")
        self.choose_button.pack(fill="x", pady=(0, 3))
        selected = ui.label(panel, textvariable=self.clip, fg=ui.SUB, size=8, width=1)
        selected.pack(fill="x", pady=3)
        ui.tooltip(selected, lambda: self.clip.get())
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x", pady=(2, 0))
        ui.label(row, "原片帧", fg=ui.SUB).pack(side="left", padx=(0, 8))
        self.start_entry = ui.entry(row, self.start_at, 7)
        self.start_entry.pack(side="left", fill="x", expand=True, ipady=2)
        ui.label(row, " 至 ", fg=ui.MUTED).pack(side="left", padx=2)
        self.end_entry = ui.entry(row, self.end_at, 7)
        self.end_entry.pack(side="left", fill="x", expand=True, ipady=2)
        self.all_buttons.extend((self.start_entry, self.end_entry))
        ui.label(panel, "从 1 开始，出点留空至片尾", fg=ui.MUTED, size=8).pack(fill="x", pady=(3, 6))
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x")
        ui.label(row, "关节平滑", fg=ui.SUB).pack(side="left", padx=(0, 8))
        self.smooth_box = ui.combo(row, self.strength, self.radii, width=7)
        self.smooth_box.pack(fill="x", expand=True)
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x", pady=(6, 0))
        ui.label(row, "相对深度", fg=ui.SUB).pack(side="left", padx=(0, 8))
        self.depth_box = ui.combo(row, self.depth_mode, body_depth.MODES, self._depth_controls, width=12)
        self.depth_box.pack(fill="x", expand=True)
        ui.tooltip(self.depth_box, "从骨段估计前后位移。有稳定背景时自动补偿平移、变焦和滚转。背景不清或大幅运动可关闭。")
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x", pady=(6, 0))
        ui.label(row, "焦距 px", fg=ui.SUB).pack(side="left", padx=(0, 9))
        self.focal_entry = ui.entry(row, self.focal, 8)
        self.focal_entry.pack(side="left", fill="x", expand=True, ipady=2)
        ui.label(row, "留空自动", size=8, fg=ui.MUTED).pack(side="right", padx=(6, 1))
        ui.tooltip(self.focal_entry, "可输入当前视频分辨率下的像素焦距。留空尝试自动标定，证据不足用画面长边。请勿填毫米值。")
        self.all_buttons.append(self.depth_box)
        check = ttk.Checkbutton(panel, text="原地动作自动稳脚", variable=self.steady)
        check.pack(anchor="w", pady=6)
        self.all_buttons.extend((self.smooth_box, check))
        ui.tooltip(check, "双脚稳定时锁定脚踝。纯色背景、双腿姿态稳定且未指定焦距时，可按原地假设估算变焦。步行、滑行或移动机位请关闭。")
        self.analyze_button = self.action(panel, "分析选段", self.analyze, "accent",
                                           hint="使用当前摆姿的体型、表情和手指，按原片时间计算身体动作")
        self.analyze_button.pack(fill="x")
        ui.line(panel, 9)
        ui.label(panel, "检查与调整", bold=True, size=10, fg=ui.ACCENT).pack(fill="x", pady=(1, 4))
        self.summary_label = ui.label(panel, textvariable=self.summary, fg=ui.SUB, size=9,
                                       justify="left", wraplength=ui.pixels(panel, 242))
        self.summary_label.pack(fill="x", pady=3)
        self.depth_button = self.action(panel, "深度与遮挡…", self.show_depth, "accent", take=True,
                                         hint="检查骨盆前后位移、关节补间和遮挡，可按镜头微调关键帧")
        self.depth_button.pack(fill="x", pady=(1, 4))
        self.review_button = self.action(panel, "下一待查帧", self.next_review, take=True,
                                          hint="依次查看缺失帧、补帧及可见度较低的四肢")
        self.review_button.pack(fill="x", pady=(1, 5))
        self.relink_button = self.action(panel, "重新关联原片", self.relink, take=True,
                                          hint="为已保存的动作恢复原片对照，保留当前帧、修改和导出范围")
        self.relink_button.pack(fill="x", pady=(0, 5))
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x")
        self.fetch_button = self.action(row, "取回当前帧", self.fetch, take=True,
                                         hint="将当前动作帧送到身体摆姿窗口，原姿势仍可撤销")
        self.fetch_button.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.apply_button = self.action(row, "写回关节", self.apply, take=True,
                                         hint="写回摆姿窗口的 64 个关节旋转，保留全片体型与表情。切帧后可选择写回位置")
        self.apply_button.pack(side="left", fill="x", expand=True, padx=(2, 0))
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x", pady=(4, 0))
        self.undo_button = self.action(row, "撤销", self.undo, take=True, icon="undo", hint="撤销帧修改 · Ctrl+Z")
        self.undo_button.pack(side="left", fill="x", expand=True, padx=(0, 2))
        self.redo_button = self.action(row, "重做", self.redo, take=True, icon="redo", hint="重做帧修改 · Ctrl+Y")
        self.redo_button.pack(side="left", fill="x", expand=True, padx=(2, 0))
        ui.label(panel, textvariable=self.transfer, fg=ui.MUTED, wraplength=ui.pixels(panel, 242),
                 size=8, justify="left").pack(fill="x", pady=6)
        ui.line(panel, 5)
        ui.label(panel, "动画材质", bold=True, size=10, fg=ui.ACCENT).pack(fill="x", pady=(3, 4))
        self.skin_button = self.action(panel, "采用摆姿窗口的贴图", self.skin,
                                        hint="未载入自绘图集时使用示例运动服，GLB 内嵌当前贴图")
        self.skin_button.pack(fill="x")
        ui.label(panel, textvariable=self.material, fg=ui.SUB, size=8, width=1).pack(fill="x", pady=5)
        ui.label(panel, "动作 NPZ 保留整段参数。\n原片和贴图请另行保管。", fg=ui.MUTED,
                 size=8, justify="left").pack(fill="x", pady=(2, 6))

        box = tk.Frame(win, bg=ui.PANEL, padx=8, pady=6)
        box.pack(fill="x", pady=(2, 0))
        self.mode_box = ui.combo(box, self.view, self.modes, self.request, width=6)
        self.mode_box.pack(side="left", padx=(2, 5))
        for title, var in (("对照", self.compare), ("观测点", self.overlay), ("骨架", self.skeleton)):
            ttk.Checkbutton(box, text=title, variable=var, command=self.request).pack(side="left", padx=1)
        ui.button(box, "重置视角", self.home, "subtle", hint="右键画面也可以重置机位").pack(side="right")
        self.badge_label = ui.label(box, textvariable=self.badge, fg=ui.ACCENT, size=8, width=1, anchor="e")
        self.badge_label.pack(side="right", fill="x", expand=True, padx=5)

        transport = tk.Frame(win, bg=ui.PANEL, padx=7, pady=6)
        transport.pack(side="bottom", fill="x")
        self.play_button = self.action(transport, "播放", self.toggle, "accent", take=True,
                                        width=5, hint="播放或暂停 · 空格键")
        self.play_button.pack(side="left", padx=3)
        for label, fn, hint in (("‹", lambda: self.step(-1), "上一帧 · 左方向键"),
                                ("›", lambda: self.step(1), "下一帧 · 右方向键")):
            self.action(transport, label, fn, take=True, width=2, hint=hint).pack(side="left", padx=1)
        ui.combo(transport, self.speed, ("0.25×", "0.5×", "1×", "2×"), self.pause, width=5).pack(side="left", padx=5)
        ui.button(transport, "全段", self.full, "subtle", hint="恢复全片导出范围").pack(side="right", padx=3)
        position = ui.label(transport, textvariable=self.position, fg=ui.SUB, size=9, width=1, mono=True)
        position.pack(fill="x", expand=True, padx=6, pady=4)
        self.timeline = ui.Timeline(win, self.seek, self.trim)
        self.timeline.pack(side="bottom", fill="x", pady=(0, 3))
        rangebar = tk.Frame(win, bg=ui.BG)
        rangebar.pack(side="bottom", fill="x", padx=12, pady=(5, 0))
        ui.label(rangebar, textvariable=self.selection, width=1, fg=ui.SUB, size=8).pack(
            side="left", expand=True, fill="x")
        for color, text in ((ui.RED, "缺失"), (ui.BLUE, "补帧"), (ui.WARN, "待查")):
            ui.label(rangebar, "• " + text, fg=color, size=8).pack(side="right", padx=4)

        self.canvas = tk.Canvas(win, bg=ui.STAGE, highlightthickness=0, width=2, height=2, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.request)
        self.canvas.bind("<Button-1>", self.drag_start)
        self.canvas.bind("<B1-Motion>", self.drag_move)
        self.canvas.bind("<Button-3>", self.home)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: setattr(self, "drag", None))

    def key(self, event, command):
        if (isinstance(event.widget, (tk.Entry, ttk.Combobox)) and
                event.keysym in ("Left", "Right", "Home", "End", "space")):
            return
        if isinstance(event.widget, tk.Entry) and event.keysym.lower() in ("z", "y"):
            return
        command()
        return "break"

    def notice(self, text, error=False, output=None):
        self.last_output = Path(output) if output else None
        self.status_label.configure(fg=ui.WARN if error else ui.ACCENT, cursor="hand2" if output else "arrow")
        self.status.set(str(text).splitlines()[0] if text else "")

    def reveal(self, _event=None):
        if self.last_output:
            try:
                os.startfile(self.last_output.parent)
            except OSError as exc:
                self.notice(exc, True)

    def _depth_controls(self):
        auto = body_depth.MODES.get(self.depth_mode.get()) == "auto"
        ui.enabled(self.focal_entry, self.operation is None and auto)

    def _controls(self):
        idle = self.operation is None
        active = idle and self.motion is not None
        for widget in self.all_buttons:
            ui.enabled(widget, idle)
        for widget in self.take_buttons:
            ui.enabled(widget, active)
        ui.enabled(self.analyze_button, idle and self.path is not None)
        ui.enabled(self.review_button, active and len(self.review) > 0)
        ui.enabled(self.relink_button, active and bool(self.motion.source_hint))
        ui.enabled(self.undo_button, active and bool(self.history))
        ui.enabled(self.redo_button, active and bool(self.future))
        ui.enabled(self.cancel_button, not idle and self.operation[2] is not None)
        self._depth_controls()
        if self.inspector is not None:
            self.inspector.controls()

    def _start(self, fn, args, done, text, cancellable=True):
        if self.operation or self.closed:
            return
        self.pause()
        cancel = Event() if cancellable else None
        messages = SimpleQueue()
        opts = dict(progress=_progress(messages, cancel)) if cancellable else {}
        self.operation = self.worker.submit(fn, *args, **opts), done, cancel, messages
        self.progress["value"] = 0.
        self.notice(text)
        self._controls()

    def cancel(self):
        if self.operation and self.operation[2]:
            self.operation[2].set()
            ui.enabled(self.cancel_button, False)
            self.notice("正在取消，保留上次结果…", True)

    def poll(self):
        if self.closed:
            return
        try:
            self._poll()
        except Exception as exc:
            self.notice(str(exc) or type(exc).__name__, True)
            self.pause()
        finally:
            if not self.closed:
                self.timer = self.win.after(13 if self.render_job or self.operation or self.playing else 30,
                                            self.poll)

    def _poll(self):
        if self.render_job and self.render_job[0].done():
            (result, stage, index), self.render_job = self.render_job, None
            if stage is self.session and (self.playing or index == self.frame):
                self._paint(*result.result())
        if self.operation:
            future, done, cancel, messages = self.operation
            try:
                while True:
                    i, total, label = messages.get_nowait()
                    if not cancel or not cancel.is_set():
                        self.progress["value"] = min(1., i / total)
                        self.notice(f"{label}   ·   {i:,} / {total:,}")
            except Empty:
                pass
            if future.done():
                self.operation = None
                self.progress["value"] = 0.
                try:
                    value = future.result()
                    if cancel and cancel.is_set() and isinstance(value, Stage):
                        value.close()
                        raise InterruptedError("任务已取消，保留上次结果")
                    done(value)
                finally:
                    self._controls()
        if self.playing:
            self._tick()
        if self.pending and self.render_job is None and self.operation is None and self.session is not None:
            self.pending = False
            w, h = max(100, self.canvas.winfo_width()), max(100, self.canvas.winfo_height())
            work = self.worker.submit(self.session.render, self.frame, w, h, self.yaw, self.pitch, self.zoom,
                                      self.modes[self.view.get()], self.compare.get(), self.overlay.get(),
                                      self.skeleton.get())
            self.render_job = work, self.session, self.frame

    def _paint(self, rgb, split, caption):
        canvas = self.canvas
        self.screen = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.win)
        canvas.delete("all")
        canvas.create_image(0, 0, image=self.screen, anchor="nw")
        def chip(x, text):
            tag = canvas.create_text(x + 10, 18, text=text, anchor="w", fill=ui.SUB, font=(ui.FONT, 8, "bold"))
            a, b, c, d = canvas.bbox(tag)
            background = canvas.create_rectangle(a-6, b-3, c+6, d+3, fill=ui.PANEL, outline=ui.LINE)
            canvas.tag_lower(background, tag)
        if split:
            chip(8, caption)
        chip(split + 8, "GNM Body   ·   3D" if self.motion else "当前角色   ·   选择视频或试用示例")
        if not self.motion:
            canvas.create_text(max(10, canvas.winfo_width() // 2), max(45, canvas.winfo_height() - 23),
                               text="拖动画面旋转    ·    滚轮缩放    ·    右键重置", fill=ui.MUTED,
                               font=(ui.FONT, 9))

    def request(self, *_):
        self.pending = True

    def home(self, *_):
        self.yaw, self.pitch, self.zoom = 0., 0., 1.
        self.request()

    def drag_start(self, event):
        self.canvas.focus_set()
        self.drag = event.x, event.y, self.yaw, self.pitch

    def drag_move(self, event):
        if self.drag is None:
            return
        x, y, yaw, pitch = self.drag
        self.yaw = (yaw + .4 * (event.x - x) + 180) % 360 - 180
        self.pitch = min(85., max(-85., pitch + .4 * (event.y - y)))
        self.request()

    def wheel(self, event):
        self.zoom = min(4., max(.3, self.zoom * (1.12 if event.delta > 0 else 1/1.12)))
        self.request()
        return "break"


    def _ready(self, session):
        self.session = session
        self._texture_text()
        self.request()
        self.notice("选择单人全身视频，或点击「试用示例」分析内置的挥手动作。")

    def _texture_text(self):
        tex = self.session.texture
        name = tex.source.name if tex.source else "合成颜色图集"
        h, w = tex.pixels.shape[:2]
        self.material.set(f"{w} × {h}   ·   {name}")

    def _accept(self, session, *, saved):
        if self.inspector is not None:
            self.inspector.close()
        if self.session:
            self.session.close()
        self.session = session
        self.motion = m = session.motion
        self._take_token = object()
        self._revision = object()
        self._saved_revision = None
        self.radii = _SMOOTHING.copy()
        if m.radius not in self.radii.values():
            self.radii[f"{m.radius} 帧"] = m.radius
        self.smooth_box.configure(values=tuple(self.radii))
        self.strength.set(next(name for name, radius in self.radii.items() if radius == m.radius))
        mode = m.meta.get("depth_mode", "fixed")
        self.depth_mode.set(next(name for name, key in body_depth.MODES.items() if key == mode))
        focal = m.meta.get("focal_px")
        self.focal.set(str(focal) if focal is not None else "")
        self.frame = self.first = 0
        self.last = len(m) - 1
        self._refresh_saved(saved=saved)
        self.history.clear()
        self.future.clear()
        self.timeline.total = len(m)
        self.timeline.window = None
        self.timeline.first, self.timeline.last = self.first, self.last
        self.timeline.frame = self.frame
        self._validity()
        self._texture_text()
        self._position()
        self.home()
        if saved:
            self.notice("已恢复完整动作。左侧显示观测点，可点击「重新关联原片」恢复对照。")
        elif self.path == self.samples["变焦与后退"]:
            self.notice("变焦与后退   ·   人物大小变化很小。打开「深度与遮挡」，切到侧视并播放，查看骨盆后退。")
        elif self.path == self.samples["局部遮挡"]:
            self.notice("局部遮挡   ·   点「下一待查帧」，打开「深度与遮挡」检查双腿和抬起的手臂。")
        else:
            self.notice(f"分析完成    ·    {int(m.valid.sum()):,} / {len(m):,} 帧有效    ·    请保存动作以便继续编辑",
                        bool((~m.valid).any()))

    def _refresh_saved(self, *, saved=False):
        if saved:
            self._saved_revision = self._revision
        self.changed = self._revision is not self._saved_revision
        self.win.title("GNM Studio   /   视频动作" + ("    ·    未保存" if self.changed else ""))

    def _record(self, edit):
        # Keep an identity for each undo step instead of copying a long take.
        # A new branch at the same undo depth must not match an earlier save.
        self.history.append((self._revision, edit))
        del self.history[:-64]
        self.future.clear()
        self._revision = object()
        self._refresh_saved()

    def _validity(self):
        m = self.motion
        weak = body_depth.weak_frames(m)
        self.review = np.flatnonzero((weak | ~m.valid) & ~m.edited)
        self.timeline.validity(m.valid | m.filled | m.edited, shots=m.shots,
                               uncertain=weak & ~m.edited, interpolated=m.filled & ~m.edited)
        self.summary.set(f"{len(m):,} 帧   ·   {m.duration:.2f} 秒   ·   {m.fps:.3g} fps\n"
                         f"有效 {m.valid.sum():,}   ·   补帧 {m.filled.sum():,}   ·   缺失 {(~(m.valid | m.filled)).sum():,}\n"
                         f"稳脚 {m.locked.sum():,}   ·   修正 {m.edited.sum():,}   ·   待查 {len(self.review):,}")
        self._controls()

    def _position(self):
        m = self.motion
        i = self.frame
        self.refresh_transfer()
        local = ui.clock(m.times[i] - m.times[0], 1.)
        self.position.set(f"{i+1:,} / {len(m):,}   ·   {local}")
        self.selection.set(f"导出 {self.first+1:,} – {self.last+1:,} 帧   ·   Shift 拖动选段")
        if m.edited[i]:
            label = "已修正"
        elif m.filled[i]:
            label = "插值补帧"
        elif not m.valid[i]:
            label = "缺失观测"
        elif m.depth_base is not None and m.translation[i, 2] != m.depth_base[i]:
            label = "深度调整"
        elif m.stance_zoom is not None and m.stance_zoom[i]:
            label = "原地假设 · 变焦"
        elif m.locked[i]:
            label = "稳脚"
        else:
            label = "已跟踪"
        self.badge.set(f"原片 {i+m.offset+1:,}   ·   {label}")
        z = float(m.translation[i, 2]) * 100.
        self.depth_button.configure(text=f"深度与遮挡…     {z:+.1f} cm")
        if self.inspector is not None:
            self.inspector.refresh()
        self.badge_label.configure(fg=ui.ACCENT if m.valid[i] or m.edited[i] else ui.WARN)
        self.timeline.frame = i
        self.timeline.follow()
        self.timeline.draw()
        self.request()

    def depth_ready(self, *, ask=False):
        view = self.inspector
        if view is None or not view.pending:
            return True
        if ask:
            return view.confirm_input()
        # A drag can trigger hundreds of callbacks. Do not open a dialog per
        # callback, move the draft to another frame or silently throw it away.
        self.notice(f"第 {self.frame+1:,} 帧深度偏移尚未写入。请在深度窗口按 Enter 确认或按 Esc 还原。", True)
        return False

    def seek(self, frame):
        if self.motion is None or not self.depth_ready():
            return
        self.pause()
        self.frame = min(len(self.motion) - 1, max(0, int(frame)))
        self._position()

    def step(self, delta):
        self.seek(self.frame + delta)

    def trim(self, a, b, _event=None):
        if self.motion is None or self.operation is not None or not self.depth_ready():
            return
        self.pause()
        low, high = sorted((int(a), int(b)))
        self.first = min(len(self.motion) - 1, max(0, low))
        self.last = min(len(self.motion) - 1, max(0, high))
        self.timeline.first, self.timeline.last = self.first, self.last
        self.seek(b)

    def full(self):
        if self.motion is not None and self.operation is None and self.depth_ready():
            current = self.frame
            self.trim(0, len(self.motion) - 1)
            self.timeline.fit()
            self.seek(current)

    def next_review(self):
        if not len(self.review) or not self.depth_ready():
            return
        i = int(np.searchsorted(self.review, self.frame, side="right")) % len(self.review)
        self.seek(self.review[i])
        self.notice("请检查关节可见性及前后位移。可在「深度与遮挡」中查看各点的来源。", True)

    def pause(self, *_):
        if self.playing:
            self.playing = False
            self.play_button.configure(text="播放")

    def toggle(self):
        if self.motion is None or self.operation is not None or not self.depth_ready():
            return
        if self.playing:
            self.pause()
            return
        if not self.first <= self.frame < self.last:
            self.seek(self.first)
        self.playing = True
        self.play_button.configure(text="暂停")
        self.wall = time.monotonic()
        self.start_time = self.motion.times[self.frame]
        self.rate = float(self.speed.get().rstrip("×"))

    def _tick(self):
        m = self.motion
        instant = self.start_time + (time.monotonic() - self.wall) * self.rate
        current = int(np.searchsorted(m.times, instant, side="right")) - 1
        if current > self.last or instant >= m.times[-1] + m.last_duration:
            self.seek(self.last)
        elif current != self.frame:
            self.frame = current
            self._position()

    def choose(self):
        if self.operation:
            return
        self.pause()
        file = filedialog.askopenfilename(parent=self.win, title="选择全身视频",
                                          filetypes=[("本地视频", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v")])
        if file:
            self._set_path(Path(file))
            self.notice("左侧保留已有结果。可填写原片帧范围，再点击「分析选段」。")

    def _set_path(self, path):
        self.path = path
        self.clip.set(path.name)
        self.start_at.set("1")
        self.end_at.set("")
        self._controls()

    def confirm(self, closing=False):
        if not self.depth_ready(ask=True):
            return False
        if not self.changed:
            return True
        message = ("关闭会丢失尚未保存的动作。要关闭吗？" if closing else
                   "新动作成功载入后将替换尚未保存的动作。要继续吗？")
        return messagebox.askokcancel("视频动作", message + "\n可先取消并按 Ctrl+S 保存。",
                                      default="cancel", parent=self.win)

    def example(self):
        if self.operation is not None:
            return
        self.analyze(exercise=self.samples[self.exercise.get()])

    def analyze(self, *, exercise=None):
        if self.operation is not None or (self.path is None and exercise is None):
            return
        if exercise is not None:
            self._analyze_source(exercise, 0, None, "auto", None, example=True)
            return
        try:
            first = int(self.start_at.get().strip()) - 1
            text = self.end_at.get().strip()
            last = int(text) - 1 if text else None
            if first < 0 or (last is not None and last < first):
                raise ValueError
        except ValueError:
            self.notice("入点和出点应为从 1 开始的整数，入点不能晚于出点。", True)
            return
        mode = body_depth.MODES[self.depth_mode.get()]
        try:
            focal = body_depth.lens_value(self.focal.get()) if mode == "auto" else None
        except ValueError as exc:
            self.notice(exc, True)
            self.focal_entry.focus_set()
            return
        self._analyze_source(self.path, first, last, mode, focal)

    def _analyze_source(self, path, first, last, mode, focal, *, example=False):
        self.pause()
        if not self.confirm():
            return
        self.parent.commit_input()
        options = (self.model, self.parent.pose.copy(), self.parent.texture, path, first, last,
                   self.radii[self.strength.get()], self.steady.get())
        run = partial(_capture, depth_mode=mode, focal_px=focal,
                      model_roots=getattr(self.parent, "model_roots", ()))
        def done(stage):
            if example:
                self._set_path(path)
            self._accept(stage, saved=False)
        self._start(run, options, done, "正在检查素材")

    def load(self):
        if self.operation is not None:
            return
        self.pause()
        file = filedialog.askopenfilename(parent=self.win, title="打开身体动作",
                                          filetypes=[("身体动作 NPZ", "*.npz")])
        if not file or not self.confirm():
            return
        def opened(stage):
            self.path = None
            self.clip.set("动作 NPZ   ·   " + Path(file).name)
            self.start_at.set("1")
            self.end_at.set("")
            self._accept(stage, saved=True)
        self._start(_open, (self.model, self.parent.texture, file), opened, "正在恢复动作")

    def relink(self):
        if self.motion is None or self.operation is not None:
            return
        self.pause()
        file = filedialog.askopenfilename(parent=self.win, title="重新关联当时分析的原片",
                                          filetypes=[("本地视频", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v")])
        if not file:
            return
        def linked(session):
            self.session.close()
            self.session = session
            self.compare.set(True)
            self._set_path(Path(file))
            self.start_at.set(str(self.motion.offset + 1))
            self.end_at.set(str(self.motion.offset + len(self.motion)))
            self.request()
            self.notice("已恢复原片对照，动作和导出选段保持原样。")
        self._start(self.session.relink, (Path(file),), linked, "正在检查原片")

    def save(self):
        if self.motion is None or self.operation is not None or not self.depth_ready(ask=True):
            return
        self.pause()
        file = filedialog.asksaveasfilename(parent=self.win, title="保存全部身体动作",
                                            defaultextension=".npz", initialfile="Body-Motion.npz",
                                            filetypes=[("身体动作 NPZ", "*.npz")])
        if not file:
            return
        def done(path):
            self._refresh_saved(saved=True)
            self.notice("已保存完整动作   ·   点击打开文件夹    " + path.name, output=path)
        self._start(self.motion.save, (file,), done, "正在保存动作")

    def export(self):
        if self.motion is None or self.operation is not None or not self.depth_ready(ask=True):
            return
        self.pause()
        try:
            clip = self.motion.segment(self.first, self.last)
        except ValueError as exc:
            self.notice(exc, True)
            return
        file = filedialog.asksaveasfilename(parent=self.win, title="导出身体骨骼动画",
                                            defaultextension=".glb", initialfile="Body-Animation.glb",
                                            filetypes=[("带贴图的动画 GLB", "*.glb")])
        if not file:
            return
        def done(path):
            self.notice(f"已导出 {len(clip):,} 帧动画   ·   点击打开文件夹    {path.name}", output=path)
        self._start(body_glb.export, (file, self.model, clip, self.session.texture), done, "正在写入骨骼动画")

    def skin(self):
        if self.session is None or self.operation is not None:
            return
        from gnmstudio.body import ColorAtlas
        from desktop.body_stage import EXAMPLES
        current = self.parent.texture
        def done(texture):
            self.session.texture = texture
            self._texture_text()
            self.request()
            self.notice("动画 GLB 将嵌入当前贴图。请另行保存原始贴图。")
        def read():
            return current or ColorAtlas.load(EXAMPLES / "Body-Atlas.png")
        self._start(read, (), done, "正在采用当前贴图", cancellable=False)

    def refresh_transfer(self):
        if self.closed or self.motion is None:
            return
        origin = getattr(self.parent, "pose_origin", None)
        if origin is None:
            text = _TRANSFER_HELP
        elif origin[0] is not self._take_token:
            text = "当前摆姿来自另一段动作。\n写回前请核对目标帧。"
        elif origin[1] == self.frame:
            text = f"已取回第 {self.frame+1:,} 帧。\n调整后可写回此帧关节。"
        else:
            text = f"已取回第 {origin[1]+1:,} 帧，当前第 {self.frame+1:,} 帧。\n写回时可选择目标帧。"
        if self.transfer.get() != text:
            self.transfer.set(text)

    def fetch(self):
        if self.motion is None or self.operation is not None:
            return
        self.pause()
        parent = self.parent
        if parent.writing:
            self.notice("请先等待摆姿窗口的任务完成。", True)
            return
        parent.commit_input()
        parent.remember()
        parent.pose = self.motion.pose(self.frame)
        parent.pose_origin = self._take_token, self.frame
        parent.sync()
        parent.notice(f"已取回动作第 {self.frame+1} 帧。修改后返回视频动作窗口，点击「写回关节」。")
        self.notice("已送到身体摆姿窗口。请在该窗口编辑后返回此处写回。")
        parent.win.deiconify()
        parent.win.lift()
        parent.stage.focus_set()

    def show_depth(self):
        if self.motion is None or self.operation is not None:
            return
        self.pause()
        if self.inspector is None:
            self.inspector = body_depth.Inspector(self)
        else:
            self.inspector.win.deiconify()
            self.inspector.win.lift()
        self.inspector.canvas.focus_set()

    def _replace_depth(self, frame, edits):
        keys = self.motion.depth_keys.copy()
        before = {}
        for index, value in edits.items():
            if keys.get(index) == value:
                continue
            before[index] = keys.get(index)
            if value is None:
                keys.pop(index, None)
            else:
                keys[index] = value
        if not before:
            return None
        had_base = self.motion.depth_base is not None
        self.motion.set_depth_keys(keys)
        self.session.view = self.session.cache.stage(self.motion)
        return body_depth.DepthChange(frame, before, had_base)

    def change_depth(self, edits):
        if self.motion is None or self.operation is not None:
            return
        self.pause()
        entry = self._replace_depth(self.frame, edits)
        if entry is None:
            return
        self._record(entry)
        if self.inspector is not None:
            self.inspector.refresh(redraw=True)
        self._controls()
        self._position()
        self.notice("已更新本镜头的前后位移。侧视可检查深度变化及脚底接触，保存动作可保留关键帧。")

    def _bookmark(self):
        m, i = self.motion, self.frame
        return i, m.degrees[i].copy(), bool(m.edited[i]), bool(m.locked[i])

    def apply(self):
        if self.motion is None or self.operation is not None or not self.depth_ready():
            return
        self.pause()
        parent = self.parent
        if getattr(parent, "writing", False):
            self.notice("请先等待摆姿窗口的任务完成。", True)
            return
        parent.commit_input()
        origin = getattr(parent, "pose_origin", None)
        warning = ""
        confirmed = False
        if origin is not None and origin[0] is not self._take_token:
            warning = "当前摆姿来自另一段动作，请核对目标帧。\n"
        elif origin is not None and origin[1] != self.frame:
            choice = messagebox.askyesnocancel(
                "选择写回帧",
                f"取回的是第 {origin[1]+1:,} 帧，当前正在查看第 {self.frame+1:,} 帧。\n\n"
                f"「是」写回取回的第 {origin[1]+1:,} 帧。\n"
                f"「否」改选当前第 {self.frame+1:,} 帧，稍后确认。\n"
                "「取消」不修改动作。\n\n只写入关节旋转，保留骨盆位置、体型与表情。可用 Ctrl+Z 撤销。",
                default="cancel", parent=self.win)
            if choice is None:
                return
            if choice:
                self.seek(origin[1])
                confirmed = True
        if np.array_equal(parent.pose.degrees, self.motion.degrees[self.frame]):
            self.notice("关节旋转未改变。体型与表情沿用整段动作的设置。")
            return
        if not confirmed and not messagebox.askokcancel(
                "写回关节", warning + f"将摆姿窗口的关节旋转写入动作第 {self.frame+1} 帧？\n"
                "保留该帧骨盆位置、全片体型与表情。可用 Ctrl+Z 撤销。", default="cancel", parent=self.win):
            return
        before = self._bookmark()
        self.motion.degrees[self.frame] = parent.pose.degrees
        self.motion.edited[self.frame] = True
        self.motion.locked[self.frame] = False
        self._record(before)
        self._validity()
        self._position()
        self.notice(f"已写回第 {self.frame+1} 帧关节。请复查与前后帧及地面的衔接。")

    def _restore(self, source, target):
        if not source or self.operation is not None or not self.depth_ready():
            return
        self.pause()
        revision, entry = source[-1]
        if isinstance(entry, body_depth.DepthChange):
            inverse = self._replace_depth(entry.frame, entry.restore)
            if not entry.had_base and not self.motion.depth_keys:
                self.motion.depth_base = None
            if inverse is not None:
                target.append((self._revision, inverse))
            self.frame = entry.frame
        else:
            i, values, edited, locked = entry
            self.frame = i
            target.append((self._revision, self._bookmark()))
            self.motion.degrees[i] = values
            self.motion.edited[i] = edited
            self.motion.locked[i] = locked
        source.pop()
        self._revision = revision
        self._refresh_saved()
        if isinstance(entry, body_depth.DepthChange):
            if self.inspector is not None:
                self.inspector.refresh(redraw=True)
            self._controls()
        else:
            self._validity()
        self._position()

    def undo(self):
        self._restore(self.history, self.future)

    def redo(self):
        self._restore(self.future, self.history)

    def can_close(self):
        if self.closed:
            return True
        self.pause()
        if self.operation:
            self.win.lift()
            self.notice("正在读写文件。请等待完成或先取消任务。", True)
            return False
        return self.confirm(closing=True)

    def close(self, destroy=True, *, force=False):
        if self.closed:
            return True
        if not force and not self.can_close():
            return False
        if destroy and not force:
            return_focus(self.win, getattr(self.parent, "stage", None))
        self.closed = True
        if self.inspector is not None:
            self.inspector.close()
        if self.timer is not None:
            self.win.after_cancel(self.timer)
        if self.operation and self.operation[2]:
            self.operation[2].set()
        if self.session is not None:
            self.worker.submit(self.session.close)
        self.worker.shutdown(wait=False)
        self.worker = self.operation = self.render_job = self.session = self.motion = self.model = None
        self.screen = self.timer = None
        self.history.clear()
        self.future.clear()
        self.parent.motion_editor = None
        if destroy:
            self.win.destroy()
        return True

