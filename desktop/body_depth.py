"""Inspect the inferred pelvis trajectory and per-joint recovery in the existing editor."""
from __future__ import annotations

from dataclasses import dataclass
import tkinter as tk
from tkinter import messagebox

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from desktop import components as ui
from desktop.body import return_focus


MODES = {"自动估计与补偿": "auto", "关闭尺度推算": "fixed"}
JOINTS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
COLORS = (ui.GOOD, ui.BLUE, ui.WARN, ui.RED)
LABELS = ("观测", "补间", "保持", "缺失")


@dataclass
class DepthChange:
    frame: int
    restore: dict[int, float | None]
    had_base: bool = True


def lens_value(text):
    if not text.strip():
        return None
    try:
        px = float(text.strip())
        if 0 < px <= 1e7:
            return px
    except ValueError:
        pass
    raise ValueError("请填入视频焦距像素值（大于 0 且不超过 1,000 万），或留空自动估算。")


def weak_frames(m):
    """Don't flag an entire static take for lacking significant depth variation."""
    weak = ((m.points[:, JOINTS, 2].min(axis=1) < .4) | (m.confidence < .75))
    if m.joint_source is not None:
        weak |= m.joint_source[:, JOINTS].max(axis=1) > 0
    if m.depth_confidence is not None and m.meta.get("depth_mode") == "auto":
        evidence = np.zeros(int(m.shots[-1]) + 1, bool)
        evidence[m.shots[m.depth_confidence > 0]] = True
        weak |= evidence[m.shots] & (m.depth_confidence < .2)
    return weak & m.valid


def closest(times, fraction):
    t = times[0] + (times[-1] - times[0]) * min(1., max(0., fraction))
    i = min(len(times) - 1, int(np.searchsorted(times, t)))
    return i - 1 if i and t - times[i-1] <= times[i] - t else i


def baseline(m):
    return m.depth_base if m.depth_base is not None else m.translation[:, 2]


def overview(m, width):
    """Sample a VFR take by time. Preserve extrema, cuts and isolated dropouts."""
    base, solved = baseline(m), m.translation[:, 2]
    hi = float(max(.01, base.max(), solved.max()))
    lo = float(min(-.01, base.min(), solved.min()))
    pad = (hi - lo) * .1
    times = m.times - m.times[0]
    pixels = np.rint(times * (width-1) / max(1.e-12, times[-1])).astype(int)
    quality = np.full(width, -1, int)
    if m.joint_source is not None:
        np.maximum.at(quality, pixels, m.joint_source[:, JOINTS].max(axis=1))
    quality[pixels[~m.valid & ~m.filled]] = 3
    np.maximum.at(quality, pixels[m.filled], 1)
    cut = np.flatnonzero(np.diff(m.shots)) + 1
    starts = np.r_[0, np.flatnonzero(np.diff(pixels)) + 1]
    ends = np.r_[starts[1:] - 1, len(m)-1]
    # No invented slopes inside a column spanning a cut. Resolve fine detail
    # by seeking; the full resolution data is used for all numeric readouts.
    join = m.shots[starts] == m.shots[ends]
    return pixels, quality, np.unique(pixels[cut]), starts, ends, join, lo-pad, hi+pad


class Inspector:
    """A non-modal view of the same playhead and the same undo stack."""

    def __init__(self, editor):
        self.editor = editor
        self.m = m = editor.motion
        self.shot_signal = np.zeros(int(m.shots[-1])+1, bool)
        self.compensated = np.zeros_like(self.shot_signal)
        if m.camera_motion is not None:
            active = np.any(m.camera_motion != (1., 0., 0.), axis=1)
            if m.camera_roll is not None:
                active |= m.camera_roll != 0.
            self.compensated[m.shots[active]] = True
        if m.depth_confidence is not None:
            self.shot_signal[m.shots[m.depth_confidence > 0]] = True
        win = self.win = tk.Toplevel(editor.win, bg=ui.PANEL)
        win.title("GNM Studio   /   深度与遮挡")
        size = lambda value: ui.pixels(win, value)
        w = min(size(696), win.winfo_screenwidth()-40)
        h = min(size(474), win.winfo_screenheight()-90)
        win.geometry(f"{w}x{h}")
        win.minsize(min(w, size(580)), min(h, size(422)))
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Escape>", self._escape)
        win.bind("<Destroy>", lambda e: self._detach() if e.widget == win else None)
        win.bind("<Control-z>", lambda e: self._key(editor.undo))
        win.bind("<Control-y>", lambda e: self._key(editor.redo))
        win.bind("<Control-Shift-Z>", lambda e: self._key(editor.redo))
        win.bind("<Control-s>", lambda e: self._key(editor.save))
        win.bind("<Control-e>", lambda e: self._key(editor.export))
        for key, delta in (("<Left>", -1), ("<Right>", 1)):
            win.bind(key, lambda e, n=delta: None if e.widget == self.entry else
                     self._key(lambda: editor.step(n)))
        self.chart = self.pixels = self.shown = None
        self.offset = tk.StringVar(win)
        self._confirmed = ""
        self.buttons = []
        pad = size(16)

        def row(before=0, after=0):
            wrap = tk.Frame(win, bg=ui.PANEL)
            wrap.pack(fill="x", padx=pad, pady=(size(before), size(after)))
            return wrap

        def action(group, text, command, style="normal", side="left", hint=None):
            button = ui.button(group, text, command, style, padx=7, pady=3, hint=hint)
            button.pack(side=side, padx=2)
            self.buttons.append(button)
            return button

        header = row(12, 6)
        ui.label(header, "骨盆相对位移", bold=True, size=11).pack(side="left")
        mode = m.meta.get("depth_mode")
        if mode == "auto":
            kind = "指定" if m.meta["focal_px"] else "估算"
            detail = f"自动深度   ·   {kind}焦距 {m.meta['effective_focal_px']:.1f} px"
        else:
            detail = "已关闭尺度推算" if mode == "fixed" else "旧版动作"
        self.header_label = detail
        self.detail = ui.label(header, detail, fg=ui.SUB)
        self.detail.pack(side="left", padx=10)
        ui.tooltip(self.detail, self.camera_text)
        self.side = action(header, "侧视", self._side, side="right", hint="在视频动作窗口查看前后位移")
        action(header, "正视", editor.home, "subtle", "right")
        info = row(1, 6)
        self.frame = ui.label(info, fg=ui.TEXT)
        self.frame.pack(side="left")
        self.signal = ui.label(info, fg=ui.SUB, size=8)
        self.signal.pack(side="right")
        self.canvas = tk.Canvas(win, bg=ui.STAGE, highlightthickness=0, height=1, width=1, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=pad)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.pick)
        self.canvas.bind("<B1-Motion>", self.pick)
        values = row(5, 5)
        self.original = ui.label(values, fg=ui.SUB)
        self.original.pack(side="left")
        self.final = ui.label(values, fg=ui.ACCENT, bold=True)
        self.final.pack(side="left", padx=14)
        self.pins = ui.label(values, fg=ui.WARN, size=8)
        self.pins.pack(side="right")
        controls = row(2, 4)
        ui.label(controls, "偏移 cm", fg=ui.SUB).pack(side="left", padx=(0, 6))
        self.entry = ui.entry(controls, self.offset, width=9)
        self.entry.pack(side="left", padx=(0, 4), ipady=4)
        self.entry.bind("<Return>", lambda e: self._key(self.set_pin))
        self.entry.bind("<FocusIn>", lambda e: editor.pause())
        self.buttons.append(self.entry)
        self.put = action(controls, "设为关键帧", self.set_pin, "accent")
        self.remove = action(controls, "移除此点", self.remove_pin)
        self.clear = action(controls, "本镜复原", self.reset_shot, "subtle")
        self.redo = action(controls, "重做", editor.redo, side="right", hint="Ctrl+Y")
        self.undo = action(controls, "撤销", editor.undo, side="right", hint="Ctrl+Z")
        self.note = ui.label(row(0, 6), size=8, fg=ui.MUTED)
        self.note.pack(fill="x")
        legend = row(4, 4)
        ui.label(legend, "关节来源", bold=True, size=10).pack(side="left", padx=(0, 12))
        for name, color in zip(LABELS, COLORS):
            ui.label(legend, "● " + name, fg=color, size=8).pack(side="left", padx=4)
        self.jump = action(legend, "下一待查帧", editor.next_review, side="right")
        grid = row(0, 10)
        self.cells = {}
        for col, name in enumerate(("肩", "肘", "腕", "髋", "膝", "踝")):
            grid.columnconfigure(col, weight=1, uniform="joints")
            for right, side in enumerate(("左", "右")):
                index = JOINTS[col * 2 + right]
                label = ui.label(grid, bg=ui.SOFT, size=8, anchor="center", pady=4)
                label.grid(row=right, column=col, padx=1, pady=1, sticky="ew")
                self.cells[index] = (label, side + name)
                ui.tooltip(label, lambda k=index: f"原始模型置信度 {self.m.points[self.editor.frame, k, 2]:.0%}")
        ui.watch(self.entry, self.offset, self._typing)
        self.refresh()

    def camera_text(self):
        i, m = self.editor.frame, self.m
        if m is not None and m.stance_zoom is not None and m.stance_zoom[i]:
            return (f"按原地稳脚假设估算缩放 {m.camera_motion[i, 0]:.3f}×。纯色背景缺少独立参照。"
                    "若人物在滑行或相机前后移动，请关闭自动稳脚重算。")
        if m is not None and m.meta.get("depth_mode") == "fixed":
            return "已关闭尺度推算和背景校正。"
        if m is not None and self.compensated[m.shots[i]]:
            zoom, dx, dy = m.camera_motion[i]
            roll = np.rad2deg(m.camera_roll[i]) if m.camera_roll is not None else 0.
            return (f"已按背景校正   ·   缩放 {zoom:.3f}×   ·   平移 ({dx:+.1f}, {dy:+.1f}) px"
                    f"   ·   滚转 {roll:+.1f}°")
        return "未应用背景校正。缺乏稳定的背景参照，或本镜未检测到明显的相机移动。"

    def _detach(self):
        if self.editor.inspector is self:
            self.editor.inspector = None
        self.chart = None
        self.m = None

    @property
    def pending(self):
        return self.shown is not None and self.offset.get().strip() != self._confirmed

    def _typing(self, *_):
        if self.pending:
            self.editor.pause()
            self.note.configure(text="偏移尚未写入。按 Enter 设为关键帧，或按 Esc 恢复原值。", fg=ui.WARN)
        elif self.shown is not None:
            self._note()

    def _escape(self, _event):
        if self.pending:
            self.offset.set(self._confirmed)
        else:
            self.close()
        return "break"

    def confirm_input(self):
        if not self.pending:
            return True
        if self.editor.operation is not None:
            return False
        choice = messagebox.askyesnocancel(
            "深度偏移尚未写入", f"把第 {self.shown+1:,} 帧输入的偏移设为关键帧吗？\n\n"
            "「是」写入后继续。\n「否」放弃输入，保留原值。\n「取消」返回编辑。",
            default="cancel", parent=self.win)
        if choice is None:
            self.entry.focus_set()
            return False
        if choice:
            return self.set_pin()
        self.offset.set(self._confirmed)
        return True

    def close(self):
        if self.win.winfo_exists():
            if not self.editor.closed:
                if not self.confirm_input():
                    return
                return_focus(self.win, self.editor.canvas)
            self.win.destroy()
        self._detach()

    def _key(self, command):
        if self.editor.operation is None:
            command()
        return "break"

    def _side(self):
        self.editor.yaw, self.editor.pitch, self.editor.zoom = 90., 0., 1.
        self.editor.request()

    def _error(self, text):
        self.note.configure(text=text, fg=ui.RED)

    def set_pin(self):
        if self.editor.operation is not None:
            return False
        try:
            cm = float(self.offset.get())
            self.editor.change_depth({self.editor.frame: cm / 100.})
        except ValueError:
            self._error("请输入有效的偏移量，单位为厘米，范围为 −10,000 至 +10,000。")
            self.entry.focus_set()
            return False
        # Re-entering the same value in a different format creates no undo step.
        self.offset.set(self._confirmed)
        self.refresh()
        return True

    def remove_pin(self):
        if self.editor.depth_ready():
            self.editor.change_depth({self.editor.frame: None})

    def reset_shot(self):
        if self.editor.operation is not None or not self.editor.depth_ready():
            return
        m, i = self.m, self.editor.frame
        values = {k: None for k in m.depth_keys if m.shots[k] == m.shots[i]}
        if values and messagebox.askokcancel("本镜复原", f"移除当前镜头的 {len(values)} 个深度关键帧？"
                                              "\n保留关节编辑和其他镜头的位移。", parent=self.win):
            self.editor.change_depth(values)

    def controls(self):
        editor, m = self.editor, self.m
        if m is None:
            return
        ready = editor.operation is None
        for button in self.buttons:
            ui.enabled(button, ready)
        ui.enabled(self.undo, ready and bool(editor.history))
        ui.enabled(self.redo, ready and bool(editor.future))
        ui.enabled(self.jump, ready and bool(len(editor.review)))
        ui.enabled(self.remove, ready and editor.frame in m.depth_keys)
        ui.enabled(self.clear, ready and int(m.shots[editor.frame]) in self.keyed_shots)

    def refresh(self, *, redraw=False):
        m, i = self.m, self.editor.frame
        shot = int(m.shots[i])
        if redraw or self.shown is None:
            self.keyed_shots = {int(m.shots[k]) for k in m.depth_keys}
            self.draw()
        self.frame.configure(text=f"镜头 {shot+1}   /   第 {i+1:,} 帧   ·   原片 {i+1+m.offset:,}   ·   "
                                  f"{ui.clock(m.times[i]-m.times[0], 1.)}")
        if m.meta.get("depth_mode") == "auto" and m.depth_confidence is not None:
            level = m.depth_confidence[i]
            if self.shot_signal[shot]:
                signal = "当前帧无深度证据" if not level else f"深度证据 {level:.0%}"
                self.signal.configure(text=signal, fg=ui.WARN if level < .2 else ui.SUB)
            else:
                self.signal.configure(text="本镜无可靠的尺度变化", fg=ui.SUB)
        if m.focal_estimate is not None and m.focal_estimate[i] > 0.:
            self.detail.configure(text=f"自动深度   ·   本镜标定 {m.focal_estimate[i]:.1f} px")
        else:
            self.detail.configure(text=self.header_label)
        assumed = m.stance_zoom is not None and m.stance_zoom[i]
        if assumed:
            self.signal.configure(text=f"原地稳脚假设   ·   估算缩放 {m.camera_motion[i, 0]:.3f}×", fg=ui.WARN)
        elif self.compensated[shot]:
            signal = str(self.signal.cget("text"))
            if signal.startswith("相机已补偿"):
                signal = ""
            self.signal.configure(text="相机已补偿" + ("   ·   " + signal if signal else ""))
        base = float(baseline(m)[i]) * 100.
        final = float(m.translation[i, 2]) * 100.
        self.original.configure(text=f"原始 {base:+.2f} cm")
        self.final.configure(text=f"当前 {final:+.2f} cm")
        key = i in m.depth_keys
        self.pins.configure(text=("◆ 当前已设   ·   " if key else "") + f"共 {len(m.depth_keys)} 个关键帧")
        if self.shown != i or redraw:
            self._confirmed = format(m.depth_keys[i] * 100., ".10g") if key else f"{final-base:.3f}"
            self.shown = i
            self.offset.set(self._confirmed)
        elif not self.pending:
            self._note()
        for k, (label, name) in self.cells.items():
            if m.joint_source is None:
                label.configure(text=f"{name}  未记录", fg=ui.MUTED)
            else:
                state = int(m.joint_source[i, k])
                label.configure(text=f"{name}  {LABELS[state]}", fg=COLORS[state])
        self.controls()
        self.cursor()

    def _note(self):
        m, i = self.m, self.shown
        if m.locked[i] and abs(float(m.translation[i, 2]) - float(baseline(m)[i])) > 1.e-6:
            self.note.configure(text="深度偏移会移动整个人物，包括原本锁定的脚。请从侧面检查脚底接触。", fg=ui.WARN)
        elif m.stance_zoom is not None and m.stance_zoom[i]:
            self.note.configure(text="纯色背景按原地动作估算变焦。人物滑行或机位前后移动时，请关闭自动稳脚重算。", fg=ui.WARN)
        else:
            self.note.configure(text="正值靠近相机，负值远离。偏移按本镜时间插值，未设点的镜头首尾回到原始值。",
                                fg=ui.MUTED)

    def cursor(self):
        if self.pixels is not None:
            canvas = self.canvas
            x = self.left + self.pixels[self.editor.frame]
            canvas.delete("cursor")
            canvas.create_line(x, 0, x, canvas.winfo_height(), fill=ui.TEXT, tags="cursor")
            canvas.create_polygon(x-5, 0, x+5, 0, x, 6, fill=ui.TEXT, tags="cursor")

    def pick(self, event):
        if self.editor.operation is None and self.pixels is not None:
            self.canvas.focus_set()
            self.editor.seek(closest(self.m.times, (event.x - self.left)/max(1, self.w-1)))

    def draw(self, _event=None):
        canvas, m = self.canvas, self.m
        if m is None:
            return
        self.left = ui.pixels(canvas, 76)
        w = self.w = canvas.winfo_width() - self.left - 12
        h = canvas.winfo_height()
        if w < 2 or h < 24:
            return
        x, quality, cuts, starts, ends, join, low, high = overview(m, w)
        self.pixels = x
        image = Image.new("RGB", (w, h), ui.STAGE)
        pen = ImageDraw.Draw(image)

        def y(value):
            return np.rint(6 + (high - value) * ((h-21) / (high - low))).astype(int)

        canvas.delete("all")
        for level in (high-.08*(high-low), 0., low+.08*(high-low)):
            row = int(y(level))
            pen.line((0, row, w-1, row), ui.LINE if level == 0 else ui.PANEL)
            if level or min(high, -low) > .3 * (high-low) and h > 70:
                canvas.create_text(self.left - 8, row, anchor="e", text=f"{level*100:+.1f}",
                                   fill=ui.MUTED, font=(ui.MONO, 8))
        for cut in cuts:
            pen.line((int(cut), 0, int(cut), h-1), ui.LINE)
        for col in np.flatnonzero(quality >= 0):
            pen.line((int(col), h-9, int(col), h-4), COLORS[quality[col]])

        def line(data, color, weight):
            height = y(np.asarray(data, float))
            top = np.minimum.reduceat(height, starts)
            bottom = np.maximum.reduceat(height, starts)
            previous = None
            for j, (a, b) in enumerate(zip(starts, ends)):
                col = int(x[a])
                point = (col, int(height[a]))
                if previous is not None and m.shots[a] == m.shots[a-1]:
                    pen.line((previous, point), color, weight)
                if join[j]:
                    pen.line((col, int(top[j]), col, int(bottom[j])), color, weight)
                else:
                    pen.point(point, color)
                    pen.point((col, int(height[b])), color)
                previous = (col, int(height[b]))

        if m.depth_keys:
            line(baseline(m), ui.SUB, 1)
        line(m.translation[:, 2], ui.ACCENT, 2)
        if m.depth_keys:
            keyed = np.fromiter(m.depth_keys, dtype=int)
            for k in keyed[np.unique(x[keyed], return_index=True)[1]]:
                a, b = int(x[k]), int(y(float(m.translation[k, 2])))
                pen.polygon(((a, b-4), (a+4, b), (a, b+4), (a-4, b)), ui.WARN)
        self.chart = ImageTk.PhotoImage(image, master=canvas)
        canvas.create_image(self.left, 0, anchor="nw", image=self.chart)
        self.cursor()
