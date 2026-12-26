"""OpenXR inspection at the source frame rate, with bounded Tk item counts."""
from __future__ import annotations

import tkinter as tk
import numpy as np

from desktop import components as ui


LABELS = {
    "brow_lowerer": "压眉", "cheek_puff": "鼓腮", "cheek_raiser": "面颊上提", "cheek_suck": "吸腮",
    "chin_raiser_b": "下颏下部上提", "chin_raiser_t": "下颏上部上提", "dimpler": "酒窝",
    "eyes_closed": "闭眼", "eyes_look_down": "向下看", "eyes_look_up": "向上看",
    "eyes_look_left": "向左看", "eyes_look_right": "向右看", "inner_brow_raiser": "内眉上提",
    "jaw_drop": "张颌", "jaw_sideways_left": "下颌左移", "jaw_sideways_right": "下颌右移",
    "jaw_thrust": "下颌前伸", "lid_tightener": "眼睑收紧", "lip_corner_depressor": "嘴角下压",
    "lip_corner_puller": "嘴角牵拉", "lip_funneler": "拢唇", "lip_pressor": "抿唇",
    "lip_pucker": "噘嘴", "lip_stretcher": "拉伸唇部", "lip_suck": "吸唇",
    "lip_tightener": "唇部收紧", "lips_toward": "双唇靠拢", "lower_lip_depressor": "下唇下压",
    "mouth_left": "嘴部左移", "mouth_right": "嘴部右移", "nose_wrinkler": "皱鼻",
    "outer_brow_raiser": "外眉上提", "upper_lid_raiser": "上眼睑提升", "upper_lip_raiser": "上唇提升",
    "tongue_out": "伸舌", "tongue_left": "舌向左", "tongue_right": "舌向右",
    "tongue_up": "舌向上", "tongue_down": "舌向下",
}
SIDES = {"l": "左", "r": "右", "lb": "左下", "lt": "左上", "rb": "右下", "rt": "右上"}


def label_for(key):
    if key in LABELS:
        return LABELS[key]
    stem, _, side = key.rpartition("_")
    if stem in LABELS and side in SIDES:
        return f"{LABELS[stem]} · {SIDES[side]}"
    return key


def envelope(values, valid, columns):
    """Per-pixel extrema keep blink and jaw peaks visible even in long takes."""
    n = len(values)
    low = np.full(columns, np.inf)
    high = np.full(columns, -np.inf)
    if n:
        bins = np.rint(np.flatnonzero(valid) * ((columns-1) / max(1, n-1))).astype(int)
        np.minimum.at(low, bins, values[valid])
        np.maximum.at(high, bins, values[valid])
    return low, high


class CurveInspector:
    def __init__(self, pop, data, first, current, seek):
        self.data, self.first, self.seek = data, first, seek
        self.valid = np.asarray(data["valid"], bool)
        self.filled = np.asarray(data.get("interpolated", np.zeros(len(self.valid), bool)), bool)
        self.cuts = np.flatnonzero(np.diff(data.get("shots", np.zeros(len(self.valid), int))))+1
        self.cursor = max(0, min(len(self.valid)-1, current-first))
        choices = [f"{i:02d}    {label_for(k)}    /    {k}" for i, k in enumerate(data["names"])]
        self.channel = tk.StringVar(pop, choices[0])
        self.selector = ui.combo(pop, self.channel, choices, self.select, width=40)
        self.selector.pack(fill="x")
        shortcuts = tk.Frame(pop, bg=ui.PANEL)
        shortcuts.pack(fill="x", pady=6)
        for key in ("eyes_closed_l", "eyes_closed_r", "jaw_drop", "lip_corner_puller_l", "lip_corner_puller_r"):
            if key in data["names"]:
                index = data["names"].index(key)
                ui.button(shortcuts, label_for(key), lambda i=index: self.select(i), "subtle", pady=3).pack(side="left")
        self.graph = tk.Canvas(pop, width=ui.pixels(pop, 570), height=ui.pixels(pop, 204),
                               bg=ui.BG, highlightthickness=0, cursor="crosshair")
        self.graph.pack(fill="x")
        self.graph.bind("<Configure>", self.plot)
        self.graph.bind("<Motion>", self.motion)
        self.graph.bind("<Button-1>", self.motion)
        self.graph.bind("<B1-Motion>", self.motion)
        self.graph.bind("<ButtonRelease-1>", lambda _e: self.seek(self.first + self.cursor))
        self.info = ui.label(pop, fg=ui.SUB)
        self.info.pack(fill="x", pady=(7, 3))
        self.readout = ui.label(pop, fg=ui.ACCENT)
        self.readout.pack(fill="x", pady=(0, 8))
        ui.label(pop, "点击曲线定位到时间线，红色标记为无效帧。", fg=ui.MUTED, size=8).pack(side="left")
        ui.button(pop, "关闭", pop.destroy).pack(side="right")
        self.select(0)

    def select(self, column=None):
        if column is not None:
            self.selector.current(column)
        idx = self.selector.current()
        self.values = np.fromiter((row[idx] for row in self.data["values"]), dtype=np.float32,
                                  count=len(self.valid))
        values = self.values[self.valid]
        extent = (f"最低 {values.min():.3f}  ·  最高 {values.max():.3f}" if len(values)
                  else "所选区间没有有效帧")
        self.info.configure(text=f"有效 {len(values)} / {len(self.valid)} 帧    ·    {extent}")
        self.plot()

    def plot(self, _event=None):
        g = self.graph
        w, h = g.winfo_width(), g.winfo_height()
        if w < 100 or h < 60:
            return
        g.delete("all")
        self.x, self.top = ui.pixels(g, 38), ui.pixels(g, 12)
        self.width, self.height = w - self.x - ui.pixels(g, 14), h - ui.pixels(g, 40)
        for i in range(5):
            y = self.top + i*self.height/4
            g.create_line(self.x, y, self.x+self.width, y, fill=ui.LINE)
            g.create_text(self.x-5, y, text=f"{1-i/4:.2f}", anchor="e", fill=ui.MUTED, font=(ui.MONO, 8))
        n = len(self.values)
        scale = self.width/max(1, n-1)
        ticks = min(n, 7)
        for i in range(ticks):
            frame = round(i*(n-1)/max(1, ticks-1))
            g.create_text(self.x+frame*scale, h-ui.pixels(g, 13), text=str(self.first+frame+1),
                          fill=ui.MUTED, font=(ui.MONO, 8), anchor="w" if not i else "e" if i==ticks-1 else "center")
        y = lambda v: self.top + self.height*(1 - np.clip(v, 0., 1.))
        if len(self.cuts) < self.width/4:
            for i in self.cuts:
                pos = self.x+i*scale
                g.create_line(pos, self.top, pos, self.top+self.height, fill=ui.BLUE, dash=(2, 4))
        if n > self.width*2:
            low, high = envelope(self.values, self.valid, self.width+1)
            for col in np.flatnonzero(np.isfinite(low)):
                g.create_line(self.x+col, y(low[col])+1, self.x+col, y(high[col])-1, fill=ui.ACCENT)
        else:
            cuts = set(self.cuts)
            previous = None
            for i, value in enumerate(self.values):
                if not self.valid[i]:
                    previous = None
                    continue
                pt = self.x+i*scale, y(value)
                if previous and i not in cuts:
                    g.create_line(*previous, *pt, fill=ui.ACCENT, width=2)
                else:
                    g.create_oval(pt[0]-2, pt[1]-2, pt[0]+2, pt[1]+2, fill=ui.ACCENT, outline="")
                previous = pt
        for pixel in np.unique(np.rint(np.flatnonzero(~self.valid)*scale)):
            g.create_line(self.x+pixel, self.top+self.height-2, self.x+pixel, self.top+self.height+2,
                          width=2, fill=ui.RED)
        self.marker()

    def motion(self, event):
        if hasattr(self, "width"):
            self.cursor = round((len(self.values)-1) * min(1., max(0., (event.x-self.x)/self.width)))
            self.marker()

    def marker(self):
        idx = self.cursor
        g = self.graph
        g.delete("cursor")
        x = self.x + self.width*idx/max(1, len(self.values)-1)
        g.create_line(x, self.top, x, self.top+self.height, fill=ui.SUB, tags="cursor")
        value = "无效帧"
        if self.valid[idx]:
            y = self.top + self.height*(1-np.clip(self.values[idx], 0., 1.))
            g.create_oval(x-4, y-4, x+4, y+4, fill=ui.ACCENT, outline=ui.INK, tags="cursor")
            value = f"{self.values[idx]:.4f}" + ("  ·  插值" if self.filled[idx] else "")
        self.readout.configure(text=f"第 {self.first+idx+1} 帧    ·    {self.data['times'][idx]:.3f} 秒    ·    {value}")

