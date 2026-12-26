"""Small Studio dialog for one-shot local offline rendering."""
import tkinter as tk
from tkinter import ttk

from desktop import components as ui, quality as q, workflow as wf


class QualityDialog:
    def __init__(self, app, pop):
        self.app, self.pop = app, pop
        saved = q.options(app.quality_render)
        self.mode = tk.StringVar(pop, "当前帧  ·  PNG")
        self.size = tk.StringVar(pop, app.vars["size"].get())
        self.audio = tk.BooleanVar(pop, app.vars["audio"].get())
        self.device = tk.StringVar(pop, q.DEVICES[saved["backend"]])
        self.spp = tk.StringVar(pop, q.SAMPLES[saved["spp"]])
        self.mat = tk.StringVar(pop, saved["material"])
        self.exr = tk.BooleanVar(pop, saved["exr"])
        self.formats = {"当前帧  ·  PNG": q.STILL, "选段  ·  透明 PNG 序列": q.SEQUENCE,
                        "选段  ·  视频 MP4": q.MOVIE}
        ui.label(pop, "Mitsuba  精渲", bold=True, size=15).pack(fill="x")
        ui.label(pop, "三点布光  /  路径追踪  /  保留镜头与表情关键帧", fg=ui.SUB,
                 size=9).pack(fill="x", pady=(3, 12))
        self.tiles = {}
        row = tk.Frame(pop, bg=ui.PANEL)
        row.pack(fill="x", pady=(0, 12))
        for i, ((key, (title, _)), swatch) in enumerate(zip(q.MATERIALS.items(),
                                           ("#dfd5c1", "#80c3b2", "#c37c5d", "#646f84"))):
            tile = tk.Button(row, text="  "+title+"  ", cursor="hand2", relief="flat",
                             fg=swatch, activeforeground=swatch, activebackground=ui.LINE,
                             borderwidth=0, padx=7, pady=8, font=(ui.FONT, 10, "bold"),
                             command=lambda k=key: self.select(k))
            tile.grid(row=0, column=i, padx=(0 if i==0 else 4, 0), sticky="ew")
            row.columnconfigure(i, weight=1, uniform="finish")
            self.tiles[key] = tile
        self.select(self.mat.get())
        for title, value, choices in (("输出内容", self.mode, self.formats),
                                      ("输出画幅", self.size, wf.SIZES),
                                      ("精渲设备", self.device, q.DEVICES.values()),
                                      ("每像素采样", self.spp, q.SAMPLES.values())):
            row = tk.Frame(pop, bg=ui.PANEL)
            row.pack(fill="x", pady=3)
            ui.label(row, title, width=11, fg=ui.SUB).pack(side="left")
            ui.combo(row, value, choices, self.sync, width=24).pack(side="right", fill="x", expand=True)
        extras = tk.Frame(pop, bg=ui.PANEL)
        extras.pack(fill="x", pady=(6, 0))
        self.linear = ttk.Checkbutton(extras, text="线性 EXR  ·  预乘透明度", variable=self.exr)
        self.linear.pack(side="left")
        self.sound = ttk.Checkbutton(extras, text="保留原声", variable=self.audio)
        self.sound.pack(side="right")
        ui.line(pop, 10)
        self.caption = ui.label(pop, fg=ui.TEAL, size=10, bold=True)
        self.caption.pack(fill="x")
        self.hint = ui.label(pop, fg=ui.SUB, wraplength=ui.pixels(pop, 345), justify="left")
        self.hint.pack(fill="x", pady=(4, 14))
        bar = tk.Frame(pop, bg=ui.PANEL)
        bar.pack(fill="x")
        ui.button(bar, "返回", pop.destroy, "subtle").pack(side="left")
        self.start = ui.button(bar, "开始精渲", self.apply, "accent")
        self.start.pack(side="right")
        self.sync()

    def select(self, key):
        self.mat.set(key)
        for name, tile in self.tiles.items():
            tile.configure(bg=("#34454d" if key == name else ui.BG),
                           text=("✓ " if key == name else "  ")+q.MATERIALS[name][0])

    def sync(self):
        app = self.app
        single = self.formats[self.mode.get()] == q.STILL
        self.linear.configure(state="normal" if single else "disabled")
        movie = self.formats[self.mode.get()] == q.MOVIE
        self.sound.configure(state="normal" if movie and app.media and app.media.video else "disabled")
        w, h = app.output_dimensions(self.size.get())
        if movie:
            w, h = w+w%2, h+h%2
        original = app.vars["original"].get()
        take = app.original_take if original and app.original_take is not None else app.take
        gap = 0 if original else app.vars["gap"].get()
        n = 1 if single else app.last-app.first+1
        self.caption.configure(text=f"{w} × {h}   ·   {n} 帧   ·   主光 {app.vars['light'].get():.0f}°")
        note = ("当前帧输出带背景预览和透明 PNG。可另存合成用 EXR。" if single else
                "沿用视频音轨选项和帧时间。输出为深色背景。" if self.formats[self.mode.get()] == q.MOVIE
                else "按时间线原始帧号输出透明 PNG，便于在合成软件中对齐。")
        note += "  先试单帧，确认光照和采样后再渲染长选段。"
        a, b = ((app.frame, app.frame) if single else (app.first, app.last))
        error = None
        if not 0 <= a-app.offset <= b-app.offset < len(take):
            error = "请返回时间线，将当前帧或选段移到已分析的范围内。"
        elif not q.valid_range(take, a-app.offset, b-app.offset, gap):
            error = "当前范围有缺失帧，请补齐短缺口或调整位置。"
        elif w*h > q.MAX_PIXELS:
            error = "画幅超出 4K 像素限制，请在上方改选较小的输出尺寸。"
        self.hint.configure(text=error or note, fg="#f8bb83" if error else ui.SUB)
        self.start.configure(state="disabled" if error else "normal")

    def apply(self):
        if self.app.busy:
            return
        opt = dict(backend=next(k for k,v in q.DEVICES.items() if v == self.device.get()),
                   spp=next(k for k,v in q.SAMPLES.items() if v == self.spp.get()),
                   material=self.mat.get(), exr=self.exr.get())
        fmt = self.formats[self.mode.get()]
        self.app.quality_render = q.options(opt)
        self.app.vars["size"].set(self.size.get())
        if fmt == q.MOVIE:
            self.app.vars["audio"].set(self.audio.get())
        self.app.changed()
        self.pop.destroy()
        self.app.export(quality_format=fmt)
