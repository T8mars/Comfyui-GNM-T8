"""Source-frame cut overrides and a non-destructive, local two-frame viewer."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk
from desktop import components as ui


def validate_cuts(value, total):
    """An empty tuple is a deliberate single shot. None enables automatic cuts."""
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) >= total:
        raise ValueError("工程中的镜头边界数量或格式无效")
    previous = 0
    for frame in value:
        if type(frame) is not int or not previous < frame < total:
            raise ValueError("工程中的切点需为原片范围内严格递增的镜头首帧")
        previous = frame
    return tuple(value)


def for_range(cuts, start, stop):
    """Translate absolute frame numbers to the engine's half-open local interval."""
    if cuts is None:
        return None
    return tuple(pos-start for pos in cuts[bisect_right(cuts, start):bisect_left(cuts, stop)])


def count_in(cuts, start, stop):
    return bisect_left(cuts, stop) - bisect_right(cuts, start)


def _pair(media, frame, size):
    previews = []
    for index in (frame-1, frame):
        if index < 0:
            previews.append(None)
        else:
            image = Image.fromarray(media[index])
            image.thumbnail(size, Image.Resampling.LANCZOS)
            previews.append(image)
    return previews


class ShotEditor:
    """Only commit settings. Existing tracks, playback cursor and takes stay untouched."""
    PAGE = 100

    def __init__(self, studio, commit):
        self.studio, self.commit = studio, commit
        self.media, self.frame = studio.media, studio.frame
        self.total = len(self.media)
        self.first, self.stop = studio.first, studio.last+1
        self.cuts = studio.shot_cuts
        result = studio.take if studio.take is not None else studio.track
        self.has_result = bool(result is not None and result.mode == "video")
        self.known = tuple(map(int, studio.timeline.cuts)) if self.has_result else ()
        self.start = studio.offset
        self.end = self.start+len(result) if self.has_result else self.start
        self.loading = self.displayed = None
        self.images = self.page = self.rows = None
        self.history = []
        self.win = win = studio.dialog("镜头边界")
        win.shot_editor = self
        win.bind("<Destroy>", self.dispose, add="+")
        win.bind("<Control-z>", lambda _: self.undo())
        for key, step in (("<Left>", -1), ("<Right>", 1)):
            win.bind(key, lambda e, k=step: self.move(k) if e.widget != self.entry else None)
        px = lambda value: ui.pixels(win, value)
        self.size = px(196), px(165)
        title = tk.Frame(win, bg=ui.PANEL)
        title.pack(fill="x")
        ui.label(title, "镜头边界", bold=True, size=13).pack(side="left")
        self.summary = ui.label(title, fg=ui.ACCENT)
        self.summary.pack(side="right")
        ui.label(win, "切点是新镜头的第一帧。比较相邻画面，在右图所示帧添加或删除切点。",
                 size=8, fg=ui.SUB).pack(fill="x", pady=(5, 10))
        body = tk.Frame(win, bg=ui.PANEL)
        body.pack(fill="x")
        self.captions, self.previews = [], []
        for i in range(2):
            box = tk.Frame(body, bg=ui.STAGE, width=self.size[0], height=self.size[1]+px(25))
            box.pack(side="left", padx=(0, 6))
            box.pack_propagate(False)
            title = ui.label(box, size=8, fg=ui.ACCENT if i else ui.SUB, bg=ui.SOFT, anchor="center")
            title.pack(fill="x", ipady=2)
            self.captions.append(title)
            image = ui.label(box, size=8, fg=ui.SUB, anchor="center")
            image.pack(fill="both", expand=True)
            self.previews.append(image)
        right = tk.Frame(body, bg=ui.BG, width=px(170), height=self.size[1]+px(25))
        right.pack(side="left", fill="both", expand=True)
        right.pack_propagate(False)
        self.heading = ui.label(right, size=8, bg=ui.SOFT, anchor="center", fg=ui.SUB)
        self.heading.pack(fill="x", ipady=2)
        self.pages = tk.Frame(right, bg=ui.BG)
        self.back = ui.button(self.pages, "上一页", lambda: self.change_page(-1), "subtle", pady=1, padx=4)
        self.back.pack(side="left")
        self.forward = ui.button(self.pages, "下一页", lambda: self.change_page(1), "subtle", pady=1, padx=4)
        self.forward.pack(side="right")
        scrollbar = ttk.Scrollbar(right, orient="vertical")
        self.list = tk.Listbox(right, width=1, height=1, bd=0, highlightthickness=0,
                               bg=ui.BG, fg=ui.TEXT, selectbackground=ui.DEEP, selectforeground=ui.ACCENT,
                               font=(ui.FONT, 9), relief="flat", activestyle="none", exportselection=False,
                               yscrollcommand=scrollbar.set)
        scrollbar.configure(command=self.list.yview)
        self.scrollbar = scrollbar
        scrollbar.pack(side="right", fill="y")
        self.list.pack(fill="both", expand=True)
        self.list.bind("<<ListboxSelect>>", self.pick)
        row = tk.Frame(win, bg=ui.PANEL)
        row.pack(fill="x", pady=(9, 5))
        self.frame_var = tk.StringVar(win)
        self.before = ui.button(row, "上一帧", lambda: self.move(-1), pady=3)
        self.before.pack(side="left")
        self.entry = ui.entry(row, self.frame_var, 9)
        self.entry.pack(side="left", padx=(6, 3), ipady=3)
        self.entry.bind("<Return>", lambda _: self.go())
        ui.label(row, f"/ {self.total}", fg=ui.SUB, size=8).pack(side="left", padx=(0, 6))
        self.after = ui.button(row, "下一帧", lambda: self.move(1), pady=3)
        self.after.pack(side="left")
        ui.button(row, "删除切点", lambda: self.edit(False), pady=3).pack(side="right")
        ui.button(row, "添加切点", lambda: self.edit(True), "accent", pady=3).pack(side="right", padx=5)
        choices = tk.Frame(win, bg=ui.PANEL)
        choices.pack(fill="x", pady=(0, 5))
        self.copy = ui.button(choices, "复制现有切点", self.copy_result, pady=3)
        self.copy.pack(side="left")
        ui.enabled(self.copy, self.has_result)
        ui.button(choices, "清空切点", lambda: self.update((), "整条原片按一个镜头处理"), pady=3).pack(
            side="left", padx=5)
        self.automatic = ui.button(choices, "恢复自动", lambda: self.update(None, "重新分析时自动识别切镜"),
                                   pady=3)
        self.automatic.pack(side="left")
        self.undo_button = ui.button(choices, "撤销", self.undo, pady=3)
        self.undo_button.pack(side="right")
        self.note = ui.label(win, width=1, size=8, fg=ui.SUB)
        self.note.pack(fill="x")
        ui.line(win, 8)
        ui.label(win, "自定切点会替代自动识别。入点默认开启首镜，选段外的切点保留但不参与本次分析。\n"
                      "保存后需重新跟踪或分析才生效。现有三维、时间线、精修和导出仍沿用原结果。",
                 size=8, fg=ui.SUB, justify="left").pack(fill="x", pady=(0, 9))
        ui.button(win, "保存设置", self.save, "primary").pack(side="right")
        ui.button(win, "取消", win.destroy, "subtle").pack(side="right", padx=8)
        ui.label(win, f"当前选段   第 {self.first+1}–{self.stop} 帧", size=8, fg=ui.ACCENT).pack(side="left")
        self.show(self.frame)

    def dispose(self, event):
        if event.widget is self.win:
            self.win.shot_editor = None
            self.images = self.frame_var = None

    @property
    def active(self):
        return self.known if self.cuts is None else self.cuts

    def show(self, frame):
        self.frame = max(0, min(self.total-1, frame))
        self.frame_var.set(str(self.frame+1))
        self.captions[0].configure(text=f"上一帧   {self.frame}" if self.frame else "原片起点")
        pos = bisect_left(self.active, self.frame)
        match = pos < len(self.active) and self.active[pos] == self.frame
        self.captions[1].configure(text=f"当前帧   {self.frame+1}" + ("   ·   切点" if match else ""))
        ui.enabled(self.before, self.frame > 0)
        ui.enabled(self.after, self.frame < self.total-1)
        ui.enabled(self.undo_button, bool(self.history))
        ui.enabled(self.automatic, self.cuts is not None)
        self.summary.configure(text="自动识别" if self.cuts is None else
                               f"自定   ·   全片 {len(self.cuts)} 个切点   ·   选段 {count_in(self.cuts, self.first, self.stop)+1} 镜")
        self.heading.configure(text=f"{'现有结果' if self.cuts is None else '自定切点'}   ·   {len(self.active)}")
        page = max(0, min(pos, len(self.active)-1)) // self.PAGE
        if self.page != page or self.rows is not self.active:
            self.page, self.rows = page, self.active
            self.list.configure(state="normal")
            self.list.delete(0, "end")
            if len(self.active) > self.PAGE:
                self.pages.pack(side="bottom", fill="x", before=self.scrollbar)
                ui.enabled(self.back, page > 0)
                ui.enabled(self.forward, (page+1)*self.PAGE < len(self.active))
            else:
                self.pages.pack_forget()
            if self.active:
                self.list.insert("end", *(f"   第 {i+1} 帧" + ("" if self.first < i < self.stop else "  ·  段外")
                                           for i in self.active[page*self.PAGE:(page+1)*self.PAGE]))
            else:
                self.list.insert("end", "   暂无切点" if self.cuts is None else "   全片单镜头")
                self.list.configure(state="disabled")
        self.list.selection_clear(0, "end")
        if self.active:
            row = min(pos, len(self.active)-1) % self.PAGE
            self.list.see(row)
            self.list.activate(row)
            if match:
                self.list.selection_set(row)
        if self.cuts is None:
            source = f"可复制第 {self.start+1}–{self.end} 帧的结果。" if self.has_result else ""
            self.note.configure(text=source+"直接增删会沿用已有切点并切换为自定。", fg=ui.SUB)
        else:
            self.note.configure(text="点右侧切点跳转。输入原片帧号，按回车预览或直接添加、删除。", fg=ui.SUB)
        self.preview()

    def preview(self):
        if self.loading is not None or self.displayed == self.frame:
            return
        for label in self.previews:
            label.configure(image="", text="读取画面…")
        frame = self.loading = self.frame
        media, size = self.media, self.size
        def done(pair, error):
            self.loading = self.displayed = None
            if not self.win.winfo_exists():
                return
            if self.frame != frame:
                self.preview()
                return
            if error:
                for label in self.previews:
                    label.configure(image="", text="读取失败，按回车重试")
                return
            self.images = [ImageTk.PhotoImage(image, master=self.win) if image else None for image in pair]
            self.displayed = frame
            for label, image in zip(self.previews, self.images):
                label.configure(image=image or "", text="" if image else "没有上一帧")
        self.studio.inspect_media(lambda _: _pair(media, frame, size), done)

    def pick(self, _event):
        selected = self.list.curselection()
        if selected and self.active:
            self.show(self.active[self.page*self.PAGE+selected[0]])

    def change_page(self, step):
        self.show(self.active[(self.page+step)*self.PAGE])

    def move(self, step):
        self.show(self.frame+step)
        return "break"

    def go(self):
        try:
            n = int(self.frame_var.get().strip())
        except ValueError:
            n = 0
        if not 1 <= n <= self.total:
            self.note.configure(text=f"请输入 1–{self.total} 的原片帧号", fg=ui.WARN)
            return False
        self.show(n-1)
        return True

    def update(self, value, message):
        if value != self.cuts:
            self.history.append(self.cuts)
            del self.history[:-16]
            self.cuts = value
        self.show(self.frame)
        self.note.configure(text=message, fg=ui.ACCENT)

    def copy_result(self):
        # A partial track contains no observations before or after its span.
        before = self.active[:bisect_right(self.active, self.start)]
        after = self.active[bisect_left(self.active, self.end):]
        self.update(before+self.known+after, f"已复制第 {self.start+1}–{self.end} 帧的 {len(self.known)} 个切点，保留范围外的设置")

    def edit(self, add):
        if not self.go():
            return
        frame, active = self.frame, self.active
        if frame == 0:
            self.note.configure(text="第 1 帧始终是首镜起点，无需添加或删除", fg=ui.WARN)
            return
        pos = bisect_left(active, frame)
        match = pos < len(active) and active[pos] == frame
        if match == add:
            self.note.configure(text="该帧已有切点" if add else "该帧没有切点可删除", fg=ui.WARN)
            return
        value = active[:pos]+(frame,)+active[pos:] if add else active[:pos]+active[pos+1:]
        extra = "" if self.first < frame < self.stop else "   ·   不在本次选段的切点范围内"
        self.update(value, f"已{'添加' if add else '删除'}第 {frame+1} 帧的切点"+extra)

    def undo(self):
        if self.history:
            self.cuts = self.history.pop()
            self.show(self.frame)

    def save(self):
        self.win.destroy()
        self.commit(self.cuts)
