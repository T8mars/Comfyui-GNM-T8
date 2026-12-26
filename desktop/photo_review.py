"""Non-destructive photo selection. No model or image decoding runs on Tk's thread."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageOps, ImageTk
from desktop import components as ui
from desktop import workflow as wf


def observations(engine, take, track, count, offset, progress):
    """Align partial results with the entire imported photo list."""
    valid = np.full(count, -1, np.int8)
    errors = np.full(count, np.nan)
    result = take if take is not None else track
    note = ""
    if result is not None:
        ids = slice(offset, offset+len(result))
        valid[ids] = result.valid
        if take is not None and take.meta.get("landmark_indices"):
            try:
                values = engine().reprojection_errors(take, progress=progress)
                errors[ids] = np.where(take.valid, values, np.nan)
            except wf.Cancelled:
                raise
            except (OSError, ValueError, RuntimeError):
                note = "误差暂不可用，仍可整理照片"
    return valid, errors, note


def _thumbnail(path, extent):
    with Image.open(path) as original:
        original.draft("RGB", (extent*2, extent*2))
        image = ImageOps.exif_transpose(original)
        image.thumbnail((extent, extent), Image.Resampling.LANCZOS)
        return image.convert("RGB")


class PhotoReview:
    """Keep edits private until the caller commits a successful replacement."""
    PAGE = 100

    def __init__(self, studio, values, apply, previous=None):
        self.studio, self.paths = studio, studio.media.paths
        self.valid, self.errors, note = values
        self.count = len(self.paths)
        self.apply = apply
        self.history = []
        self.order = np.arange(self.count, dtype=np.int32)
        self.keep = np.ones(self.count, bool)
        self.current = studio.frame
        if previous is not None:
            self.order, self.keep, self.current = previous
        self.loading = self.displayed = self.image = None
        self.win = win = studio.dialog("整理参考照片")
        win.photo_review = self
        win.bind("<Destroy>", self.dispose, add="+")
        px = lambda size: ui.pixels(win, size)
        self.extent = px(180)
        title = tk.Frame(win, bg=ui.PANEL)
        title.pack(fill="x")
        ui.label(title, "整理参考照片", size=13, bold=True).pack(side="left")
        self.summary = ui.label(title, fg=ui.ACCENT)
        self.summary.pack(side="right")
        ui.label(win, "点照片预览，勾选要保留的照片。误差是原三维结果与定位关键点的中位距离，单位为像素。",
                 size=8, fg=ui.SUB).pack(fill="x", pady=(5, 9))
        body = tk.Frame(win, bg=ui.PANEL)
        body.pack(fill="x")
        preview = tk.Frame(body, bg=ui.STAGE, width=self.extent, height=self.extent)
        preview.pack(side="left", padx=(0, 10))
        preview.pack_propagate(False)
        self.preview = ui.label(preview, "载入预览…", bg=ui.STAGE, fg=ui.SUB, anchor="center", size=8)
        self.preview.pack(fill="both", expand=True)
        style = ttk.Style(win)
        style.configure("Photos.Treeview", background=ui.BG, fieldbackground=ui.BG, foreground=ui.TEXT,
                        bordercolor=ui.LINE, lightcolor=ui.LINE, darkcolor=ui.LINE, rowheight=px(26))
        style.map("Photos.Treeview", background=[("selected", ui.DEEP)], foreground=[("selected", ui.ACCENT)])
        style.configure("Photos.Treeview.Heading", background=ui.SOFT, foreground=ui.SUB, relief="flat",
                        font=(ui.FONT, 8), bordercolor=ui.LINE, lightcolor=ui.SOFT, darkcolor=ui.SOFT)
        style.map("Photos.Treeview.Heading", background=[("active", ui.SOFT)])
        self.table = tree = ttk.Treeview(body, show="tree headings", style="Photos.Treeview",
                                         columns=("number", "file", "valid", "error"), height=7, selectmode="browse")
        for key, label, width, align in (("#0", "保留", 48, "center"), ("number", "序号", 48, "center"),
                                         ("file", "文件", 185, "w"), ("valid", "状态", 72, "center"),
                                         ("error", "误差 · px", 82, "center")):
            tree.heading(key, text=label, anchor=align)
            tree.column(key, width=px(width), minwidth=px(28), anchor=align, stretch=key=="file")
        tree.tag_configure("invalid", foreground=ui.WARN)
        tree.tag_configure("excluded", foreground=ui.MUTED)
        scrollbar = ttk.Scrollbar(body, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        tree.pack(side="right", fill="both", expand=True)
        tree.bind("<<TreeviewSelect>>", self.selected)
        tree.bind("<Button-1>", self.click, add="+")
        tree.bind("<space>", lambda _: self.toggle())
        win.bind("<Control-z>", lambda _: self.undo())
        row = tk.Frame(win, bg=ui.PANEL)
        row.pack(fill="x", pady=7)
        self.buttons = {}
        for text, command in (("全选", lambda: self.select(True)), ("反选", self.select),
                              ("上移", lambda: self.move(-1)), ("下移", lambda: self.move(1)),
                              ("撤销", self.undo), ("还原", self.reset)):
            control = self.buttons[text] = ui.button(row, text, command, padx=9, pady=3)
            control.pack(side="left", padx=(0, 5))
        if self.count > self.PAGE:
            for text, delta in (("下一页", 1), ("上一页", -1)):
                control = self.buttons[text] = ui.button(row, text, lambda n=delta: self.page(n), "accent", padx=6)
                control.pack(side="right", padx=(5, 0))
        self.caption = ui.label(win, size=8, fg=ui.SUB, width=1)
        self.caption.pack(fill="x", pady=(0, 5))
        if note:
            ui.label(win, note, size=8, fg=ui.WARN).pack(fill="x")
        ui.line(win, 5)
        self.backup = tk.BooleanVar(win, True)
        ttk.Checkbutton(win, text="重算前另存工程快照（推荐）", variable=self.backup).pack(fill="x")
        ui.label(win, "仅调整当前工程中的引用，不移动或删除源照片。重算会清除选框，精修需要重新执行。\n"
                      "第一张照片决定画幅。更换首张后改为自动估计相机内参。没有定位观测时不显示误差。",
                 size=8, fg=ui.SUB, justify="left").pack(fill="x", pady=(3, 10))
        self.submit = ui.button(win, "保留并重算", self.commit, "primary")
        self.submit.pack(side="right")
        ui.button(win, "取消", win.destroy, "subtle").pack(side="right", padx=8)
        self.mode = studio.vars["mode"].get()
        self.note = ui.label(win, fg=ui.ACCENT, size=8)
        self.note.pack(side="left")
        self.redraw()

    def dispose(self, event):
        if event.widget is self.win:
            self.win.photo_review = None
            self.image = self.backup = None

    def redraw(self):
        tree = self.table
        tree.delete(*tree.get_children())
        self.position = int(np.flatnonzero(self.order == self.current)[0])
        start = self.position // self.PAGE * self.PAGE
        for i, ix in enumerate(self.order[start:start+self.PAGE], start):
            idx = int(ix)
            checked = bool(self.keep[idx])
            image = ui.glyph(tree, "check" if checked else "unchecked", ui.ACCENT if checked else ui.MUTED)
            status = int(self.valid[idx])
            text = "未分析" if status < 0 else "未检出" if not status else (
                "有效" if self.studio.take is not None else "已定位")
            tags = ("excluded",) if not checked else ("invalid",) if not status else ()
            error = f"{self.errors[idx]:.2f}" if np.isfinite(self.errors[idx]) else "—"
            tree.insert("", "end", iid=str(idx), image=image, tags=tags,
                        values=(i+1, self.paths[idx].name, text, error))
        tree.selection_set(str(self.current))
        tree.focus(str(self.current))
        tree.see(str(self.current))
        if self.count > self.PAGE:
            ui.enabled(self.buttons["上一页"], start > 0)
            ui.enabled(self.buttons["下一页"], start+self.PAGE < self.count)
        total = int(self.keep.sum())
        ui.enabled(self.buttons["撤销"], bool(self.history))
        ui.enabled(self.submit, bool(total))
        self.summary.configure(text=f"保留 {total} / {self.count} 张")
        self.note.configure(text=f"按「{self.mode}」重新计算三维结果" if total else "请至少保留一张照片",
                            fg=ui.ACCENT if total else ui.WARN)
        self.focus_row()

    def selected(self, _evt):
        selected = self.table.selection()
        if selected and int(selected[0]) != self.current:
            self.current = int(selected[0])
            self.position = int(np.flatnonzero(self.order == self.current)[0])
            self.focus_row()

    def focus_row(self):
        ui.enabled(self.buttons["上移"], self.position > 0)
        ui.enabled(self.buttons["下移"], self.position+1 < self.count)
        self.caption.configure(text=f"原序号 {self.current+1}     {self.paths[self.current].name}")
        if self.current == self.displayed:
            if self.image is not None:
                self.preview.configure(image=self.image, text="")
            else:
                self.preview.configure(image="", text="无法预览此照片")
            return
        self.preview.configure(image="", text="载入预览…")
        if self.loading is not None:
            return
        current = self.loading = self.current
        path, extent = self.paths[current], self.extent
        def done(image, error):
            self.loading = None
            if not self.win.winfo_exists():
                return
            if self.current != current:
                self.focus_row()
                return
            self.displayed = current
            if error:
                self.image = None
                self.preview.configure(image="", text="无法预览此照片")
            else:
                self.image = ImageTk.PhotoImage(image, master=self.win)
                self.preview.configure(image=self.image, text="")
        self.studio.inspect_media(lambda _: _thumbnail(path, extent), done)

    def click(self, event):
        row = self.table.identify_row(event.y)
        if row and self.table.identify_column(event.x) == "#0":
            self.current = int(row)
            return self.toggle()

    def page(self, delta):
        index = max(0, min(self.count-1, (self.position//self.PAGE+delta)*self.PAGE))
        self.current = int(self.order[index])
        self.redraw()

    def remember(self):
        self.history.append((self.order.copy(), np.packbits(self.keep), self.current))
        del self.history[:-16]

    def toggle(self):
        self.remember()
        self.keep[self.current] = not self.keep[self.current]
        self.redraw()
        return "break"

    def select(self, all_items=False):
        self.remember()
        if all_items:
            self.keep.fill(True)
        else:
            self.keep = ~self.keep
        self.redraw()

    def move(self, delta):
        a, b = self.position, self.position+delta
        if 0 <= b < self.count:
            self.remember()
            self.order[[a, b]] = self.order[[b, a]]
            self.redraw()

    def undo(self):
        if self.history:
            self.order, bits, self.current = self.history.pop()
            self.keep = np.unpackbits(bits, count=self.count).astype(bool)
            self.redraw()

    def reset(self):
        self.remember()
        self.keep.fill(True)
        self.order = np.arange(self.count, dtype=np.int32)
        self.redraw()

    def commit(self):
        chosen = self.order[self.keep[self.order]].tolist()
        if chosen:
            save_first = self.backup.get()
            previous = self.order, self.keep, self.current
            self.win.destroy()
            self.apply(chosen, save_first, previous)
