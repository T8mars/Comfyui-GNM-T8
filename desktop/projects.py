"""Local project snapshot browser. Read only manifests, never decode media to populate the list."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path, PureWindowsPath
import re
import threading
import tkinter as tk
from tkinter import ttk, messagebox

from gnmstudio._files import is_junction
from desktop import components as ui
from desktop import workflow as wf

_SUMMARY_LIMIT = 2 * 1024 * 1024
_PAGE = 80


@dataclass(frozen=True)
class Snapshot:
    path: Path
    modified: int
    label: str
    kind: str
    detail: str = ""
    problem: str = ""
    names: tuple[str, ...] = ()

    @property
    def saved(self):
        try:
            return datetime.fromtimestamp(self.modified / 1e9).strftime("%Y-%m-%d  %H:%M:%S")
        except (OSError, ValueError, OverflowError):
            return "时间未知"

    @cached_property
    def keywords(self):
        # Search full basenames, never their containing folders or a shortened preview.
        return "\n".join((self.label, self.path.parent.name, self.kind, self.detail, *self.names)).casefold()

    def matches(self, words):
        return all(w in self.keywords for w in words)

    def describe(self, words):
        note = self.problem or self.detail or self.path.parent.name
        visible = " ".join((self.label, self.kind, note)).casefold()
        for word in words:
            if word in visible:
                continue
            for name in self.names:
                if word in name.casefold():
                    return f"匹配   {name}   ·   {note}"
        return note


def _plain(text, width=92):
    if not isinstance(text, str):
        return ""
    compact = " ".join(text[:512].encode("utf8", "replace").decode("utf8").replace("\0", "").split())
    return compact if len(compact) <= width else compact[:width-1] + "…"


def _summary(path):
    directory = path.parent.name
    match = re.fullmatch(r"(.+)_\d{8}_\d{6}(?:_(\d{2,}))?", directory)
    title = _plain(match[1] if match else directory)
    suffix = "   #" + _plain(match[2], 8) if match and match[2] else ""
    title += suffix
    modified = 0
    try:
        stat = path.stat()
        modified = stat.st_mtime_ns
        if stat.st_size > 64 * 1024**2:
            raise ValueError
        if stat.st_size > _SUMMARY_LIMIT:
            return Snapshot(path, modified, title, "大型工程", "打开时再读取完整清单")
        with path.open("rb") as f:
            raw = f.read(_SUMMARY_LIMIT + 1)
        if len(raw) > _SUMMARY_LIMIT:
            return Snapshot(path, modified, title, "大型工程", "打开时再读取完整清单")
        data = json.loads(raw.decode("utf-8-sig"))
        if (not isinstance(data, dict) or data.get("format") != "gnm-studio"
                or data.get("version") != 1 or not isinstance(data.get("state"), dict)
                or not isinstance(data.get("sources"), list)):
            raise ValueError
        contents = data.get("contents", [])
        if not isinstance(contents, list):
            raise ValueError
        state, sources = data["state"], data["sources"]
        saved_name = state.get("snapshot_name")
        if isinstance(saved_name, str) and saved_name.strip():
            title = wf.snapshot_title(saved_name) + suffix
        if any(not isinstance(p, str) or not p or "\x00" in p for p in sources):
            raise ValueError
        names = [_plain(PureWindowsPath(p).name, 512) for p in sources]
        if "original" in contents:
            kind = "精修"
        elif "take" in contents:
            kind = "三维表演"
        elif "track" in contents:
            kind = "跟踪"
        else:
            kind = "素材" if sources else "工程"
        detail = []
        if sources:
            detail.append(_plain(names[0], 55))
            if len(sources) > 1:
                detail.append(f"{len(sources)} 张")
        if "card" in contents:
            role = _plain(state.get("card_name"), 512)
            if role:
                names.append(role)
            detail.append("目标   " + (_plain(role, 36) or "已保存"))
        lo, hi = state.get("first"), state.get("last")
        if type(lo) is int and type(hi) is int and 0 <= lo <= hi <= 2_000_000_000:
            detail.append(f"第 {lo+1}–{hi+1} 帧" if lo != hi else f"第 {lo+1} 帧")
        return Snapshot(path, modified, title, kind, "   ·   ".join(detail), names=tuple(names))
    except OSError:
        return Snapshot(path, modified, title, "无法读取", problem="读取失败，请检查目录权限或刷新列表。")
    except (ValueError, RecursionError):
        return Snapshot(path, modified, title, "需检查", problem="无法识别工程清单，请检查文件或选用其他快照。")


def scan(directory, stopped):
    """One level only. Keep the worker interruptible when a large library is closed."""
    if not directory.exists():
        return []
    found = []
    with os.scandir(directory) as entries:
        for child in entries:
            if stopped.is_set():
                return []
            if child.name.startswith(".gnm-"):
                continue
            try:
                if not child.is_dir(follow_symlinks=False) or is_junction(child):
                    continue
                path = Path(child.path) / "scene.json"
                if path.is_symlink() or not path.is_file():
                    continue
            except OSError:
                continue
            found.append(_summary(path))
    return sorted(found, key=lambda s: (s.modified, s.path.parent.name.casefold()), reverse=True)


def name_dialog(app):
    """Choosing a name is optional. Even a reused name creates a fresh snapshot."""
    app.pause()
    pop = app.dialog("命名保存工程")
    ui.label(pop, "命名保存", bold=True, size=13).pack(fill="x")
    ui.label(pop, "使用同一个名称时也会新建快照，已有工程保持不变。", fg=ui.SUB).pack(
        fill="x", pady=(5, 12))
    text = tk.StringVar(pop, app.snapshot_name or app.current_name())
    field = ui.entry(pop, text, width=46)
    field.pack(fill="x", ipady=5)
    note = ui.label(pop, fg=ui.SUB, size=8, justify="left", wraplength=ui.pixels(pop, 385))
    note.pack(fill="x", pady=(6, 12), anchor="w")
    row = tk.Frame(pop, bg=ui.PANEL)
    row.pack(fill="x")
    def save(_event=None):
        name = wf.snapshot_title(text.get())
        if name and len(text.get().strip()) <= wf.SNAPSHOT_TITLE_LIMIT:
            pop.destroy()
            app.save_project(name=name)
        return "break"
    ok = ui.button(row, "保存快照", save, "primary", icon="save")
    ok.pack(side="right")
    ui.button(row, "取消", pop.destroy, "subtle").pack(side="right", padx=(0, 7))
    def update(*_):
        if len(text.get().strip()) > wf.SNAPSHOT_TITLE_LIMIT:
            ui.enabled(ok, False)
            note.configure(text=f"名称最多 {wf.SNAPSHOT_TITLE_LIMIT} 个字符，请缩短后保存", fg=ui.WARN)
            return
        name = wf.snapshot_slug(wf.snapshot_title(text.get()))
        ui.enabled(ok, bool(name))
        note.configure(text=f"目录名将使用 {name} 加保存时间" if name else "请填写工程名称",
                       fg=ui.SUB if name else ui.WARN)
    ui.watch(pop, text, update)
    field.bind("<Return>", save)
    field.focus_set()
    field.selection_range(0, "end")
    update()
    return pop


class Browser:
    def __init__(self, app, reveal):
        self.app, self.reveal = app, reveal
        self.directory = Path(app.cfg["project"])
        self.stopped = threading.Event()
        self.items, self.filtered = [], []
        self.page = 0
        self.loading = False
        app.pause()
        pop = self.pop = app.dialog("工程快照")
        pop.bind("<Destroy>", self._closed, add="+")
        top = tk.Frame(pop, bg=ui.PANEL)
        top.pack(fill="x")
        ui.label(top, "工程快照", bold=True, size=14).pack(side="left")
        self.reload_button = ui.button(top, "刷新", self.refresh, "subtle", pady=3)
        self.reload_button.pack(side="right")
        self.where = ui.label(pop, _plain(str(self.directory)), fg=ui.SUB, size=8, width=1)
        self.where.pack(fill="x", pady=(3, 12))
        ui.tooltip(self.where, str(self.directory))
        search = tk.Frame(pop, bg=ui.PANEL)
        search.pack(fill="x", pady=(0, 8))
        ui.label(search, "查找", bold=True).pack(side="left", padx=(0, 8))
        self.query = tk.StringVar(pop, "")
        self.field = ui.entry(search, self.query, width=16)
        self.field.pack(side="left", fill="x", expand=True, ipady=4)
        ui.tooltip(self.field, "可查快照名、组内任一源文件名、角色或类型。多个词用空格分开。大型工程仅按目录名和类型查找。")
        self.clear_button = ui.button(search, "清除", self.clear_search, "subtle", pady=3)
        self.clear_button.pack(side="left", padx=6)
        ui.label(search, "最新保存优先", size=8, fg=ui.SUB).pack(side="right")
        area = tk.Frame(pop, bg=ui.PANEL)
        area.pack(fill="both", expand=True)
        px = lambda x: ui.pixels(pop, x)
        style = ttk.Style(pop)
        style.configure("Snapshots.Treeview", background=ui.PANEL, fieldbackground=ui.PANEL,
                        foreground=ui.TEXT, bordercolor=ui.LINE, rowheight=px(29), font=(ui.FONT, 9))
        style.configure("Snapshots.Treeview.Heading", foreground=ui.SUB, background=ui.SOFT,
                        font=(ui.FONT, 9, "bold"), padding=4, relief="flat")
        style.map("Snapshots.Treeview", foreground=[("selected", ui.ACCENT)],
                  background=[("selected", ui.DEEP)])
        self.table = table = ttk.Treeview(area, show="headings", selectmode="browse",
                                          columns=("name", "kind", "saved"), style="Snapshots.Treeview",
                                          height=7 if pop.winfo_screenheight() < px(820) else 9)
        for col, title, width in (("name", "快照名称", 304), ("kind", "内容", 96), ("saved", "保存时间", 184)):
            table.heading(col, text=title, anchor="w")
            table.column(col, width=px(width), minwidth=px(65), stretch=col == "name")
        scroll = ttk.Scrollbar(area, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        table.pack(side="left", fill="both", expand=True)
        table.tag_configure("warn", foreground=ui.WARN)
        table.tag_configure("active", foreground=ui.ACCENT)
        row = tk.Frame(pop, bg=ui.PANEL)
        row.pack(fill="x", pady=(5, 0))
        self.result = ui.label(row, "", width=1, size=8, fg=ui.SUB)
        self.result.pack(side="left", fill="x", expand=True)
        self.next = ui.button(row, "下一页", lambda: self.display(self.page+1), "subtle", pady=2)
        self.next.pack(side="right")
        self.prev = ui.button(row, "上一页", lambda: self.display(self.page-1), "subtle", pady=2)
        self.prev.pack(side="right")
        self.detail = ui.label(pop, "", anchor="w", width=1, size=9, fg=ui.SUB, bg=ui.BG, padx=8, pady=8)
        self.detail.pack(fill="x", pady=(6, 12))
        ui.tooltip(self.detail, self.detail_text)
        foot = tk.Frame(pop, bg=ui.PANEL)
        foot.pack(fill="x")
        self.choose = ui.button(foot, "打开快照", self.open, "primary", icon="folder")
        self.choose.pack(side="right")
        ui.button(foot, "取消", pop.destroy, "subtle").pack(side="right", padx=4)
        ui.button(foot, "其他工程…", self.browse, "normal").pack(side="left")
        self.folder = ui.button(foot, "所在目录", self.reveal_selected, "subtle")
        self.folder.pack(side="left", padx=4)
        self.save = ui.button(foot, "命名保存…", self.name_current, "accent", hint="保存当前工作区，不覆盖选中的快照")
        self.save.pack(side="left")
        ui.enabled(self.save, app.media is not None or app.take is not None or app.track is not None)
        ui.watch(pop, self.query, self.filter)
        table.bind("<<TreeviewSelect>>", self.selection)
        table.bind("<Double-1>", self.double_click)
        for widget in (table, self.field):
            widget.bind("<Return>", self.open)
        self.field.bind("<Down>", self.enter_list)
        pop.bind("<Control-f>", self.focus_search)
        pop.bind("<F5>", self.refresh)
        self.refresh()
        self.focus_search()

    def _closed(self, event):
        if event.widget is self.pop:
            self.stopped.set()

    def refresh(self, _event=None):
        if self.loading:
            return
        self.loading = True
        ui.enabled(self.reload_button, False)
        self.items = []
        self.filter()
        self.result.config(text="正在读取本地工程清单…", fg=ui.SUB)
        directory, stop = self.directory, self.stopped
        def ready(found, error):
            if stop.is_set() or not self.pop.winfo_exists():
                return
            self.loading = False
            ui.enabled(self.reload_button, True)
            self.items = found or []
            self.filter()
            if error:
                self.result.configure(text="无法读取工程目录，请检查路径与权限。", fg=ui.WARN)
        self.app.inspect_media(lambda _: scan(directory, stop), ready)
        return "break"

    def focus_search(self, _event=None):
        self.field.focus_set()
        self.field.selection_range(0, "end")
        return "break"

    def enter_list(self, _event=None):
        if self.filtered:
            self.table.focus_set()
        return "break"

    def clear_search(self):
        self.query.set("")
        self.focus_search()

    def filter(self, *_):
        words = self.query.get().casefold().split()
        ui.enabled(self.clear_button, bool(self.query.get()))
        self.filtered = [p for p in self.items if p.matches(words)] if words else self.items
        self.display(0)

    def display(self, page):
        rows = self.filtered
        pages = max(1, (len(rows)+_PAGE-1)//_PAGE)
        self.page = min(pages-1, max(0, page))
        first = self.page * _PAGE
        self.table.delete(*self.table.get_children())
        for index, item in enumerate(rows[first:first+_PAGE], first):
            active = item.path == self.app.doc_path
            title = ("当前  ·  " if active else "") + item.label
            tag = "warn" if item.problem else "active" if active else "normal"
            self.table.insert("", "end", iid=str(index), values=(title, item.kind, item.saved), tags=(tag,))
        if rows:
            self.table.focus(str(first))
            self.table.selection_set(str(first))
            self.table.see(str(first))
            summary = f"{len(rows)} 个快照" + (f"   ·   第 {self.page+1} / {pages} 页" if pages > 1 else "")
        else:
            summary = "没有匹配的快照" if self.items else "暂无快照，按 Ctrl+S 保存当前工程"
        if not self.loading:
            self.result.configure(text=summary, fg=ui.SUB)
        ui.enabled(self.prev, self.page > 0)
        ui.enabled(self.next, self.page+1 < pages)
        self.selection()

    def selected(self):
        ids = self.table.selection()
        return self.filtered[int(ids[0])] if ids else None

    def detail_text(self):
        item = self.selected()
        if item is None:
            return "只列出工程目录中的快照。外部工程可用「其他工程…」打开。"
        return item.describe(self.query.get().casefold().split()) + "\n" + str(item.path)

    def selection(self, _event=None):
        item = self.selected()
        self.detail.configure(text=self.detail_text().splitlines()[0],
                              fg=ui.WARN if item and item.problem else ui.SUB)
        ui.enabled(self.choose, bool(item and not item.problem))
        ui.enabled(self.folder, bool(item))

    def double_click(self, event):
        row = self.table.identify_row(event.y)
        if row:
            self.table.selection_set(row)
            self.open()

    def reveal_selected(self):
        item = self.selected()
        if item:
            try:
                if not item.path.parent.is_dir():
                    raise FileNotFoundError("快照目录已移动，请刷新列表。")
                self.reveal(item.path.parent)
            except OSError as error:
                messagebox.showerror("无法打开目录", str(error), parent=self.pop)

    def name_current(self):
        self.pop.destroy()
        self.app.name_project()

    def browse(self):
        self.pop.destroy()
        self.app.open_project()

    def open(self, _event=None):
        item = self.selected()
        if item and not item.problem:
            self.pop.destroy()
            self.app.open_project(item.path)
        return "break"
