"""Opt-in Studio updates. Only the Tk thread owns UI objects."""
from __future__ import annotations

from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
import os
import webbrowser

import gnm_update as up
from gnmstudio import __version__
from desktop import components as ui


MODES = (
    ("manual", "手动检查", "只在点击检查或下载时连接 GitHub"),
    ("notify", "有新版时提醒我", "启动时检查，每 24 小时最多一次"),
    ("auto", "自动下载并更新", "启动时检查，下载完成后在下次启动时安装"),
)


def _fetch(root, current, auto, item, cancel, events):
    """No Tk objects in this function or its arguments."""
    try:
        if item is None:
            item = up.latest()
            if cancel.is_set():
                raise up.UpdateError("已取消检查。")
            if (root / up.INDEX).is_file():
                up.state_dir(root)
                up._write(up._state(root, "checked.json"), {"time": int(time.time()),
                                                            "latest": item.version})
            if up.version(item.version) <= up.version(current):
                events.put(("current", None))
                return
            if not auto:
                events.put(("available", item))
                return
            events.put(("starting", item))
        def progress(done, total):
            events.put(("progress", (done, total)))
        up.stage(root, item, progress, cancel)
        events.put(("staged", item))
    except Exception as exc:
        events.put(("error", up._message(exc)))


class Updates:
    def __init__(self, studio, root):
        self.studio, self.root = studio, Path(root)
        self.events = queue.SimpleQueue()
        self.cancel = threading.Event()
        self.window = self.available = self.scheduled = self.backup = None
        self.message = "可手动检查是否有新版本。"
        self.pct = 0
        self.running = self.failed = False
        self.mode = up.settings(self.root)
        self.supported = self._installation()
        self._local_status()

    def _installation(self):
        try:
            return up.installed(self.root)["version"] == __version__
        except (ValueError, OSError):
            return False

    def _local_status(self):
        if not self.supported:
            last = up.last_result(self.root)
            if "自动更新已暂停" in last:
                self.message = last
                self.failed = True
            else:
                self.message = "未找到匹配的更新清单。可检查版本，请通过发布页更新。"
            return
        try:
            self.scheduled = up.pending(self.root)
            self.backup = up.optional_previous(self.root)
            if self.scheduled:
                verb = "更新到" if self.scheduled["action"] == "upgrade" else "恢复到"
                self.message = f"已就绪，下次启动将{verb} {self.scheduled['version']}。"
            else:
                self.message = up.last_result(self.root) or self.message
        except (ValueError, OSError) as exc:
            self.message = up._message(exc)
            self.failed = True

    def startup(self):
        if self.mode == "manual" and "自动更新已暂停" in self.message:
            self._badge("更新已暂停")
        if not self.supported or self.failed or self.scheduled or self.mode == "manual":
            return
        try:
            check = up._read(up._state(self.root, "checked.json"))
            age = time.time() - int(check["time"])
            if 0 <= age < 86400:
                if up.version(check["latest"]) > up.version(__version__):
                    self.message = f"检测到版本 {check['latest']}，可重新检查并下载。"
                    self._badge("发现新版")
                else:
                    self.message = "过去 24 小时内已检查，当前已是最新版本。"
                return
        except (OSError, TypeError, KeyError, ValueError, OverflowError):
            pass
        self.check(background=True)

    def _badge(self, text=""):
        widget = getattr(self.studio, "update_badge", None)
        if widget is None:
            return
        if not text:
            widget.pack_forget()
        else:
            widget.configure(text=text)
            widget.pack(side="right", before=self.studio.release_btn, padx=4)

    def check(self, *, background=False, download=False):
        if self.running or self.scheduled or self.studio.closing:
            return
        item = self.available if download else None
        if download and (not self.supported or item is None):
            return
        self.available = None
        self.message = "正在下载程序更新…" if item else "正在检查 GitHub 正式版…"
        self.pct = 0
        self.failed, self.running = False, True
        self.cancel.clear()
        self._display()
        threading.Thread(target=_fetch, name="GNM-update", daemon=True,
                         args=(self.root, __version__, background and self.mode == "auto",
                               item, self.cancel, self.events)).start()

    def poll(self):
        if not self.running:
            return
        changed = False
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            changed = True
            if kind == "progress":
                done, total = value
                self.pct = 100 * done / total
                self.message = (f"正在下载　{done / up.MIB:.1f} / {total / up.MIB:.1f} MiB"
                                if done < total else "下载完成，正在核验程序文件…")
                continue
            if kind == "starting":
                self.message = "正在自动下载 " + value.version + "…"
                continue
            self.running = False
            if kind == "current":
                self.message = "当前已是最新正式版。"
                self._badge()
            elif kind == "available":
                self.available = value
                self.message = f"发现新版 {value.version}　·　{value.size / up.MIB:.1f} MiB"
                if not self.supported:
                    self.message += "。请前往发布页下载。"
                self._badge("发现新版")
            elif kind == "staged":
                self._local_status()
                self._badge("更新就绪")
            else:
                self.failed = not self.cancel.is_set()
                self.pct = 0
                self.message = value
                self._badge("更新重试" if self.failed else "")
        if changed:
            self._display()

    def _mode(self):
        choice = self.mode_var.get()
        try:
            up.set_settings(self.root, choice)
        except (ValueError, OSError) as exc:
            self.mode_var.set(self.mode)
            self._error(exc)
            return
        self.mode = choice
        if self.scheduled:
            self._local_status()
        elif choice == "manual":
            self.message = "已关闭自动联网检查。"
            self.failed = False
            self._badge()
        else:
            self.check(background=True)
        self._display()

    def _error(self, exc):
        self.message, self.failed = up._message(exc), True
        self._display()

    def _primary(self):
        if self.running:
            self.cancel.set()
            self.message = "正在取消，请稍候…"
            self._display()
        elif self.scheduled:
            try:
                up.cancel_pending(self.root)
                self.scheduled = self.available = None
                self.failed = False
                self.message, self.pct = "已取消下次启动时的操作。", 0
                self._badge()
                self._display()
            except (OSError, ValueError) as exc:
                self._error(exc)
        else:
            self.check(download=bool(self.available and self.supported))

    def _rollback(self):
        if not self.backup or self.running or self.scheduled:
            return
        if not messagebox.askyesno("回退程序版本",
                f"下次启动时恢复到 {self.backup['version']} 并暂停自动更新？\n"
                "工程、模型、运行环境和个人配置均保留。", parent=self.window):
            return
        try:
            up.schedule_restore(self.root)
            self._local_status()
            self._badge("回退就绪")
            self._display()
        except (OSError, ValueError) as exc:
            self._error(exc)

    def _open_release(self):
        url = up.HOME + "/releases/latest"
        try:
            if os.name == "nt":
                os.startfile(url)
            elif not webbrowser.open(url):
                raise OSError
        except OSError:
            messagebox.showerror("未能打开浏览器", "请手动打开\n" + url, parent=self.window)

    def _display(self):
        if self.window is None or not self.window.winfo_exists():
            return
        self.status.config(text=self.message, fg=ui.WARN if self.failed else ui.ACCENT)
        self.progress.configure(value=self.pct)
        for btn in self.switches:
            btn.configure(state="normal" if self.supported and not self.running else "disabled")
        verb = ("取消任务" if self.running else "取消下次操作" if self.scheduled
                else "下载并安排更新" if self.available and self.supported else "检查更新")
        self.primary.configure(text=verb)
        ui.enabled(self.primary, not self.running or not self.cancel.is_set())
        ui.enabled(self.undo, bool(self.backup and not self.running and not self.scheduled))

    def show(self, owner=None):
        if self.studio.closing:
            return
        if self.window is not None and self.window.winfo_exists():
            self.window.lift()
            return
        self.studio.pause()
        previous = owner.focus_lastfor() if owner is not None else None
        pop = self.window = self.studio.dialog("GNM Studio   ·   软件更新")
        # Both windows are children of the Studio root. transient() only
        # affects stacking, so explicitly follow the parent dialog's lifetime.
        owner_gone = False
        def close_with_owner(event):
            nonlocal owner_gone
            if event.widget is owner:
                owner_gone = True
                if pop.winfo_exists():
                    pop.destroy()

        if owner is not None:
            pop.transient(owner)
            binding = owner.bind("<Destroy>", close_with_owner, add="+")

        def release(event):
            if event.widget is not pop:
                return
            self.window = None
            self.mode_var = self.status = self.progress = self.primary = self.undo = None
            self.switches = []
            restore = owner is not None and not owner_gone and owner.winfo_exists()
            if restore:
                ui.unbind_one(owner, "<Destroy>", binding)
            if self.studio.closing:
                return
            if restore:
                owner.grab_set()
                (previous if previous is not None and previous.winfo_exists() else owner).focus_set()
            elif self.studio.root.winfo_exists():
                self.studio.root.focus_set()
        pop.bind("<Destroy>", release, add="+")
        head = tk.Frame(pop, bg=ui.PANEL)
        head.pack(fill="x")
        ui.label(head, "软件更新", bold=True, size=14).pack(side="left")
        ui.label(head, "GNM Studio   /   " + __version__, mono=True, fg=ui.ACCENT).pack(side="right")
        ui.label(pop, "GitHub   ·   " + up.REPOSITORY, size=8, fg=ui.SUB).pack(fill="x", pady=(5, 10))
        box = tk.Frame(pop, bg=ui.SOFT, padx=12, pady=10)
        box.pack(fill="x")
        self.status = ui.label(box, "", wraplength=ui.pixels(pop, 420), justify="left")
        self.status.pack(fill="x")
        self.progress = ttk.Progressbar(box, maximum=100, length=ui.pixels(pop, 400))
        self.progress.pack(fill="x", pady=(8, 0))
        self.mode_var = tk.StringVar(pop, self.mode)
        self.switches = []
        ui.label(pop, "检查方式", bold=True).pack(fill="x", pady=(14, 5))
        for key, text, detail in MODES:
            row = tk.Frame(pop, bg=ui.PANEL)
            row.pack(fill="x", pady=3)
            control = ttk.Radiobutton(row, text=text, value=key, variable=self.mode_var, command=self._mode)
            control.pack(side="left")
            ui.label(row, detail, size=8, fg=ui.SUB).pack(side="right", padx=(14, 0))
            self.switches.append(control)
        ui.line(pop, 9)
        ui.label(pop, "更新只替换程序文件，保留工程、设置、模型和 Python 环境。"
                 "下载完成后请先保存工作，正常退出，再双击 GNM-Studio.exe。"
                 "检查更新时不会上传素材、文件路径或设备信息。",
                 fg=ui.SUB, size=9, justify="left", wraplength=ui.pixels(pop, 425)).pack(fill="x")
        actions = tk.Frame(pop, bg=ui.PANEL)
        actions.pack(fill="x", pady=(14, 0))
        self.primary = ui.button(actions, "检查更新", self._primary, "primary")
        self.primary.pack(side="right")
        ui.button(actions, "关闭", pop.destroy, "subtle").pack(side="right", padx=6)
        ui.button(actions, "发布页 ↗", self._open_release, "subtle").pack(side="left")
        self.undo = ui.button(actions, "回退版本", self._rollback)
        self.undo.pack(side="left", padx=6)
        self._display()
        self.primary.focus_set()
