"""Local author panel. Links are used only by explicit open and copy actions."""
from __future__ import annotations

import tkinter as tk
from urllib.parse import urlsplit
import webbrowser

from . import components as ui


AUTHOR = "By:T8star"
LINKS = (
    ("B站", "https://space.bilibili.com/385085361"),
    ("Youtube", "https://www.youtube.com/@T8star-Aix/"),
    ("API", "https://api.seedance.nz/sign-up?aff=5f4w"),
    ("免费画廊", "https://www.openzhenzhen.com"),
    ("在线AI应用", "https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121"),
    ("ComfyUI整合包", "https://pan.quark.cn/s/264edb7e36bd"),
    ("huggingface", "https://huggingface.co/t8star"),
)


def _key_action(widget, sequence, callback):
    def run(_event):
        callback()
        return "break"
    widget.bind(sequence, run)


def _action(parent, caption, command, kind="normal", **options):
    action = ui.button(parent, caption, command, kind, **options)
    for key in ("<Return>", "<KP_Enter>", "<space>"):
        _key_action(action, key, action.invoke)
    return action


def author_button(parent, studio, previous=None):
    def open_panel():
        if studio.busy or studio.closing:
            return
        if previous is not None:
            previous.destroy()
        show(studio)

    return _action(parent, AUTHOR, open_panel, "accent", font=(ui.MONO, 9, "bold"),
                   padx=7, pady=2, hint="作者、资源链接与软件更新")


def brand(bar, studio):
    """Keep the byline available even when space for the wordmark is limited."""
    panel = tk.Frame(bar, bg=bar["bg"])
    panel.pack(side="left", padx=(0, 9))
    logo = ui.label(panel, image=studio.brand)
    title = ui.label(panel, "GNM", bold=True, size=14)
    subtitle = ui.label(panel, "STUDIO", fg=ui.ACCENT, mono=True, bold=True, size=12)
    byline = author_button(panel, studio)
    parts = ((logo, 6), (title, 4), (subtitle, 9))
    for column, (part, gap) in enumerate(parts):
        part.grid(row=0, column=column, padx=(0, gap))
    byline.grid(row=0, column=3)

    def layout(event):
        # Reserve room for all document actions before deciding which optional
        # parts of the wordmark to show. Never create another toolbar row.
        available = event.width - (bar.winfo_reqwidth() - panel.winfo_reqwidth())
        remaining = available - byline.winfo_reqwidth() - ui.pixels(bar, 35)
        for part, gap in parts:
            remaining -= part.winfo_reqwidth() + gap
            if remaining >= 0:
                part.grid()
            else:
                part.grid_remove()

    bar.bind("<Configure>", layout, add="+")
    return byline


def show(studio):
    """Build a modal with local domain previews and keyboard-accessible actions."""
    studio.pause()
    pop = studio.dialog("GNM Studio   ·   作者与资源")
    preview = tk.StringVar(pop, LINKS[0][1])
    notice = tk.StringVar(pop, "点击站点打开浏览器，或按 Ctrl+C 复制。")
    heading = tk.Frame(pop, bg=ui.PANEL)
    heading.pack(fill="x")
    ui.label(heading, image=ui.glyph(pop, "brand", ui.ACCENT, 30)).pack(side="left", padx=(0, 8))
    ui.label(heading, AUTHOR, mono=True, size=16, bold=True).pack(side="left")
    ui.label(heading, "作者与资源", fg=ui.SUB).pack(side="left", padx=9)

    def update():
        pop.destroy()
        studio.updates()

    updates = _action(heading, "软件更新", update, "accent", pady=4, padx=11)
    updates.pack(side="right")
    ui.line(pop, 10)
    table = tk.Frame(pop, bg=ui.PANEL)
    table.pack(fill="x")
    table.columnconfigure(1, weight=1)
    ui.line(pop, 9)
    ui.label(pop, "API 与在线AI应用的链接含邀请参数。", fg=ui.SUB, size=8).pack(fill="x")
    address = ui.entry(pop, preview, width=54)
    address.configure(state="readonly", readonlybackground=ui.BG, fg=ui.SUB,
                      font=(ui.MONO, 9), exportselection=False)
    address.pack(fill="x", ipady=4, pady=(4, 10))
    footer = tk.Frame(pop, bg=ui.PANEL)
    footer.pack(fill="x")
    status = ui.label(footer, textvariable=notice, fg=ui.SUB, size=8, width=1)
    status.pack(side="left", fill="x", expand=True)
    close = _action(footer, "关闭", pop.destroy, "normal", padx=16, pady=4)
    close.pack(side="right")

    def select(url):
        if preview.get() != url:
            preview.set(url)
            address.xview_moveto(0)

    def report(message, color):
        notice.set(message)
        status.configure(fg=color)

    def copy_link(name, url):
        select(url)
        try:
            pop.clipboard_clear()
            pop.clipboard_append(url)
        except tk.TclError:
            address.focus_set()
            address.selection_range(0, "end")
            report("剪贴板不可用，请从地址栏手动复制。", ui.WARN)
        else:
            report(f"已复制 {name} 链接", ui.ACCENT)

    def open_link(name, url):
        select(url)
        try:
            opened = webbrowser.open_new_tab(url)
        except (OSError, webbrowser.Error):
            opened = False
        if opened:
            report(f"已向浏览器发送 {name} 链接", ui.ACCENT)
        else:
            report("浏览器未打开，请复制链接后手动访问。", ui.WARN)

    def copy_preview():
        for name, url in LINKS:
            if preview.get() == url:
                copy_link(name, url)
                break

    # Keep Ctrl+C useful when hovering a domain without moving keyboard focus.
    # In the address field retain the text widget's native selection support.
    for button in (close, updates):
        _key_action(button, "<Control-c>", copy_preview)

    rows = []
    for index, (name, url) in enumerate(LINKS):
        launch = _action(table, name, lambda n=name, u=url: open_link(n, u), "subtle",
                         anchor="w", icon="export", font=(ui.FONT, 9, "bold"), pady=5)
        launch.grid(row=index, column=0, sticky="ew", pady=1, padx=(0, 13))
        host = ui.label(table, urlsplit(url).hostname, fg=ui.SUB, mono=True, size=9)
        host.grid(row=index, column=1, sticky="w", padx=(0, 12))
        copy = _action(table, "复制链接", lambda n=name, u=url: copy_link(n, u),
                       font=(ui.FONT, 8), padx=10, pady=3)
        copy.grid(row=index, column=2, sticky="ew", pady=2)
        for item in (launch, host, copy):
            for event in ("<FocusIn>", "<Enter>"):
                item.bind(event, lambda _e, u=url: select(u), add="+")
        for action in (launch, copy):
            _key_action(action, "<Control-c>", copy.invoke)
        _key_action(launch, "<Right>", copy.focus_set)
        _key_action(copy, "<Left>", launch.focus_set)
        rows.append((launch, copy))
    for index, pair in enumerate(rows):
        for column, action in enumerate(pair):
            _key_action(action, "<Up>", rows[index - 1][column].focus_set)
            _key_action(action, "<Down>", rows[(index + 1) % len(rows)][column].focus_set)
    # A held key from the opener must never immediately navigate to a site.
    close.focus_set()
    return pop
