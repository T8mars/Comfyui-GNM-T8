"""Presentation controls. All coordinates and timeline indices are zero-based internally."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk


# Light workspace inspired by the local IndexTTS 2.5 Pink / Blue / Slate
# palette. Keep the bright brand color for decoration. Text, selected
# controls and focus rings require deeper tones on white.
BG = "#f8fafc"
PANEL = "#ffffff"
SOFT = "#f1f5f9"
HOVER = "#e2e8f0"
LINE = "#cbd5e1"
TEXT = "#0f172a"
SUB = "#475569"
MUTED = "#59697f"
BRAND = "#fb7299"
ACCENT = "#be185d"
PRIMARY = "#c52f68"
PRESSED = "#9d174d"
INK = "#ffffff"
DEEP = "#fce7f3"
PINK_HOVER = "#fbcfe8"
BLUE = "#3156c8"
GOOD = "#04764e"
WARN = "#964309"
RED = "#b91c1c"
STAGE = "#fff7fb"
HEADER = "#ffedf3"
FONT = "Microsoft YaHei UI"
MONO = "Consolas"


def pixels(root, value):
    return max(1, round(float(root.tk.call("tk", "scaling")) * .75 * value))


def glyph(widget, name, color=SUB, size=16):
    """Small antialiased line symbols, cached per Tcl interpreter."""
    root = widget._root()
    cache = root.__dict__.setdefault("_gnm_glyphs", {})
    side = pixels(root, size)
    key = (name, color, side)
    if key in cache:
        return cache[key]
    n = side * 4
    im = Image.new("RGBA", (n, n))
    paint = ImageDraw.Draw(im)
    def coords(points):
        return [round(x * n / 24) for x in points]
    def stroke(*points, width=1.8):
        paint.line(coords(points), fill=color, width=round(width * n / 24), joint="curve")
    def circle(*points):
        paint.ellipse(coords(points), outline=color, width=round(1.8 * n / 24))
    if name == "brand":
        stroke(12, 1, 22, 6, 21, 16, 12, 23, 3, 16, 2, 6, 12, 1, width=1.45)
        stroke(2, 6, 12, 12, 22, 6, width=1.3)
        stroke(3, 16, 12, 1, 21, 16, 12, 12, 3, 16, width=1.1)
        stroke(12, 12, 12, 23, width=1.3)
    elif name == "import":
        stroke(3, 14, 3, 20, 21, 20, 21, 14)
        stroke(12, 2, 12, 15)
        stroke(6, 9, 12, 15, 18, 9)
    elif name == "folder":
        stroke(2, 19, 2, 4, 9, 4, 12, 7, 20, 7, 20, 10)
        stroke(2, 19, 5, 10, 22, 10, 19, 19, 2, 19)
    elif name == "save":
        stroke(3, 3, 16, 3, 21, 8, 21, 21, 3, 21, 3, 3)
        stroke(7, 3, 7, 9, 15, 9, 15, 3)
        stroke(7, 20, 7, 14, 17, 14, 17, 20)
    elif name == "settings":
        for y, x in [(6, 8), (12, 16), (18, 10)]:
            stroke(2, y, x-2, y)
            stroke(x+2, y, 22, y)
            circle(x-2.3, y-2.3, x+2.3, y+2.3)
    elif name == "export":
        stroke(18, 13, 18, 21, 3, 21, 3, 6, 11, 6)
        stroke(10, 14, 21, 3)
        stroke(13, 3, 21, 3, 21, 11)
    elif name == "split":
        stroke(9, 5, 3, 5, 3, 19, 9, 19)
        stroke(15, 5, 21, 5, 21, 19, 15, 19)
        stroke(12, 2, 12, 22)
    elif name in ("undo", "redo"):
        stroke(3, 10, 13, 10, 17, 11, 20, 14, 20, 19)
        stroke(9, 4, 3, 10, 9, 16)
        if name == "redo":
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif name == "help":
        circle(2, 2, 22, 22)
        stroke(8, 9, 9, 7, 11, 6.5, 14, 7, 15, 9, 15, 10, 12, 13, 12, 15)
        stroke(12, 17, 12, 19, width=2)
    elif name in ("check", "unchecked", "disabled_check", "disabled_empty"):
        on = name in ("check", "disabled_check")
        paint.rounded_rectangle(coords((2, 2, 22, 22)), radius=n // 6, fill=color if on else BG,
                                outline=color, width=round(1.5 * n / 24))
        if on:
            color = INK
            stroke(6, 12, 10.5, 16.5, 18, 8, width=2.6)
    else:
        raise ValueError(name)
    result = ImageTk.PhotoImage(im.resize((side, side), Image.Resampling.LANCZOS), master=root)
    cache[key] = result
    return result


def tooltip(widget, text):
    """A passive hint for shortcuts and compact inspector controls."""
    state = {"timer": None, "popup": None}
    def hide(_event=None):
        if state["timer"] is not None:
            widget.after_cancel(state["timer"])
            state["timer"] = None
        popup, state["popup"] = state["popup"], None
        if popup is not None:
            popup.destroy()
    def show():
        state["timer"] = None
        if not widget.winfo_ismapped() or not text:
            return
        # An override-redirect Toplevel can become the process's main window
        # on Windows, even with wm transient. Keep hints inside their dialog.
        owner = widget.winfo_toplevel()
        popup = tk.Frame(owner, class_="GnmTooltip", bg=LINE, takefocus=False)
        state["popup"] = popup
        def destroyed(event):
            if event.widget is popup and state["popup"] is popup:
                state["popup"] = None
        popup.bind("<Destroy>", destroyed, add="+")
        label(popup, text() if callable(text) else text, fg=TEXT, bg=SOFT, padx=9, pady=5, size=8,
              wraplength=max(1, min(pixels(widget, 280), owner.winfo_width() - 32)),
              justify="left").pack(padx=1, pady=1)
        popup.update_idletasks()
        if state["popup"] is not popup:
            return
        x = min(widget.winfo_rootx() - owner.winfo_rootx(),
                owner.winfo_width() - popup.winfo_reqwidth() - 4)
        top = widget.winfo_rooty() - owner.winfo_rooty()
        y = top + widget.winfo_height() + 5
        if y + popup.winfo_reqheight() > owner.winfo_height() - 4:
            y = top - popup.winfo_reqheight() - 5
        if y < 0:  # Avoid obscuring the hovered control in a tiny dialog.
            hide()
            return
        popup.place(x=max(0, x), y=y)
        popup.lift()
    def enter(_event):
        hide()
        state["timer"] = widget.after(550, show)
    widget.bind("<Enter>", enter, add="+")
    for event in ("<Leave>", "<ButtonPress>", "<Unmap>", "<Destroy>"):
        widget.bind(event, hide, add="+")
    return widget


def configure(root):
    # Preserve the system's text size when possible, but avoid a hidden inspector
    # on high-DPI 720p laptops and remote sessions with a small virtual display.
    factor = min(float(root.tk.call("tk", "scaling")) * .75,
                 root.winfo_screenwidth() / 1080, root.winfo_screenheight() / 720, 1.65)
    root.tk.call("tk", "scaling", max(.86, factor) * 4 / 3)
    style = ttk.Style(root)
    style.theme_use("clam")
    root.option_add("*Font", (FONT, 9))
    root.option_add("*TCombobox*Listbox.background", SOFT)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", DEEP)
    root.option_add("*TCombobox*Listbox.selectForeground", ACCENT)
    root.option_add("*TCombobox*Listbox.font", (FONT, 9))
    style.configure("TCombobox", fieldbackground=SOFT, background=SOFT,
                    bordercolor=LINE, darkcolor=SOFT, lightcolor=SOFT,
                    arrowcolor=SUB, foreground=TEXT, padding=(6, 4))
    style.map("TCombobox", fieldbackground=[("disabled", PANEL), ("readonly", SOFT)],
              foreground=[("disabled", MUTED), ("readonly", TEXT)],
              selectforeground=[("readonly", TEXT)],
              selectbackground=[("readonly", SOFT)],
              bordercolor=[("disabled", LINE), ("focus", ACCENT), ("active", MUTED)],
              arrowcolor=[("disabled", MUTED), ("active", ACCENT)],
              background=[("disabled", BG), ("pressed", PINK_HOVER), ("active", DEEP)])
    style.configure("TRadiobutton", background=PANEL, foreground=SUB,
                    font=(FONT, 9), indicatorbackground=SOFT, indicatorforeground=INK,
                    indicatorbordercolor=MUTED, focuscolor=ACCENT, padding=(3, 2))
    style.map("TRadiobutton", background=[("active", PANEL)],
              foreground=[("disabled", MUTED), ("selected", TEXT), ("active", TEXT)],
              indicatorbackground=[("disabled", "selected", MUTED), ("disabled", SOFT), ("selected", ACCENT), ("active", HOVER)])
    style.configure("TCheckbutton", background=PANEL, foreground=SUB,
                    font=(FONT, 9), indicatorbackground=SOFT, indicatorforeground=INK,
                    indicatorbordercolor=MUTED, padding=2)
    style.map("TCheckbutton", background=[("active", PANEL)],
              foreground=[("disabled", MUTED), ("active", TEXT), ("selected", TEXT)],
              indicatorbackground=[("selected", ACCENT)])
    if "GNM.indicator" not in style.element_names():
        style.element_create("GNM.indicator", "image", glyph(root, "unchecked", MUTED),
                             ("disabled", "selected", glyph(root, "disabled_check", MUTED)),
                             ("disabled", glyph(root, "disabled_empty", LINE)),
                             ("selected", glyph(root, "check", ACCENT)),
                             ("active", glyph(root, "unchecked", ACCENT)))
    style.layout("TCheckbutton", [
        ("GNM.indicator", {"side": "left", "sticky": "w"}),
        ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
            ("Checkbutton.padding", {"sticky": "w", "children": [("Checkbutton.label", {"sticky": "w"})]})]})])
    style.configure("TCheckbutton", padding=(5, 1))
    style.configure("Horizontal.TProgressbar", troughcolor=SOFT, background=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT, bordercolor=SOFT, thickness=4)
    style.configure("Vertical.TScrollbar", background="#94a3b8", troughcolor=PANEL,
                    bordercolor=PANEL, arrowcolor=SUB, lightcolor=PANEL,
                    darkcolor=PANEL, arrowsize=8, gripcount=0)
    style.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {
        "sticky": "ns", "children": [("Vertical.Scrollbar.thumb", {"sticky": "nswe"})]})])
    style.map("Vertical.TScrollbar", background=[("pressed", SUB), ("active", MUTED)])


def label(parent, text="", *, size=9, bold=False, mono=False, fg=TEXT, **kw):
    kw.setdefault("bg", parent["background"])
    kw.setdefault("anchor", "w")
    return tk.Label(parent, text=text, fg=fg, font=(MONO if mono else FONT, size,
                    "bold" if bold else "normal"), **kw)


def line(parent, pady=10):
    tk.Frame(parent, bg=LINE, height=1).pack(fill="x", pady=pady)


def button(parent, text, command, kind="normal", **kw):
    bg, fg, hi = {"primary": (PRIMARY, INK, PRESSED), "normal": (SOFT, TEXT, HOVER),
                  "subtle": (parent["background"], SUB, SOFT),
                  "accent": (DEEP, ACCENT, PINK_HOVER)}[kind]
    icon = kw.pop("icon", None)
    hint = kw.pop("hint", None)
    if icon:
        kw.update(image=glyph(parent, icon, fg), compound="left")
        text = "  " + text if text else text
    kw.setdefault("pady", 5)
    kw.setdefault("padx", 8)
    kw.setdefault("font", (FONT, 9, "bold" if kind == "primary" else "normal"))
    btn = tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                    activebackground=hi, activeforeground=fg, relief="flat",
                    disabledforeground=MUTED, bd=0, highlightthickness=1,
                    highlightbackground=bg, highlightcolor=ACCENT,
                    cursor="hand2", **kw)
    btn._gnm_colors = bg, fg, hi
    btn._gnm_icon = icon
    btn.bind("<Enter>", lambda _e: btn.configure(background=btn._gnm_colors[2]) if btn["state"] != "disabled" else None)
    btn.bind("<Leave>", lambda _e: btn.configure(background=btn._gnm_colors[0]) if btn["state"] != "disabled" else None)
    if hint:
        tooltip(btn, hint)
    return btn


def enabled(widget, active):
    """Restore native readonly combobox behavior when work is complete."""
    state = ("readonly" if isinstance(widget, ttk.Combobox) else "normal") if active else "disabled"
    if str(widget["state"]) == state:
        return
    if hasattr(widget, "_gnm_colors"):
        bg, fg, hi = widget._gnm_colors
        off = widget.master["bg"] if bg == widget.master["bg"] else SOFT
        widget.configure(bg=bg if active else off, fg=fg, activeforeground=fg,
                         activebackground=hi, highlightbackground=bg if active else off,
                         cursor="hand2" if active else "arrow")
        if widget._gnm_icon:
            widget.configure(image=glyph(widget, widget._gnm_icon, fg if active else MUTED))
    widget.configure(state=state)


def selected(button, active):
    bg, fg, hi = (DEEP, ACCENT, PINK_HOVER) if active else (button.master["bg"], SUB, SOFT)
    button._gnm_colors = bg, fg, hi
    if button["state"] == "normal":
        button.configure(bg=bg, fg=fg, activebackground=hi, activeforeground=fg, highlightbackground=bg)
        if button._gnm_icon:
            button.configure(image=glyph(button, button._gnm_icon, fg))


def combo(parent, var, choices, callback=None, width=12):
    box = ttk.Combobox(parent, textvariable=var, values=tuple(choices),
                       state="readonly", width=width, font=(FONT, 9))
    if callback:
        box.bind("<<ComboboxSelected>>", lambda _e: callback())
    # Windows' default wheel handler changes the active item without confirmation.
    def scroll(event):
        current = parent
        while current is not None and not isinstance(current, ScrollArea):
            current = current.master
        if current is not None:
            current._wheel(event)
        return "break"
    box.bind("<MouseWheel>", scroll)
    return box


def watch(owner, variable, callback):
    """A Tcl variable can outlive the widget and keep its entire window alive."""
    token = variable.trace_add("write", callback)
    def release(event):
        if event.widget is owner:
            variable.trace_remove("write", token)
    owner.bind("<Destroy>", release, add="+")


def entry(parent, var, width=9):
    return tk.Entry(parent, textvariable=var, width=width, font=(FONT, 9), relief="flat",
                    background=SOFT, foreground=TEXT, insertbackground=ACCENT,
                    disabledbackground=PANEL, disabledforeground=MUTED,
                    highlightthickness=1, highlightbackground=LINE, highlightcolor=ACCENT,
                    selectbackground=DEEP, selectforeground=ACCENT)


class Disclosure(tk.Frame):
    """A collapsible inspector group that keeps its body and values alive."""

    def __init__(self, parent, name, expanded=False):
        super().__init__(parent, bg=PANEL)
        self.name = name
        self.opened = not expanded
        self.header = button(self, "", self.toggle, "subtle", anchor="w", padx=0, pady=3,
                             font=(FONT, 9, "bold"))
        self.header.pack(fill="x")
        self.body = tk.Frame(self, bg=PANEL)
        self.bind("<Destroy>", self._release, add="+")
        self.toggle()

    def _release(self, event):
        if event.widget is self:
            self.header = self.body = None

    def toggle(self):
        self.opened = not self.opened
        if self.opened:
            self.body.pack(fill="x")
        else:
            self.body.pack_forget()
        self.header.configure(text=("▾   " if self.opened else "▸   ") + self.name, fg=TEXT)


class Parameter(tk.Frame):
    """Numeric input plus one undo step for an entire pointer drag."""

    def __init__(self, parent, name, var, bounds, step, default, begin, changed, status):
        super().__init__(parent, bg=PANEL)
        self._destroying = False
        self.var, self.name, self.begin, self.changed, self.status = var, name, begin, changed, status
        self.lo, self.hi = bounds
        self.default, self.step = default, step
        self.decimals = len(str(step).split(".")[-1]) if "." in str(step) else 0
        self.enabled = True
        self.display_value = None
        self.dragging = False
        row = tk.Frame(self, bg=PANEL)
        row.pack(fill="x")
        self.title = label(row, name, fg=SUB)
        self.title.pack(side="left")
        self.title.bind("<Double-Button-1>", self.reset)
        self.text = tk.StringVar(self)
        self.entry = entry(row, self.text, width=7)
        self.entry.configure(font=(MONO, 10), fg=ACCENT, justify="center",
                             highlightbackground=SOFT, disabledbackground=PANEL, disabledforeground=MUTED)
        self.entry.pack(side="right", ipady=2)
        tooltip(self.entry, f"可输入 {self.lo} 到 {self.hi}，按 Enter 确认。双击滑轨还原默认值。")
        self.entry.bind("<FocusIn>", lambda _e: self.entry.selection_range(0, "end"))
        self.entry.bind("<FocusOut>", self.commit)
        self.entry.bind("<Return>", self.commit)
        self.entry.bind("<Escape>", self.revert)
        self.track = tk.Canvas(self, bg=PANEL, height=pixels(self, 16), width=1, bd=0, highlightthickness=0,
                               takefocus=1, cursor="hand2")
        self.track.pack(fill="x")
        self.track.bind("<Configure>", self.draw)
        self.track.bind("<Button-1>", self._press)
        self.track.bind("<B1-Motion>", self._drag)
        self.track.bind("<ButtonRelease-1>", self._release)
        self.track.bind("<Double-Button-1>", self.reset)
        self.track.bind("<Button-3>", self.reset)
        for widget in (self.entry, self.track):
            widget.bind("<Up>", lambda e: self.bump(1, e))
            widget.bind("<Down>", lambda e: self.bump(-1, e))
        self.track.bind("<Left>", lambda e: self.bump(-1, e))
        self.track.bind("<Right>", lambda e: self.bump(1, e))
        self.track.bind("<Home>", lambda e: self._set(self.lo))
        self.track.bind("<End>", lambda e: self._set(self.hi))
        self.track.bind("<FocusIn>", self.draw)
        self.track.bind("<FocusOut>", self.draw)
        watch(self, var, self.sync)
        self.sync()

    def destroy(self):
        if self._destroying:
            return
        self._destroying = True
        try:
            super().destroy()
        finally:
            # Child.master and bound methods otherwise keep the window and
            # Tcl variables in cycles, which a worker thread may finalize.
            self.begin = self.changed = self.status = None
            self.title = self.entry = self.track = None

    def set_active(self, active):
        if active == self.enabled:
            return
        self.enabled = active
        self.dragging = False
        enabled(self.entry, active)
        self.title.config(fg=SUB if active else MUTED)
        self.track.config(cursor="hand2" if active else "arrow", takefocus=active)
        self.draw()

    def readout(self, value):
        """Display the interpolated value without editing the stored static value."""
        if value != self.display_value:
            self.display_value = value
            self.entry.configure(disabledforeground=SUB if value is not None else MUTED)
            self.sync()

    def visible_value(self):
        return self.var.get() if self.display_value is None else self.display_value

    def sync(self, *_):
        self.text.set(f"{self.visible_value():.{self.decimals}f}")
        self.draw()

    def commit(self, event):
        if not self.enabled:
            return
        try:
            # Loaded tracks and Body parameters can have sub-step precision.
            # Merely tabbing through the field must not change a document.
            typed = self.text.get().strip()
            if typed != f"{self.var.get():.{self.decimals}f}":
                value = float(typed)
                if not self.lo <= value <= self.hi:
                    raise ValueError
                self._set(value)
        except ValueError:
            self.status(f"{self.name} 需在 {self.lo} 到 {self.hi} 之间，已恢复原值", True)
        self.sync()
        if getattr(event, "keysym", None) == "Return":
            self.track.focus_set()
        return "break"

    def revert(self, _event):
        self.sync()
        self.track.focus_set()
        return "break"

    def bump(self, delta, event):
        return self._set(self.var.get() + delta * self.step * (10 if event.state & 1 else 1))

    def reset(self, _event):
        self.dragging = False
        return self._set(self.default)

    def _set(self, raw, continuous=False):
        if self.enabled:
            value = round(round(raw / self.step) * self.step, self.decimals)
            value = max(self.lo, min(self.hi, value))
            if self.var.get() != value:
                if not continuous:
                    self.begin()
                self.var.set(int(value) if isinstance(self.var, tk.IntVar) else value)
                self.changed(not continuous, record=False)
        return "break"

    def _press(self, event):
        if self.enabled:
            self.track.focus_set()
            self.begin()
            self.dragging = True
            self._drag(event)

    def _drag(self, event):
        if self.dragging:
            pad = pixels(self, 6)
            x = (event.x - pad) / max(1, self.track.winfo_width() - 2 * pad)
            self._set(self.lo + (self.hi - self.lo) * x, continuous=True)

    def _release(self, event):
        if self.dragging:
            self._drag(event)
            self.dragging = False
            self.changed(record=False)

    def draw(self, _event=None):
        c = self.track
        width = c.winfo_width()
        if width < 16 or not c.winfo_ismapped():
            return
        c.delete("all")
        pad, r, y = pixels(c, 6), pixels(c, 4.5), c.winfo_height() // 2
        def pos(value):
            return round(pad + (width - 2 * pad) * (value - self.lo) / (self.hi - self.lo))
        x, start = pos(self.visible_value()), pos(0 if self.lo < 0 else self.lo)
        c.create_line(pad, y, width - pad, y, fill=LINE, width=pixels(c, 3), capstyle="round")
        if self.enabled:
            c.create_line(start, y, x, y, fill=ACCENT, width=pixels(c, 2), capstyle="round")
        if self.lo < self.default < self.hi:
            home = pos(self.default)
            c.create_line(home, y-r, home, y+r, fill=MUTED)
        c.create_oval(x-r, y-r, x+r, y+r, fill=ACCENT if self.enabled else MUTED, outline=PANEL)
        if c.tk.call("focus") == str(c):
            c.create_oval(x-r-2, y-r-2, x+r+2, y+r+2, outline=TEXT)


def unbind_one(widget, sequence, identifier):
    """Remove one add='+' binding without clearing other owners' handlers."""
    if not identifier:
        return
    if hasattr(widget, "_unbind"):
        widget.unbind(sequence, identifier)
        return
    # On Python 3.10, unbind(sequence, id) clears the entire Tcl sequence.
    # Match the exact command token followed by its argument separator.
    start = 'if {"[' + identifier + ' '
    script = widget.bind(sequence)
    remaining = "\n".join(line for line in script.split("\n") if not line.startswith(start))
    widget.tk.call("bind", str(widget), sequence, remaining if remaining.strip() else "")
    widget.deletecommand(identifier)


class ScrollArea(tk.Frame):
    """Scrollable inspector, with wheel support for embedded native controls."""

    def __init__(self, parent):
        super().__init__(parent, bg=PANEL)
        self.canvas = tk.Canvas(self, bg=PANEL, bd=0, highlightthickness=0, width=1, height=1)
        scrollbar = self.scrollbar = ttk.Scrollbar(self, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set, yscrollincrement=16)
        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = tk.Frame(self.canvas, bg=PANEL, padx=pixels(self, 12), pady=9)
        item = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(item, width=event.width))
        self.body.bind("<Configure>", self._content_size)
        owner = self.winfo_toplevel()
        wheel = owner.bind("<MouseWheel>", self._wheel, add="+")
        focus = owner.bind("<FocusIn>", self._focus, add="+")
        def release(event):
            if event.widget is self:
                if owner.winfo_exists():
                    unbind_one(owner, "<MouseWheel>", wheel)
                    unbind_one(owner, "<FocusIn>", focus)
                self.canvas = self.scrollbar = self.body = None
        self.bind("<Destroy>", release, add="+")

    def _content_size(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        if self.body.winfo_reqheight() <= self.canvas.winfo_height():
            self.canvas.yview_moveto(0)

    def _focus(self, event):
        target = event.widget
        if not self.winfo_ismapped() or not str(target).startswith(str(self.body) + "."):
            return
        y = target.winfo_rooty() - self.canvas.winfo_rooty()
        bottom = y + target.winfo_height()
        if y < 0 or bottom > self.canvas.winfo_height():
            delta = y - 8 if y < 0 else bottom - self.canvas.winfo_height() + 8
            self.canvas.yview_scroll(math.floor(delta/16) if delta < 0 else math.ceil(delta/16), "units")

    def _wheel(self, event):
        if self.winfo_ismapped() and str(event.widget).startswith(str(self) + "."):
            if isinstance(event.widget, tk.Listbox) and event.widget.size() > int(event.widget["height"]):
                return
            if self.body.winfo_reqheight() > self.canvas.winfo_height():
                self.canvas.yview_scroll((-1 if event.delta > 0 else 1) * max(1, round(abs(event.delta)/40)), "units")


class Tabs(tk.Frame):
    def __init__(self, parent, var, names, on_change):
        super().__init__(parent, bg=parent["background"])
        self.var, self.on_change = var, on_change
        self.items = {}
        for i, name in enumerate(names):
            self.columnconfigure(i, weight=1, uniform="tabs")
            b = tk.Button(self, text=name, bd=0, cursor="hand2", font=(FONT, 9),
                          command=lambda n=name: self.change(n), pady=6,
                          activebackground=DEEP, activeforeground=ACCENT, relief="flat")
            b.grid(column=i, row=0, sticky="ew", padx=1)
            self.items[name] = b
        watch(self, self.var, self.refresh)
        self.bind("<Destroy>", self._release, add="+")
        self.refresh()

    def _release(self, event):
        if event.widget is self:
            self.items.clear()
            self.on_change = None

    def refresh(self, *_):
        for name, b in self.items.items():
            active = self.var.get() == name
            b.config(bg=DEEP if active else self["bg"], fg=ACCENT if active else SUB,
                     font=(FONT, 9, "bold" if active else "normal"))

    def change(self, name):
        self.var.set(name)
        self.on_change()


def inside_box(a, b, image_rect, original_size):
    """Map a drag in a letterboxed viewport to clamped image-space XYXY."""
    x, y, w, h = image_rect
    width, height = original_size
    if min(w, h, width, height) <= 0:
        return None
    points = []
    for u, v in (a, b):
        points.append((round(max(0, min(w, u - x)) * width / w),
                       round(max(0, min(h, v - y)) * height / h)))
    left, right = sorted(point[0] for point in points)
    top, bottom = sorted(point[1] for point in points)
    if right - left < 8 or bottom - top < 8:
        return None
    return left, top, right, bottom


def clock(frame, fps):
    ms = max(0, round(frame * 1000 / max(0.001, float(fps))))
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}.{ms:03d}"


def landmark_noise(track):
    """Relative landmark uncertainty. Missing observations have no score."""
    ratios = np.full(len(track), np.nan, np.float32)
    meta = getattr(track, "meta", {})
    if not (getattr(track, "source", {}).get("glr") or meta.get("glr") or meta.get("shot_repairs")):
        return ratios
    for start in range(0, len(track), 512):
        batch = slice(start, start + 512)
        boxes = track.boxes[batch]
        diagonal = np.linalg.norm(boxes[:, 2:] - boxes[:, :2], axis=1)
        sigma = np.median(track.sigmas[batch], axis=(1, 2))
        np.divide(sigma, diagonal, out=ratios[batch],
                  where=track.valid[batch] & (diagonal > 0) & (sigma > 0))
    return ratios


def uncertain_frames(track):
    return landmark_noise(track) > .015


class Timeline(tk.Canvas):
    """Scrub and trim without allocating per-frame Tk objects on long clips."""

    def __init__(self, parent, seek, trim=None):
        super().__init__(parent, bg=PANEL, highlightthickness=0, height=pixels(parent, 44), width=4, cursor="hand2")
        self._destroying = False
        self.seek, self.trim = seek, trim
        self.total = 1
        self.frame = self.first = self.last = self.floor = 0
        self._layout = None
        self.valid = None
        self.offset = 0
        self.status = np.empty(0, np.uint8)
        self.cuts = np.array([], np.int64)
        self.anchor = self.window = None
        self.bind("<Button-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Double-Button-1>", lambda _e: self.fit())
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Configure>", lambda _e: self.draw())
        tooltip(self, "拖动定位  ·  Shift 拖动选段  ·  滚轮逐帧  ·  Ctrl 滚轮缩放  ·  双击显示全片")

    def destroy(self):
        if self._destroying:
            return
        self._destroying = True
        try:
            super().destroy()
        finally:
            self.seek = self.trim = None

    def fit(self):
        self.window = None
        self.draw()

    def visible(self):
        return self.window or (self.floor, self.total - 1)

    def _at(self, event):
        first, last = self.visible()
        x = (event.x - 12) / max(1, self.winfo_width() - 24)
        return round(first + (last - first) * min(1., max(0., x)))

    def _press(self, event):
        self.focus_set()
        if event.state & 1 and self.trim:
            self.anchor = self._at(event)
            self.trim(self.anchor, self.anchor, "begin")
        else:
            self.anchor = None
            self.seek(self._at(event))

    def _drag(self, event):
        if self.anchor is not None:
            self.trim(self.anchor, self._at(event), "drag")
        else:
            self.seek(self._at(event))

    def _release(self, event):
        if self.anchor is not None:
            self.trim(self.anchor, self._at(event), "end")
            self.anchor = None

    def _wheel(self, event):
        if not event.state & 4:
            self.seek(self.frame + (1 if event.delta > 0 else -1))
            return "break"
        first, last = self.visible()
        length = last - first + 1
        span = self.total - self.floor
        new_length = min(span, max(8, round(length * (.65 if event.delta > 0 else 1.6))))
        anchor = self._at(event)
        x = (anchor - first) / max(1, length - 1)
        start = max(self.floor, min(self.total - new_length, anchor - round(x * (new_length - 1))))
        self.window = (start, start + new_length - 1) if new_length < span else None
        self.draw()
        return "break"

    def follow(self):
        first, last = self.visible()
        if not first <= self.frame <= last:
            length = min(self.total-self.floor, last - first + 1)
            start = max(self.floor, min(self.total - length, self.frame - length // 2))
            self.window = (start, start + length - 1)

    def validity(self, valid=None, offset=0, *, shots=None, uncertain=None, interpolated=None):
        self.valid, self.offset = valid, offset
        self.cuts = np.flatnonzero(np.diff(shots)) + 1 + offset if shots is not None else np.array([], np.int64)
        self.status = np.empty(0, np.uint8) if valid is None else np.zeros(len(valid), np.uint8)
        if uncertain is not None:
            self.status[uncertain] = 1
        if interpolated is not None:
            self.status[interpolated] = 2
        if valid is not None:
            self.status[~valid] = 3
        self._layout = None
        self.draw()

    def draw(self):
        width = max(1, self.winfo_width() - 24)
        height = self.winfo_height()
        if width < 20 or height < 10:
            return
        first, last = self.visible()
        layout = width, height, first, last, self.first, self.last, self.floor, self.total
        if layout != self._layout:
            self.delete("all")
            self._draw_track(width, height, first, last)
            self._layout = layout
        else:
            self.delete("cursor")
        if first <= self.frame <= last:
            top, bottom = round(height * .45), height - 6
            pos = 12 + (self.frame - first) * width / max(1, last - first)
            self.create_line(pos, top - 2, pos, bottom + 4, fill=ACCENT, width=2, tags="cursor")
            self.create_polygon(pos - 5, top-3, pos + 5, top-3, pos, top+3, fill=ACCENT, tags="cursor")

    def _draw_track(self, width, height, first, last):
        def x(frame):
            return 12 + (frame - first) * width / max(1, last - first)
        top, bottom = round(height * .45), height - 6
        self.create_rectangle(12, top, width + 12, bottom, fill=SOFT, outline="")
        if self.first <= last and self.last >= first:
            low = x(max(first, self.first))
            high = x(min(last, self.last)) if last > first else width + 12
            self.create_rectangle(low, top, high, bottom, fill=DEEP, outline="")
            for endpoint in (low, high):
                self.create_line(endpoint, top, endpoint, bottom, fill=ACCENT, width=2)
        steps = min(max(2, last-first+1), max(2, int(width / pixels(self, 58))))
        for i in range(steps):
            f = first + round((last - first) * i / (steps - 1))
            if first == last and i:
                break
            pos = x(f)
            align = "w" if not i else "e" if i == steps - 1 else "center"
            self.create_text(pos, top*.45, text=str(f + 1), fill=MUTED, anchor=align, font=(MONO, 8))
            self.create_line(pos, top, pos, top+3, fill=MUTED)
        a, b = max(first, self.offset), min(last+1, self.offset + len(self.status))
        if b > a:
            statuses = self.status[a-self.offset:b-self.offset]
            # Limit the number of items even with alternating good/bad frames.
            step = max(1, math.ceil(len(statuses) / width))
            if step > 1:
                statuses = np.maximum.reduceat(statuses, np.arange(0, len(statuses), step))
            starts = np.r_[0, np.flatnonzero(np.diff(statuses)) + 1]
            stops = np.r_[starts[1:], len(statuses)]
            for start, stop in zip(starts, stops):
                flag = statuses[start]
                if flag:
                    left = x(a + start*step)
                    right = max(left + 2, x(min(b, a + stop*step) - 1))
                    self.create_rectangle(left, bottom-5, right, bottom, outline="", fill=("", WARN, BLUE, RED)[flag])
        cuts = self.cuts[np.searchsorted(self.cuts, first):np.searchsorted(self.cuts, last + 1)]
        for pos in np.unique(np.round(x(cuts))):
            self.create_line(pos, top, pos, bottom, fill=BLUE, width=2)


def empty_canvas(canvas, actions=None):
    """Studio welcome view. The line art is independent of model availability."""
    canvas.delete("all")
    w, h = canvas.winfo_width(), canvas.winfo_height()
    if min(w, h) < 36:
        return
    if h < pixels(canvas, 154) or w < pixels(canvas, 255):
        canvas.create_text(w/2, h/2, text="导入照片或视频，开始制作", fill=SUB,
                           width=max(70, w - 20), font=(FONT, 10), justify="center")
        return
    x = w / 2
    compact = h < pixels(canvas, 245)
    r = 0 if compact else max(24, min(pixels(canvas, 73), h * .15, w * .13))
    title = h / 2 + r - pixels(canvas, 28)
    y = title - pixels(canvas, 43) - r
    for px in range(round(x) % 44, w, 44):
        for py in range(round(y) % 44, h, 44):
            if abs(px-x) > r+30 or py < title-25 and abs(py-y) > r+24:
                canvas.create_line(px, py, px+1, py, fill="#eed1df")
    if not compact:
        # Symmetric facets, with the nose and eye sockets traced separately.
        for sign in (-1, 1):
            def edge(*points, color="#e995b5"):
                coords = [(x + sign*r*a/100, y + r*b/100) for a, b in zip(points[::2], points[1::2])]
                canvas.create_line(*coords, fill=color)
            edge(0,-100,46,-90,73,-61,77,-22,67,34,48,70,18,96,0,100,color=PRIMARY)
            edge(0,-100,0,-28,0,24,0,35,0,55,0,100)
            edge(0,-100,37,-62,73,-61,48,-23,77,-22)
            edge(46,-90,37,-62,0,-28,48,-23,37,-62,0,-62)
            edge(0,-28,13,-22,40,-26,57,-14,48,-23,color=ACCENT)
            edge(0,24,12,-5,13,-22,37,-62)
            edge(12,-5,26,-15,47,-10,27,0,12,-5,color=ACCENT)
            edge(12,-5,32,18,47,-10,57,-14,67,34,32,18,26,53,48,70,67,34)
            edge(12,-5,18,30,0,24,10,35,18,30,32,18,48,70)
            edge(0,35,10,35,26,53,0,55,0,48,9,46,26,53,11,62,0,62)
            edge(0,62,0,81,18,96,11,62,48,70,0,81)
            edge(0,48,9,46,26,53,0,55,color=PRIMARY)
            for sy in (-1, 1):
                u, v = x + sign * (r + 8), y + sy * (r + 10)
                canvas.create_line(u - sign * 13, v, u, v, u, v - sy * 13, fill=BRAND)
    canvas.create_text(x, title, text="开始制作三维表演", fill=TEXT, font=(FONT, 14, "bold"))
    canvas.create_text(x, title + pixels(canvas, 28), text="导入参考照片或表演视频，也可打开已有工程。",
                       fill=SUB, width=max(90, w - 30), justify="center", font=(FONT, 9))
    if actions is not None:
        canvas.create_window(x, title + pixels(canvas, 74), window=actions)
