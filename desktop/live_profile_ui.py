"""Per-project Live2D bindings. Catalogs stay in the dialog, never in snapshots."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from desktop import components as ui
from gnmstudio.live_profile import (LIVE2D, live2d_mapping, load_mapping, save_mapping,
                                    read_catalog, match_catalog, calibrate_channel)


def build_dialog(app, pop):
    return _Editor(app, pop)


class _Editor:
    def __init__(self, app, pop):
        self.pop, self.app = pop, app
        self.catalog = None
        self.fields, self.widgets, self.pickers, self.flags, self.checks = {}, {}, {}, {}, {}
        self.changing = True
        self._callbacks = []
        pop.bind("<Destroy>", self._clear_callbacks, add="+")
        bar = tk.Frame(pop, bg=ui.PANEL)
        bar.pack(fill="x")
        ui.button(bar, "读取角色参数…", self.load_role, "accent",
                  hint="读取角色 .model3.json 的显示信息、.cdi3.json 或 SDK 参数清单").pack(side="left")
        self.unlink = ui.button(bar, "解除校验", self.clear_role, "subtle",
                                hint="停止核对角色 ID，保留当前映射和勾选状态")
        self.unlink.pack(side="left", padx=6)
        self.calibrate_btn = ui.button(bar, "按角色校准", self.calibrate,
                                       hint="使用 SDK 清单校准勾选行。双向参数的默认值在端点时改用范围中点")
        self.calibrate_btn.pack(side="left")
        ui.button(bar, "另存预设…", self.save_preset).pack(side="right")
        ui.button(bar, "载入预设…", self.load_preset).pack(side="right", padx=6)
        self.summary = ui.label(pop, size=9, bold=True, fg=ui.ACCENT)
        self.summary.pack(fill="x", pady=(10, 4))

        self._table()
        ui.label(pop, "只导出勾选的通道。先乘增益，再加偏移，最后限制到所填范围。", fg=ui.SUB,
                 size=9).pack(fill="x", pady=(3, 8))
        actions = tk.Frame(pop, bg=ui.PANEL)
        actions.pack(fill="x")
        ui.button(actions, "恢复默认", self.restore).pack(side="left")
        ui.button(actions, "应用到工程", self.apply, "primary").pack(side="right")
        ui.button(actions, "取消", pop.destroy, "subtle").pack(side="right", padx=8)
        self.set_rows(app.live2d)

    def _clear_callbacks(self, event):
        if event.widget is self.pop:
            for variable, token in self._callbacks:
                variable.trace_remove("write", token)
            self._callbacks.clear()

    def _table(self):
        frame = tk.Frame(self.pop, bg=ui.PANEL)
        frame.pack(fill="both", expand=True)
        canvas = tk.Canvas(frame, bg=ui.PANEL, bd=0, highlightthickness=0, width=1, height=1)
        table = tk.Frame(canvas, bg=ui.PANEL)
        canvas.create_window((0, 0), window=table, anchor="nw")
        for j, header in enumerate(("表演通道", "目标参数 ID", "", "增益", "偏移", "下限", "上限")):
            ui.label(table, header, fg=ui.SUB, size=9).grid(row=0, column=j, padx=4, sticky="w")
        for i, (key, (caption, _, _)) in enumerate(LIVE2D.items(), 1):
            widgets, variables = {}, {}
            self.fields[key], self.widgets[key] = variables, widgets
            flag = self.flags[key] = tk.BooleanVar(self.pop, True)
            toggle = ttk.Checkbutton(table, text=caption, variable=flag, command=self.update)
            self.checks[key] = toggle
            toggle.grid(row=i, column=0, padx=(0, 4), sticky="w")
            for col, name in zip((1, 3, 4, 5, 6), ("id", "gain", "offset", "min", "max")):
                var = variables[name] = tk.StringVar(self.pop)
                field = widgets[name] = ui.entry(table, var, 23 if name == "id" else 8)
                field.grid(row=i, column=col, padx=2, pady=2, ipady=2)
                if name == "id":
                    self._callbacks.append((var, var.trace_add("write", self.update)))
            self.pickers[key] = ui.button(table, "…", lambda k=key: self.choose(k),
                                          hint="从已读入的角色中查找这个参数", padx=5, pady=0)
            self.pickers[key].grid(row=i, column=2, padx=1, sticky="ns", pady=2)
        table.update_idletasks()
        w, h = table.winfo_reqwidth(), table.winfo_reqheight()
        max_w = max(350, self.pop.winfo_screenwidth()-105)
        max_h = max(140, self.pop.winfo_screenheight()-ui.pixels(self.pop, 290))
        canvas.configure(width=min(w, max_w), height=min(h, max_h), scrollregion=(0, 0, w, h))
        if h > max_h:
            scrollbar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
            scrollbar.pack(side="right", fill="y")
            canvas.configure(yscrollcommand=scrollbar.set)
            self.pop.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        if w > max_w:
            scrollbar = ttk.Scrollbar(frame, orient="horizontal", command=canvas.xview)
            scrollbar.pack(side="bottom", fill="x")
            canvas.configure(xscrollcommand=scrollbar.set)
        canvas.pack(fill="both", expand=True)

    def set_rows(self, rows):
        self.changing = True
        for key, row in rows.items():
            for name, var in self.fields[key].items():
                var.set(row[name])
            self.flags[key].set(row.get("enabled", True))
        self.changing = False
        self.update()

    def _mismatch(self, name):
        if not self.catalog:
            return False
        bounds = self.catalog.limits.get(name)
        return name not in self.catalog.labels or bool(bounds and bounds[0] == bounds[2])

    def update(self, *_):
        if self.changing:
            return
        count = 0
        missing = 0
        names = [self.fields[k]["id"].get().strip() for k, f in self.flags.items() if f.get()]
        for key, widgets in self.widgets.items():
            on = self.flags[key].get()
            for widget in widgets.values():
                ui.enabled(widget, on)
            ui.enabled(self.pickers[key], self.catalog is not None)
            param = self.fields[key]["id"].get().strip()
            error = on and (not param or names.count(param) > 1 or self._mismatch(param))
            widgets["id"].configure(highlightbackground=ui.RED if error else ui.LINE)
            count += int(on)
            missing += int(bool(error))
        text = f"已启用 {count} / {len(LIVE2D)}"
        if self.catalog:
            text += f"    ·    角色共 {len(self.catalog.labels)} 项"
            text += "，含默认值和范围" if self.catalog.limits else "，仅核对 ID"
        if missing:
            text += f"    ·    {missing} 项 ID 待修正"
        if not count:
            text += "    ·    请至少绑定一项"
        self.summary.configure(text=text, fg=ui.WARN if missing or not count else ui.ACCENT)
        ui.enabled(self.unlink, self.catalog is not None)
        ui.enabled(self.calibrate_btn, bool(self.catalog and self.catalog.limits and count and not missing))

    def rows(self, *, check_role=True):
        raw = {key: {**{n: v.get() for n, v in row.items()}, "enabled": self.flags[key].get()}
               for key, row in self.fields.items()}
        # An unfinished edit must not block exporting the remaining channels
        # once its row has deliberately been disabled. Preserve valid dormant
        # bindings, otherwise use the default for that disabled row.
        for key, row in raw.items():
            if not row["enabled"]:
                try:
                    live2d_mapping({key: row})
                except ValueError:
                    raw[key] = {"enabled": False}
        rows = live2d_mapping(raw)
        if check_role and self.catalog:
            for key, row in rows.items():
                if row.get("enabled", True) and self._mismatch(row["id"]):
                    raise ValueError(f"角色清单未提供可调的{LIVE2D[key][0]}参数 {row['id']}。"
                                     "请从列表重选、取消勾选，或解除本次角色校验。")
        return rows

    def load_role(self):
        path = filedialog.askopenfilename(parent=self.pop, title="读取角色参数列表",
                filetypes=(("Cubism 角色与参数清单", "*.json"),))
        if not path:
            return
        try:
            catalog = read_catalog(path)
            current = self.rows(check_role=False) if any(f.get() for f in self.flags.values()) else None
            new = match_catalog(catalog, current)
        except (OSError, ValueError) as exc:
            messagebox.showerror("读取角色参数", str(exc), parent=self.pop)
            return
        self.catalog = catalog
        self.set_rows(new)

    def clear_role(self):
        self.catalog = None
        self.update()

    def restore(self):
        self.catalog = None
        self.set_rows(live2d_mapping({}))

    def load_preset(self):
        path = filedialog.askopenfilename(parent=self.pop, title="载入 Live2D 预设或导出清单",
                                         filetypes=(("映射或 manifest", "*.json"),))
        if path:
            try:
                self.set_rows(load_mapping(path))
            except (OSError, ValueError) as exc:
                messagebox.showerror("载入 Live2D 预设", str(exc), parent=self.pop)

    def save_preset(self):
        try:
            rows = self.rows()
            path = filedialog.asksaveasfilename(parent=self.pop, title="另存 Live2D 映射预设",
                      initialfile="GNM.live2d.json", defaultextension=".json", filetypes=(("JSON", "*.json"),))
            if path:
                if (Path(path).name.lower() in ("scene.json", "manifest.json") or
                        str(path).lower().endswith((".model3.json", ".motion3.json", ".cdi3.json",
                                                    ".physics3.json", ".pose3.json", ".exp3.json"))):
                    raise ValueError("请为映射预设另选文件名，保留原角色、动作和工程文件")
                save_mapping(path, rows)
        except (OSError, ValueError) as exc:
            messagebox.showerror("另存 Live2D 预设", str(exc), parent=self.pop)

    def calibrate(self):
        centered, reversed_rows = [], []
        try:
            rows = self.rows()
            for key, row in rows.items():
                if row.get("enabled", True):
                    limits = self.catalog.limits[row["id"]]
                    row.update(calibrate_channel(key, limits))
                    label, low, high = LIVE2D[key]
                    if low < 0 < high and row["offset"] != limits[1]:
                        centered.append(label)
                    if row["gain"] < 0:
                        reversed_rows.append(label)
            rows = live2d_mapping(rows)
        except ValueError as exc:
            messagebox.showerror("校准", str(exc), parent=self.pop)
            return
        notes = ["将按角色参数范围替换勾选行的增益、偏移和上下限。"]
        if centered:
            notes.append("、".join(centered) + "的默认值在端点，将使用范围中点保留两个方向。")
        if reversed_rows:
            notes.append("、".join(reversed_rows) + "将使用负增益，请试放确认开合方向。")
        if messagebox.askyesno("按角色校准", "\n\n".join([*notes, "继续校准吗？"]), parent=self.pop):
            self.set_rows(rows)

    def choose(self, key):
        popup = tk.Toplevel(self.pop, bg=ui.PANEL, padx=14, pady=12)
        popup.title(f"选择{LIVE2D[key][0]}参数")
        popup.transient(self.pop)
        popup.grab_set()
        ui.label(popup, "按参数 ID 或显示名称搜索", fg=ui.SUB).pack(fill="x", pady=(0, 3))
        keyword = tk.StringVar(popup)
        search = ui.entry(popup, keyword, 40)
        search.pack(fill="x", ipady=3)
        box = tk.Frame(popup, bg=ui.PANEL)
        box.pack(fill="both", expand=True, pady=7)
        listing = tk.Listbox(box, bd=0, highlightthickness=0, height=11, width=50, activestyle="none",
                             font=(ui.FONT, 9), bg=ui.SOFT, fg=ui.TEXT, exportselection=False,
                             selectbackground=ui.DEEP, selectforeground=ui.ACCENT)
        scroll = ttk.Scrollbar(box, orient="vertical", command=listing.yview)
        listing.config(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        listing.pack(side="left", fill="both", expand=True)
        matches = []
        taken = {row["id"].get().strip() for k, row in self.fields.items()
                 if self.flags[k].get() and k != key}

        def filter_ids(*_):
            matches.clear()
            listing.delete(0, "end")
            query = keyword.get().strip().casefold()
            current = self.fields[key]["id"].get()
            for param, label in self.catalog.labels.items():
                if query not in (param+" "+label).casefold():
                    continue
                detail = "  ·  已绑定" if param in taken else "  ·  固定值" if self._mismatch(param) else ""
                matches.append(param)
                listing.insert("end", param+("     "+label if label else "")+detail)
            if matches:
                index = matches.index(current) if current in matches else 0
                listing.selection_set(index)
                listing.activate(index)
                listing.see(index)

        def close(*_):
            popup.destroy()
            self.pop.grab_set()
            self.widgets[key]["id"].focus_set()

        def assign(*_):
            if not listing.curselection():
                return
            param = matches[listing.curselection()[0]]
            if self._mismatch(param):
                messagebox.showerror("选择参数", "此参数为固定值，无法由动作驱动。", parent=popup)
                return
            if param in taken:
                messagebox.showerror("选择参数", "该参数已绑定其他表演通道，请先取消原通道的勾选。", parent=popup)
                return
            self.flags[key].set(True)
            self.fields[key]["id"].set(param)
            close()

        trace = keyword.trace_add("write", filter_ids)
        popup.bind("<Destroy>", lambda e: keyword.trace_remove("write", trace) if e.widget is popup else None)
        filter_ids()
        ui.button(popup, "选择", assign, "primary").pack(side="right")
        ui.button(popup, "取消", close, "subtle").pack(side="right", padx=7)
        popup.protocol("WM_DELETE_WINDOW", close)
        popup.bind("<Escape>", close)
        popup.bind("<Return>", assign)
        search.bind("<Down>", lambda _: listing.focus_set())
        listing.bind("<Double-Button-1>", assign)
        popup.update_idletasks()
        x = self.pop.winfo_rootx()+(self.pop.winfo_width()-popup.winfo_reqwidth())//2
        y = self.pop.winfo_rooty()+(self.pop.winfo_height()-popup.winfo_reqheight())//2
        popup.geometry(f"+{max(0, x)}+{max(10, y)}")
        search.focus_set()

    def apply(self):
        try:
            mapping = self.rows()
        except ValueError as exc:
            messagebox.showerror("映射设置", str(exc), parent=self.pop)
            return
        self.app.remember()
        self.app.live2d = mapping
        self.app.changed(record=False)
        self.pop.destroy()
        self.app.status("Live2D 映射已应用，可随工程一起保存")
