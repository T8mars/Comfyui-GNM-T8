"""Modeless local GNM Body editor. All Tk calls stay on the UI thread."""
from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from types import SimpleNamespace
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import numpy as np
from PIL import Image, ImageTk

from desktop import components as ui
from gnmstudio import body


def _joint(name):
    parts = {"hips": "骨盆", "spine_1": "脊柱下段", "spine_2": "脊柱中段",
             "spine_3": "脊柱上段", "neck": "颈部", "head": "头部", "eye": "眼球",
             "shoulder": "肩部", "arm": "上臂", "elbow": "肘部", "hand": "手腕",
             "leg": "大腿", "knee": "膝盖", "foot": "脚踝", "toe_base": "脚趾"}
    side = "左" if name.startswith("left_") else "右" if name.startswith("right_") else ""
    part = name.split("_", 1)[1] if side else name
    if part.startswith("hand_"):
        _, finger, bone = part.split("_")
        finger = dict(thumb="拇指", index="食指", middle="中指", ring="无名指", pinky="小指")[finger]
        return side + finger + " " + bone
    return side + parts.get(part, part)


def _shape(key):
    if key.startswith("skel_"):
        return "骨长 · " + _joint(key[5:])
    region, number = key.split("_")
    return {"body": "体型", "face": "脸型", "hand": "手型", "teeth": "牙齿",
            "eyes": "眼球"}.get(region, region) + " · " + number


def open_body(parent, engine):
    return BodyEditor(parent, engine)


def return_focus(window, target=None):
    """Move focus before destroying a modeless child, only if it still owns it."""
    current = str(window.tk.call("focus", "-displayof", window))
    if current != str(window) and not current.startswith(str(window) + "."):
        return
    if target is None:
        try:
            target = window.master.focus_lastfor()
        except KeyError:  # ttk popdowns do not have Python widget objects
            target = window.master
    if target is not None and target.winfo_viewable():
        target.focus_set()


def _same_pose(left, right):
    return all(np.array_equal(getattr(left, k), getattr(right, k))
               for k in ("degrees", "shape", "expression"))


class BodyEditor:
    def __init__(self, parent, engine):
        self.model_roots = getattr(engine, "roots", ())
        win = self.win = tk.Toplevel(parent)
        win.title("GNM Studio   /   全身摆姿")
        width = min(ui.pixels(win, 1160), max(680, win.winfo_screenwidth() - 48))
        height = min(ui.pixels(win, 790), max(420, win.winfo_screenheight() - 90))
        win.geometry(f"{width}x{height}")
        win.minsize(min(width, ui.pixels(win, 760)), min(height, ui.pixels(win, 510)))
        win.configure(bg=ui.BG)
        self.queue = SimpleQueue()
        self.busy = self.dirty = self.loading = self.closed = False
        self.model = self.pose = self.xy = self.saved_pose = None
        # A motion frame reference is an opaque take token and an index, never
        # a reference to the motion arrays or the video decoder.
        self.pose_origin = self.last_pose_save = None
        self.motion_editor = None
        self.geometry_cache = body.PreviewGeometry()
        self.texture = self.tile_backup = None
        self.tile_name = tk.StringVar(win, body.TILE_NAMES[0])
        self.texture_name = tk.StringVar(win, "UV 棋盘  ·  仅供检查")
        self.pending = self.drag = self._callback = self.timer = None
        self.writing = self._start_change = False
        self.history, self.future, self.export_buttons = [], [], []
        self.parameters = {}
        self.status = tk.StringVar(win, "正在读取本地 Body 模型…")
        self.skeleton = tk.BooleanVar(win, True)
        self.focus = tk.BooleanVar(win, False)
        self.antialias = tk.BooleanVar(win, False)
        self.selection = tk.StringVar(win, "准备全身模型…")
        self.joint_name = tk.StringVar(win)
        self.shape_name = tk.StringVar(win)
        self.region = tk.StringVar(win)
        self.mode = tk.StringVar(win, "白模")
        self.modes = {"白模": "clay", "材质": "material", "贴图": "texture",
                      "线框": "wire", "法线": "normal", "深度": "depth"}
        self.sliders = {}
        self.bar = tk.Frame(win, bg=ui.PANEL)
        self.bar.pack(fill="x")
        ui.label(self.bar, "全身摆姿", size=12, bold=True).pack(side="left", padx=14, pady=11)
        self.status_label = ui.label(win, textvariable=self.status, fg=ui.ACCENT, padx=14, width=1)
        self.status_label.pack(side="bottom", fill="x", pady=8)
        ui.tooltip(self.status_label, "导出结束后可点击状态栏打开所在文件夹。")
        self.last_export = None
        self.status_label.bind("<Button-1>", self.show_export)
        self.side = ui.ScrollArea(win)
        self.side.configure(width=ui.pixels(win, 296))
        self.side.pack_propagate(False)
        self.side.pack(side="right", fill="y", padx=(1, 0), pady=(1, 0))
        self.panel = self.side.body
        self.tools = tk.Frame(win, bg=ui.PANEL)
        self.tools.pack(fill="x", pady=(1, 0))
        ui.label(self.tools, textvariable=self.selection, fg=ui.SUB, width=1).pack(
            side="left", fill="x", expand=True, padx=12, pady=8)
        self.stage = tk.Label(win, bg=ui.STAGE, bd=0, highlightthickness=0,
                              width=1, height=1, cursor="crosshair")
        self.stage.pack(fill="both", expand=True)
        self.stage.bind("<Configure>", self.update)
        self.stage.bind("<Button-1>", self.orbit_start)
        self.stage.bind("<B1-Motion>", self.orbit_drag)
        self.stage.bind("<ButtonRelease-1>", self.orbit_end)
        self.stage.bind("<MouseWheel>", self.wheel)
        self.stage.bind("<Button-3>", self.reset_view)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Destroy>", lambda e: self.close(False, force=True) if e.widget == win else None)
        for key, fn in [("<Control-s>", self.save), ("<Control-o>", self.load),
                        ("<Control-z>", self.undo), ("<Control-y>", self.redo),
                        ("<Control-Shift-Z>", self.redo), ("<Key-f>", self.toggle_focus)]:
            win.bind(key, lambda e, cmd=fn: self.shortcut(e, cmd))

        def load():
            with getattr(engine, "_mutex", nullcontext()):
                model = engine._get("body")
                # The Body window owns the large model for its lifetime. Do not
                # pin another copy in a head session after this window closes.
                if hasattr(engine, "_release"):
                    engine._release("body")
                body.Pose.neutral(model)
                return model

        self.start(load, self.build)
        self.timer = win.after(35, self.poll)
        self.stage.focus_set()

    def notice(self, message, error=False):
        self.status_label.configure(fg=ui.WARN if error else ui.ACCENT, cursor="arrow")
        self.status.set(str(message).splitlines()[0] if message else "")
        self.last_export = None

    def shortcut(self, event, command):
        if self.model is None or self.closed:
            return
        if event.keysym.lower() == 'f' and isinstance(event.widget, (tk.Entry, ttk.Combobox)):
            return
        command()
        return 'break'

    def confirm_save(self):
        if self.pose is None or _same_pose(self.saved_pose, self.pose):
            return True
        choice = messagebox.askyesnocancel("全身摆姿", "当前姿势有未保存的更改。要先保存吗？",
                                          parent=self.win)
        return bool(self.save()) if choice else choice is False

    def confirm_texture(self):
        if self.texture is None or self.texture.source is not None:
            return True
        choice = messagebox.askyesnocancel("全身摆姿", "分区图集尚未保存。要先另存 PNG 吗？",
                                          parent=self.win)
        return bool(self.save_texture(immediate=True)) if choice else choice is False

    def _incoming_pose(self, path, loaded):
        # Validate a candidate before asking about unsaved work. Saving to that
        # very same path replaces the candidate we just read.
        previous = self.saved_pose
        if not self.confirm_save():
            return None
        if previous is not self.saved_pose and self.last_pose_save == Path(path).resolve():
            return self.saved_pose.copy()
        return loaded

    def _incoming_texture(self, loaded):
        previous = self.texture
        if not self.confirm_texture():
            return False, None
        if (previous is not self.texture and loaded is not None and loaded.source is not None
                and self.texture.source.resolve() == loaded.source.resolve()):
            return True, self.texture
        return True, loaded

    def can_close(self):
        if self.closed:
            return True
        if self.writing:
            self.notice("正在读写文件，请等待任务完成后再关闭。", True)
            return False
        if self.motion_editor and not self.motion_editor.can_close():
            return False
        self.commit_input()
        return self.confirm_save() and self.confirm_texture()

    def close(self, destroy=True, *, force=False):
        if not self.closed:
            if not force and not self.can_close():
                return False
            if destroy and not force:
                return_focus(self.win)
            if self.motion_editor:
                self.motion_editor.close(destroy, force=True)
            self.closed = True
            if self.timer is not None:
                self.win.after_cancel(self.timer)
            self._callback = self.model = self.pose = self.photo = self.geometry_cache = None
            self.texture = self.pending = self.tile_backup = None
            self.queue = SimpleQueue()
            self.history.clear()
            self.future.clear()
            self.busy = False
            if destroy:
                self.win.destroy()
        return True

    def start(self, job, callback, *, export=False):
        self.busy = True
        self._callback = callback
        results = self.queue
        def task():
            try:
                results.put((job(), None))
            except Exception as exc:
                results.put((None, str(exc) or type(exc).__name__))
        Thread(target=task, name="gnm-body", daemon=not export).start()

    def poll(self):
        if self.closed:
            return
        if not self.queue.empty():
            value, error = self.queue.get()
            callback, self._callback = self._callback, None
            self.busy = False
            if self.writing and self.pending is None:
                self.writing = False
                for button in self.export_buttons:
                    ui.enabled(button, True)
                self.refresh_texture_buttons()
            if error:
                self.notice(error, True)
                if self.model is None:
                    self.selection.set("模型不可用")
                    ui.label(self.stage, "未能载入全身模型\n请在主窗口下载 Body 或检查模型目录",
                             fg=ui.WARN, justify="center").place(relx=.5, rely=.5, anchor="center")
            else:
                try:
                    callback(value)
                except Exception as exc:
                    # A failed preview image transfer must not leave pending
                    # saves or later edits without a polling callback.
                    self.notice(str(exc) or type(exc).__name__, True)
        if self.closed:
            return
        if not self.busy and self.pending is not None:
            (job, done), self.pending = self.pending, None
            self.start(job, done, export=True)
        if self.dirty and not self.busy and self.pose is not None:
            self.dirty = False
            args, options = self.view_snapshot()
            self.start(lambda: body.preview(*args, **options), self.show)
        self.timer = self.win.after(12 if self.busy else 28, self.poll)

    def view_snapshot(self):
        w = max(100, self.stage.winfo_width())
        h = max(100, self.stage.winfo_height())
        idx = self.joint.current() if self.skeleton.get() else -1
        angles = [self.sliders[k].get() for k in ("水平", "俯仰", "缩放")]
        args = self.model, self.pose.copy(), w, h, *angles, self.modes[self.mode.get()], idx
        options = dict(focus=self.joint.current() if self.focus.get() else -1,
                       cache=self.geometry_cache, texture=self.texture,
                       supersample=2 if self.antialias.get() else 1)
        return args, options

    def save_view(self):
        self.commit_input()
        path = filedialog.asksaveasfilename(parent=self.win, defaultextension=".png",
                                             filetypes=[("当前视图 PNG", "*.png")])
        if not path:
            return
        backup = self.tile_backup
        if (backup is not None and backup.source is not None and
                Path(path).resolve() == backup.source.resolve()):
            self.notice("请另选文件名，避免覆盖撤回替换所需的图集", True)
            return
        args, options = self.view_snapshot()
        self.enqueue(lambda: body.save_view(path, *args, **options), self.exported, "正在保存视图…")

    def show(self, result):
        rgb, self.xy = result
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.win)
        self.stage.configure(image=self.photo)

    def build(self, model):
        self.model = model
        self.pose = body.Pose.neutral(model)
        self.saved_pose = self.pose.copy()
        panel = self.panel
        for text, cmd, icon, hint in (("打开姿势", self.load, "folder", "打开姿势 JSON · Ctrl+O"),
                                      ("保存姿势", self.save, "save", "保存姿势 JSON · Ctrl+S"),
                                      ("导入表情", self.expression, "import", "导入首个有效帧，右侧可指定帧号")):
            button = ui.button(self.bar, text, cmd, icon=icon, hint=hint)
            button.pack(side="left", padx=3)
            if cmd == self.expression:
                self.export_buttons.append(button)
        self.undo_button = ui.button(self.bar, "", self.undo, "subtle", icon="undo", hint="撤销 · Ctrl+Z")
        self.undo_button.pack(side="left", padx=(8, 0))
        self.redo_button = ui.button(self.bar, "", self.redo, "subtle", icon="redo", hint="重做 · Ctrl+Y")
        self.redo_button.pack(side="left")
        self.output_button(self.bar, "导出网格", self.export, "primary", icon="export",
                           hint="导出未贴图的静态 GLB 或 OBJ").pack(side="right", padx=12)
        self.example_button = self.output_button(self.bar, "挥手示例", self.example, "accent",
                                                 hint="打开自带的挥手姿势和运动服贴图")
        self.example_button.pack(side="right")
        ui.combo(self.tools, self.mode, self.modes, self.update, width=6).pack(side="right", padx=(0, 12))
        ttk.Checkbutton(self.tools, text="骨架", variable=self.skeleton, command=self.update).pack(
            side="right", padx=5)
        self.focus_button = ui.button(self.tools, "聚焦关节", self.toggle_focus, "subtle",
                                      hint="对准当前关节 · F")
        self.focus_button.pack(side="right", padx=4)
        self.motion_button = self.output_button(panel, "视频动作", self.open_motion, "accent", icon="split",
                                                hint="从单人全身视频提取关节动作，预览和导出骨骼动画")
        self.motion_button.pack(fill="x", pady=(1, 9))
        ui.label(panel, "关节旋转", bold=True, fg=ui.ACCENT).pack(fill="x", pady=(2, 5))
        self.joint = ui.combo(panel, self.joint_name, [_joint(i) for i in model.joint_names],
                              self.sync, width=18)
        self.joint.pack(fill="x")
        self.joint.current(model.joint_names.index("head"))
        for axis in "XYZ":
            self.slider(axis, -180, 180, .1, label=axis + " 轴角分量  ·  °")
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x", pady=4)
        ui.button(row, "重置关节", self.reset_joint).pack(side="left", expand=True, fill="x", padx=(0, 3))
        ui.button(row, "重置全身", self.reset, hint="恢复默认姿势、体型和表情，可撤销").pack(
            side="left", expand=True, fill="x", padx=(3, 0))
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x", pady=(1, 3))
        self.copy_joint = ui.button(row, "镜像到对侧", lambda: self.mirror(True),
                                    hint="将当前旋转镜像给对应关节，保留其他关节")
        self.copy_joint.pack(side="left", expand=True, fill="x", padx=(0, 3))
        ui.button(row, "镜像姿势", self.mirror, hint="交换左右并镜像全部关节，保留体型和表情").pack(
            side="left", expand=True, fill="x", padx=(3, 0))
        ui.line(panel, 6)
        ui.label(panel, "体型与骨长", bold=True, fg=ui.ACCENT).pack(fill="x", pady=5)
        self.regions = {}
        for i, key in enumerate(model.identity_names):
            self.regions.setdefault(_shape(key).split(" · ")[0], []).append(i)
        group = tk.Frame(panel, bg=ui.PANEL)
        group.pack(fill="x", pady=(0, 3))
        self.group = ui.combo(group, self.region, self.regions, self.choose_region, width=5)
        self.group.pack(side="left", padx=(0, 5))
        self.shape = ui.combo(group, self.shape_name, (), self.sync, width=8)
        self.shape.pack(fill="x", expand=True)
        self.slider("变化", -3, 3, .01, label="变化  ·  标准差")
        self.select_shape(model.identity_names.index("body_000"))
        ui.line(panel, 6)
        camera = self.camera = ui.Disclosure(panel, "预览机位")
        camera.pack(fill="x")
        self.slider("水平", -180, 180, 1, parent=camera.body)
        self.slider("俯仰", -90, 90, 1, parent=camera.body)
        self.slider("缩放", .4, 10, .05, parent=camera.body)
        row = tk.Frame(camera.body, bg=ui.PANEL)
        row.pack(fill="x", pady=(6, 1))
        ttk.Checkbutton(row, text="抗锯齿 2×", variable=self.antialias, command=self.update).pack(
            side="left", padx=(0, 4))
        self.view_button = self.output_button(row, "保存视图 PNG", self.save_view, "accent",
                                             hint="保存当前机位、显示模式及骨架，输出与画布等大")
        self.view_button.pack(fill="x", expand=True)
        ui.button(camera.body, "恢复全身视图", self.reset_view,
                  hint="右击画面也可重置机位").pack(fill="x", pady=3)
        expression = ui.Disclosure(panel, "表情取帧")
        expression.pack(fill="x", pady=(3, 0))
        row = tk.Frame(expression.body, bg=ui.PANEL)
        row.pack(fill="x", pady=(1, 4))
        self.output_button(row, "指定帧导入", lambda: self.expression(specify=True),
                           hint="输入表演 NPZ 内的帧号，从 1 开始").pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        ui.button(row, "清空表情", self.reset_expression).pack(
            side="left", expand=True, fill="x", padx=(3, 0))
        ui.line(panel, 6)
        ui.label(panel, "贴图与材质", bold=True, fg=ui.ACCENT).pack(fill="x", pady=5)
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x", pady=3)
        self.output_button(row, "载入贴图", self.load_texture, icon="folder",
                           hint="选择绘制好的 2∶1 RGB 贴图并预览").pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        self.clear_button = self.output_button(row, "清除", lambda: self.load_checked(None),
                                               hint="释放当前贴图并显示 UV 棋盘")
        self.clear_button.pack(side="left", padx=(3, 0))
        ui.enabled(self.clear_button, False)
        ui.label(panel, textvariable=self.texture_name, fg=ui.SUB, size=8, width=1).pack(fill="x", pady=2)
        self.output_button(panel, "导出 UV 模板与 OBJ", lambda: self.atlas(False),
                           "accent").pack(fill="x", pady=3)
        row = tk.Frame(panel, bg=ui.PANEL)
        row.pack(fill="x", pady=3)
        self.output_button(row, "贴图 OBJ", lambda: self.atlas(True),
                           hint="选择自绘贴图，导出 OBJ、MTL 和 PNG").pack(
            side="left", expand=True, fill="x", padx=(0, 3))
        self.output_button(row, "贴图 GLB", self.textured,
                           hint="将自绘贴图和模型嵌入单个 GLB").pack(
            side="left", expand=True, fill="x", padx=(3, 0))
        ui.label(panel, "七分区  ·  2∶1 RGB 贴图", fg=ui.MUTED, size=8).pack(fill="x", pady=4)
        tiles = self.tiles = ui.Disclosure(panel, "分区合成")
        tiles.pack(fill="x", pady=(2, 0))
        row = tk.Frame(tiles.body, bg=ui.PANEL)
        row.pack(fill="x", pady=(2, 4))
        self.output_button(row, "替换分区", self.replace_tile, hint="选择一张方图或另一套图集").pack(
            side="right", padx=(6, 0))
        ui.combo(row, self.tile_name, body.TILE_NAMES, width=9).pack(
            fill="x", expand=True)
        row = tk.Frame(tiles.body, bg=ui.PANEL)
        row.pack(fill="x", pady=3)
        self.tile_undo_button = self.output_button(row, "撤回替换", self.undo_tile,
                                                   hint="恢复上一次替换前的分区")
        self.tile_undo_button.pack(side="left", expand=True, fill="x", padx=(0, 3))
        self.save_texture_button = self.output_button(row, "保存图集", self.save_texture, "accent",
                                                     hint="将当前图集另存为 PNG")
        self.save_texture_button.pack(side="left", expand=True, fill="x", padx=(3, 0))
        self.refresh_texture_buttons()
        self.notice("单击骨架选关节，拖动画面旋转，滚轮缩放。按 F 聚焦关节，右键恢复全身视图。")
        self.sync()

    def output_button(self, *args, **kwargs):
        button = ui.button(*args, **kwargs)
        self.export_buttons.append(button)
        return button

    def open_motion(self):
        if self.closed or self.model is None or self.writing:
            return
        self.commit_input()
        if self.motion_editor:
            self.motion_editor.win.deiconify()
            self.motion_editor.win.lift()
            self.motion_editor.canvas.focus_set()
            return
        try:
            from desktop.body_motion import MotionEditor
            self.motion_editor = MotionEditor(self)
        except Exception as exc:
            self.notice(str(exc) or type(exc).__name__, True)

    def slider(self, name, low, high, step, label=None, parent=None):
        default = 1 if name == "缩放" else 0
        value = tk.DoubleVar(self.win, default)
        self.sliders[name] = value
        parameter = ui.Parameter(parent or self.panel, label or name, value, (low, high), step,
                                 default, self.begin, lambda *a, **kw: None, self.notice)
        parameter.pack(fill="x", pady=(5, 0))
        self.parameters[name] = parameter
        ui.watch(parameter, value, lambda *_: self.change(name))

    def begin(self):
        self._start_change = True

    def commit_input(self):
        try:
            current = self.win.focus_get()
        except KeyError:
            # The ttk combobox popdown is a Tcl window with no Python widget.
            return
        for param in self.parameters.values():
            if param.entry == current:
                param.commit(SimpleNamespace(keysym="Return"))
                break

    def change(self, name):
        if self.loading:
            return
        if name in ("X", "Y", "Z", "变化"):
            field, index = ((self.pose.shape, self.shape_id()) if name == "变化" else
                            (self.pose.degrees, (self.joint.current(), "XYZ".index(name))))
            value = np.float32(self.sliders[name].get())
            if value == field[index]:
                return
            if self._start_change or not self.parameters[name].dragging:
                self.remember()
            field[index] = value
            self.refresh_history()
        self._start_change = False
        self.update()

    def shape_id(self):
        return self.regions[self.region.get()][self.shape.current()]

    def select_shape(self, index):
        region = _shape(self.model.identity_names[index]).split(" · ")[0]
        self.region.set(region)
        ids = self.regions[region]
        self.shape.configure(values=[_shape(self.model.identity_names[i]).split(" · ")[1] for i in ids])
        self.shape.current(ids.index(index))

    def choose_region(self):
        self.select_shape(self.regions[self.region.get()][0])
        self.sync()

    def update(self, *_):
        self.dirty = True

    def snapshot(self):
        return self.pose.copy(), self.joint.current(), self.shape_id(), self.pose_origin

    def remember(self):
        if (not self.history or self.history[-1][3] != self.pose_origin
                or not _same_pose(self.history[-1][0], self.pose)):
            self.history.append(self.snapshot())
            del self.history[:-64]
        self.future.clear()

    def refresh_history(self):
        ui.enabled(self.undo_button, bool(self.history))
        ui.enabled(self.redo_button, bool(self.future))
        mark = "" if _same_pose(self.saved_pose, self.pose) else "   •   未保存"
        if self.texture is not None and self.texture.source is None:
            mark += "   •   图集未保存"
        self.win.title("GNM Studio   /   全身摆姿" + mark)

    def recall(self, source, destination, word):
        self.commit_input()
        if not source:
            return
        destination.append(self.snapshot())
        self.pose, joint, shape, self.pose_origin = source.pop()
        self.joint.current(joint)
        self.select_shape(shape)
        self.sync()
        self.notice(word + "上一步姿势编辑")

    def undo(self):
        self.recall(self.history, self.future, "已撤销")

    def redo(self):
        self.recall(self.future, self.history, "已重做")

    def sync(self):
        self.loading = True
        for k, angle in zip("XYZ", self.pose.degrees[self.joint.current()]):
            self.sliders[k].set(float(angle))
        self.sliders["变化"].set(float(self.pose.shape[self.shape_id()]))
        self.selection.set(_joint(self.model.joint_names[self.joint.current()]))
        name = self.model.joint_names[self.joint.current()]
        self.copy_joint.configure(text="镜像到右侧" if name.startswith("left_") else
                                  "镜像到左侧" if name.startswith("right_") else "镜像到对侧")
        ui.enabled(self.copy_joint, name.startswith(("left_", "right_")))
        self.loading = False
        self.refresh_history()
        if self.motion_editor is not None:
            self.motion_editor.refresh_transfer()
        self.update()

    def orbit_start(self, event):
        if self.pose is None:
            return
        self.stage.focus_set()
        self.drag = (event.x, event.y, self.sliders["水平"].get(), self.sliders["俯仰"].get(), False)

    def orbit_drag(self, event):
        if not self.drag:
            return
        x, y, yaw, pitch, dragged = self.drag
        if not dragged and abs(event.x - x) + abs(event.y - y) < 4:
            return
        self.drag = (x, y, yaw, pitch, True)
        self.sliders["水平"].set(round(yaw + .45*(event.x-x) + 180) % 360 - 180)
        self.sliders["俯仰"].set(min(90, max(-90, round(pitch + .4*(event.y-y)))))

    def orbit_end(self, event):
        if self.drag and not self.drag[-1]:
            self.pick(event)
        self.drag = None

    def wheel(self, event):
        if self.pose is not None:
            value = self.sliders["缩放"].get() * (1.15 if event.delta > 0 else 1/1.15)
            self.sliders["缩放"].set(max(.4, min(10, round(value*20)/20)))
        return "break"

    def toggle_focus(self):
        closeup = not self.focus.get()
        self.focus.set(closeup)
        self.sliders["缩放"].set(max(3., self.sliders["缩放"].get()) if closeup else 1.)
        ui.selected(self.focus_button, closeup)
        self.update()

    def reset_view(self, *_):
        if self.pose is not None:
            self.focus.set(False)
            ui.selected(self.focus_button, False)
            for key, value in (("水平", 0), ("俯仰", 0), ("缩放", 1)):
                self.sliders[key].set(value)
            self.update()

    def pick(self, event):
        if self.xy is None or not self.skeleton.get():
            return
        # The previous preview remains centered during a live resize.
        x = event.x - (self.stage.winfo_width() - self.photo.width()) / 2
        y = event.y - (self.stage.winfo_height() - self.photo.height()) / 2
        distances = np.linalg.norm(self.xy - [x, y], axis=1)
        if distances.min() < ui.pixels(self.win, 20):
            self.joint.current(int(distances.argmin()))
            self.sync()

    def reset_joint(self):
        self.commit_input()
        if not np.any(self.pose.degrees[self.joint.current()]):
            return
        self.remember()
        self.pose.degrees[self.joint.current()] = 0
        self.sync()

    def mirror(self, one=False):
        self.commit_input()
        try:
            i = self.joint.current()
            result = body.mirror_pose(self.model, self.pose, i if one else None)
            if not _same_pose(result, self.pose):
                self.remember()
                self.pose = result
            self.joint.current(body.opposite_joint(self.model, i))
            self.sync()
            self.notice("已镜像到" + self.selection.get() if one else "已镜像所有关节，体型和表情不变")
        except Exception as exc:
            self.notice(exc, True)

    def reset(self):
        self.commit_input()
        neutral = body.Pose.neutral(self.model)
        if not _same_pose(self.pose, neutral):
            self.remember()
        self.pose = neutral
        self.reset_view()
        self.sync()
        self.notice("已恢复默认姿势、体型和表情")

    def load(self):
        self.commit_input()
        path = filedialog.askopenfilename(parent=self.win, filetypes=[("Body 姿势", "*.json")])
        if path:
            try:
                loaded = self._incoming_pose(path, body.Pose.load(path, self.model))
                if loaded is None:
                    return
                self.replace_pose(loaded)
                self.notice("已打开 " + path)
            except Exception as exc:
                self.notice(exc, True)

    def replace_pose(self, pose):
        self.pose = pose
        self.pose_origin = None
        self.saved_pose = pose.copy()
        self.history.clear()
        self.future.clear()
        self.sync()

    def example(self):
        self.commit_input()
        folder = Path(__file__).resolve().parent / "examples"
        model = self.model
        def read():
            pose = body.Pose.load(folder / "Body-Pose.json", model)
            texture = body.ColorAtlas.load(folder / "Body-Atlas.png")
            return pose, texture
        def apply(result):
            # Edits can continue during disk I/O. Confirm against the current
            # pose after both example files have successfully loaded.
            self.commit_input()
            pose = self._incoming_pose(folder / "Body-Pose.json", result[0])
            if pose is None:
                self.notice("已取消打开示例，保留当前姿势和贴图。")
                return
            accepted, texture = self._incoming_texture(result[1])
            if not accepted:
                self.notice("已取消打开示例，保留当前姿势和贴图。")
                return
            self.skeleton.set(False)
            self.reset_view()
            self.joint.current(model.joint_names.index("left_elbow"))
            self.replace_pose(pose)
            self.use_texture(texture)
            self.notice("挥手示例已打开。可修改左肘角度，或从右侧导出贴图 GLB。")
        self.enqueue(read, apply, "正在打开挥手示例…")

    def reset_expression(self):
        if np.any(self.pose.expression):
            self.remember()
            self.pose.expression.fill(0)
            self.refresh_history()
            self.notice("已清空表情，体型和姿势不变")
            self.update()

    def expression(self, *, specify=False):
        self.commit_input()
        path = filedialog.askopenfilename(parent=self.win, filetypes=[("GNM 表演", "*.npz")])
        if not path:
            return
        frame = None
        if specify:
            number = simpledialog.askinteger("指定帧导入", "表演文件内的帧号（从 1 开始）",
                                             parent=self.win, minvalue=1, maxvalue=200000)
            if number is None:
                return
            frame = number - 1
        target, previous = self.pose, self.pose.expression.copy()
        def apply(result):
            if self.pose is not target or not np.array_equal(self.pose.expression, previous):
                self.notice("姿势或表情已切换，已忽略之前的表情导入。", True)
                return
            index, expression = result
            if not np.array_equal(self.pose.expression, expression):
                self.remember()
                self.pose.expression[:] = expression
                self.refresh_history()
            self.notice(f"已导入第 {index+1} 帧表情，体型与姿势不变")
            self.update()
        self.enqueue(lambda: body.read_expression(path, frame), apply, "正在读取表演帧…")

    def save(self):
        self.commit_input()
        path = filedialog.asksaveasfilename(parent=self.win, defaultextension=".json",
                                            filetypes=[("Body 姿势", "*.json")])
        if path:
            try:
                if Path(path).suffix.lower() != ".json":
                    raise ValueError("请使用 .json 扩展名保存姿势")
                self.pose.save(path)
                self.saved_pose = self.pose.copy()
                self.last_pose_save = Path(path).resolve()
                self.refresh_history()
                self.notice("已保存 " + path)
                return True
            except Exception as exc:
                self.notice(exc, True)
        return False

    def enqueue(self, job, done, message):
        if self.writing:
            self.notice("请先等待文件读写完成", True)
            return
        self.writing = True
        for button in self.export_buttons:
            ui.enabled(button, False)
        self.notice(message)
        self.pending = job, done

    def submit(self, fn, path, *args):
        self.commit_input()
        model, pose = self.model, self.pose.copy()
        self.enqueue(lambda: fn(path, model, pose, *args), self.exported, "正在导出所选姿势…")

    def exported(self, path):
        self.notice("已导出   ·   点击打开文件夹    " + str(path))
        self.last_export = Path(path)
        self.status_label.configure(cursor="hand2")

    def show_export(self, *_):
        if self.last_export:
            try:
                os.startfile(self.last_export.parent)
            except OSError as exc:
                self.notice(exc, True)

    def export(self):
        self.commit_input()
        path = filedialog.asksaveasfilename(parent=self.win, defaultextension=".glb",
                                            filetypes=[("静态 GLB", "*.glb"), ("静态 OBJ", "*.obj")])
        if path:
            self.submit(body.save_mesh, path)

    def choose_texture(self):
        return filedialog.askopenfilename(parent=self.win, title="选择 2:1 颜色贴图",
                                           filetypes=[("颜色贴图", "*.png *.jpg *.jpeg")])

    def load_texture(self):
        path = self.choose_texture()
        if path:
            self.enqueue(lambda: body.ColorAtlas.load(path), self.load_checked, "正在载入颜色贴图…")

    def load_checked(self, texture):
        accepted, texture = self._incoming_texture(texture)
        if accepted:
            self.use_texture(texture, self.tile_backup if texture is self.texture else None)
        else:
            self.notice("保留当前合成图集")

    def refresh_texture_buttons(self):
        ui.enabled(self.clear_button, self.texture is not None and not self.writing)
        ui.enabled(self.save_texture_button, self.texture is not None and not self.writing)
        ui.enabled(self.tile_undo_button, self.tile_backup is not None and not self.writing)

    def use_texture(self, texture, backup=None):
        self.texture = texture
        self.tile_backup = backup
        self.refresh_texture_buttons()
        self.refresh_history()
        if texture is None:
            self.texture_name.set("UV 棋盘  ·  仅供检查")
            self.notice("已清除贴图。棋盘仅供检查，不会写入导出文件。")
        else:
            h, w = texture.pixels.shape[:2]
            label = texture.source.name if texture.source is not None else "合成图集 · 未保存"
            self.texture_name.set(f"{w} × {h}   {label}")
            self.notice("切换到贴图可查看原色。贴图 OBJ 和贴图 GLB 将使用当前载入的贴图。")
        self.mode.set("材质" if texture is not None else "贴图")
        self.update()

    def replace_tile(self):
        name = self.tile_name.get()
        index = body.TILE_NAMES.index(name)
        path = filedialog.askopenfilename(parent=self.win, title=f"替换{name} · 方形图片或 2∶1 图集",
                                           filetypes=[("颜色贴图", "*.png *.jpg *.jpeg")])
        if not path:
            return
        before = self.texture
        def apply(result):
            self.use_texture(*result)
            self.notice(f"已替换{name}。请用“保存图集”另存 PNG，可撤回最后一次替换。")
        self.enqueue(lambda: body.replace_tile(before, index, path), apply, f"正在合成{name}…")

    def undo_tile(self):
        current, backup = self.texture, self.tile_backup
        if backup is None:
            return
        def apply(texture):
            self.use_texture(texture)
            self.notice("已撤回最后一次分区替换")
        self.enqueue(lambda: backup.restore(current), apply, "正在还原图集…")

    def save_texture(self, *, immediate=False):
        texture = self.texture
        if texture is None or self.writing:
            return False
        path = filedialog.asksaveasfilename(parent=self.win, defaultextension=".png",
                                            filetypes=[("颜色图集 PNG", "*.png")])
        if not path:
            return False
        def apply(saved):
            self.texture = saved
            # Overwriting the original PNG invalidates the previous snapshot's
            # on-disk identity. An undo must still offer to save those pixels.
            backup = self.tile_backup
            if (backup is not None and backup.source is not None and
                    backup.source.resolve() == saved.source.resolve()):
                self.tile_backup = body.TileBackup(backup.tile, backup.previous, None)
            h, w = saved.pixels.shape[:2]
            self.texture_name.set(f"{w} × {h}   {saved.source.name}")
            self.refresh_history()
            self.exported(saved.source)
        if immediate:
            # Only the close/replacement confirmation needs a synchronous
            # decision. Do not discard a composition if the destination fails.
            try:
                apply(texture.save(path))
                return True
            except Exception as exc:
                self.notice(exc, True)
                return False
        self.enqueue(lambda: texture.save(path), apply, "正在保存颜色图集…")

    def textured(self):
        self.commit_input()
        texture = self.texture or self.choose_texture()
        if texture:
            path = filedialog.asksaveasfilename(parent=self.win, defaultextension=".glb",
                                                filetypes=[("嵌入贴图的 GLB", "*.glb")])
            if path:
                self.submit(body.save_textured_glb, path, texture)

    def atlas(self, custom):
        self.commit_input()
        texture = None
        if custom:
            texture = self.texture or self.choose_texture()
            if not texture:
                return
        parent = filedialog.askdirectory(parent=self.win, title="选择保存位置，将在其中新建文件夹")
        if parent:
            folder = Path(parent) / "Body_OBJ"
            i = 1
            while folder.exists():
                folder = Path(parent) / f"Body_OBJ_{i:03}"
                i += 1
            self.submit(body.save_atlas, folder, texture)
