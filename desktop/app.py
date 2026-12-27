"""GNM Studio — standalone, local portrait editor. Run with python desktop/app.py."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import queue
import sys
import tempfile
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if not sys.path or sys.path[0] != str(ROOT):
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageOps, ImageTk
from gnmstudio import __version__
from desktop import components as ui
from desktop import workflow as wf
from desktop import shot_editor, shot_fit
from desktop.components import (BG, PANEL, LINE, SOFT, TEXT, SUB, MUTED, ACCENT, DEEP,
                                RED, WARN, STAGE, FONT, MONO, label, button, combo, entry, line)


EXPRESSIONS = {"smile": "微笑", "blink_left": "左眼闭合", "blink_right": "右眼闭合",
               "jaw": "张口", "brows": "抬眉", "pucker": "噘嘴", "cheeks": "鼓腮"}
CONTROLS = {
    "strength": 1., "smooth": 0, "gap": 0, "neutral": -1, "mirror": False, "eyes": True,
    "pose": True, "original": False, "yaw": 0., "pitch": 0., "roll": 0., "zoom": 1.,
    "dilate": 0, "feather": 0, "flip_y": False, "invert": False, "motion": False,
    "use_card": True, "region": "整个头部", "size": "原始画幅", "view": "原图", "audio": True,
    "mode": "单人视频", "steps": 250, "fixed": False,
    "light": -42., "opacity": .62, "line_width": 1., "fast_preview": True, "supersample": False,
    "translation": True, "eye_link": True, "eye_strength": 1., "gaze_x": 0., "gaze_y": 0.,
    "head_yaw": 0., "head_pitch": 0., "head_roll": 0., "camera": "",
    "expression_motion": False, "fast_video": False, **dict.fromkeys(EXPRESSIONS, 0.),
}
OPTIONS = {"view": ("原图", *wf.VIEWS), "region": tuple(wf.REGIONS),
           "size": tuple(wf.SIZES), "mode": ("单人视频", "同人多图", "独立批图"),
           "steps": (250, 500, 1000, 2000)}
ROTATION_KEYS = ("gaze_x", "gaze_y", "head_yaw", "head_pitch", "head_roll")
EDIT_KEYS = ("strength", "smooth", "gap", "neutral", "mirror", "eyes", "pose", "original", "use_card",
             "translation", "eye_link", "eye_strength", *ROTATION_KEYS)
CAMERA_KEYS = ("yaw", "pitch", "roll", "zoom")
NO_PREVIEW_CHANGE = {"steps", "fast_video", "audio", "supersample", "camera", "mode", "fixed",
                     "export_format", "live2d", "shot_cuts", "quality_render"}
RANGES = {"strength": (0, 2), "smooth": (0, 15), "gap": (0, 12), "yaw": (-180, 180),
          "pitch": (-90, 90), "roll": (-180, 180), "zoom": (.3, 3), "dilate": (-32, 32),
          "feather": (0, 40)}
RANGES.update({"light": (-180, 180), "opacity": (0., 1.), "line_width": (.5, 4.)})
RANGES.update({"eye_strength": (0., 2.), "gaze_x": (-25, 25), "gaze_y": (-25, 25),
               "head_yaw": (-45, 45), "head_pitch": (-45, 45), "head_roll": (-45, 45)})
RANGES.update(dict.fromkeys(EXPRESSIONS, (0., 1.)))
PICTURES = " ".join("*." + e for e in wf.PICTURES)
MOVIES = " ".join("*." + e for e in wf.MOVIES)
ADAPTERS = {"单人视频": "video", "同人多图": "multi", "独立批图": "batch"}


def validate_controls(values):
    valid = CONTROLS.copy()
    for key, ref in valid.items():
        value = values.get(key, ref)
        if type(ref) in (bool, str) and type(value) is not type(ref):
            continue
        if type(ref) in (int, float) and (type(value) not in (int, float)
                or abs(value) > 1e9 or not math.isfinite(value)):
            continue
        if type(ref) is int and int(value) != value:
            continue
        if key in OPTIONS and value not in OPTIONS[key]:
            continue
        if key in RANGES and not RANGES[key][0] <= value <= RANGES[key][1]:
            continue
        valid[key] = type(ref)(value)
    if "translation" not in values:
        valid["translation"] = valid["pose"]
    return valid


def refinement_modes(take):
    """Return ordinary and accelerated refinement availability for the loaded source track."""
    if (take is None or take.meta.get("landmark_indices") is None or take.meta.get("edited")
            or take.meta.get("retargeted") or not np.any(take.valid)):
        return False, False
    valid = take.valid
    if take.meta.get("shot_repairs"):
        # A fixed-box video can gain observations in the repaired shot alone.
        valid = valid & (np.max(take.sigmas, axis=(1, 2)) > 0)
        if not valid.any():
            return False, False
    consecutive = (take.mode == "video" and len(take) > 1 and
                   np.any(valid[:-1] & valid[1:] & (take.shots[:-1] == take.shots[1:])))
    return True, bool(consecutive)


def validate_project(result, api):
    """Validate state before replacing the open document or closing its decoder."""
    media, take, card, original, state, missing = result
    try:
        track = state.get("_track")
        timeline = take if take is not None else track
        if media is None and timeline is None:
            raise ValueError("工程没有可用的分析参数，且未找到原素材。请恢复原文件后重新打开。")
        offset = state.get("offset", 0)
        total = media.total if media else offset + len(timeline)
        for key, default in (("first", offset), ("last", total-1), ("frame", offset)):
            value = state.get(key, default)
            if type(value) is not int or value < 0:
                raise ValueError("工程时间线数据无效")
            state[key] = min(total - 1, max(0 if media else offset, value))
        if state["first"] > state["last"]:
            raise ValueError("工程入点晚于出点")
        if state.get("shot_cuts") is not None:
            source_total = total
            if media is None and "_offline" in state:
                saved = state["_offline"][1]
                if isinstance(saved, dict) and saved.get("video") and type(saved.get("frames")) is int:
                    source_total = saved["frames"]
            if not (media.video if media is not None else timeline.mode == "video"):
                raise ValueError("只有视频工程可以自定镜头边界")
            state["shot_cuts"] = shot_editor.validate_cuts(state["shot_cuts"], source_total)
        state["offset"] = offset
        box = state.get("box")
        if box is not None:
            width, height = media.size if media else (timeline.width, timeline.height)
            if (not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(v) is not int for v in box)
                    or not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height):
                raise ValueError("工程中的人脸选框不在画面内")
        for name in ("cam_a", "cam_b", "face_a", "face_b"):
            key = state.get(name)
            keys = CAMERA_KEYS if name.startswith("cam") else EXPRESSIONS
            if key is None:
                continue
            if not isinstance(key, dict) or any(
                    type(key.get(k)) not in (int, float) or not RANGES[k][0] <= key[k] <= RANGES[k][1]
                    for k in keys):
                raise ValueError("工程的首尾机位或表情参数无效")
            state[name] = {k: float(key[k]) for k in keys}
        wf.live2d_mapping(state.get("live2d", {}))
        wf.quality.options(state.get("quality_render"))
        valid = validate_controls(state)
        if valid["camera"]:
            api.parse_camera(valid["camera"])
        neutral = valid["neutral"]
        if neutral >= 0 and (take is None or neutral >= len(take) or not take.valid[neutral]):
            raise ValueError("工程中的中性帧无效")
        if valid["motion"] and not (state.get("cam_a") and state.get("cam_b")):
            valid["motion"] = False
        if valid["expression_motion"] and not (state.get("face_a") and state.get("face_b")):
            valid["expression_motion"] = False
        if media is None and valid["view"] in ("原图", "叠加"):
            valid["view"] = "白模" if take is not None else "关键点"
        if take is None and valid["view"] != "原图":
            valid["view"] = "关键点" if track is not None else "原图"
        state.update(valid)
        return media, take, card, original, state, missing
    except Exception:
        if media is not None:
            media.close()
        raise


def production_api():
    import gnmstudio.api as api
    if not Path(api.__file__).resolve().is_relative_to(ROOT / "gnmstudio"):
        raise ImportError("加载到了外部同名软件包，请检查启动目录")
    return api


def folder(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    if hasattr(os, "startfile"):
        os.startfile(str(path))


def display_name(path, limit=25):
    name = Path(path).name
    return name if len(name) <= limit else name[:limit - 10] + "…" + name[-9:]


def output_label(path):
    """Keep a portable install's output label short and easy to recognize."""
    path = Path(path)
    if path.is_relative_to(ROOT):
        return "程序目录 / " + path.relative_to(ROOT).as_posix()
    return str(path)


@dataclass
class PendingSave:
    """The native confirmation prompt may continue processing Tk worker events."""
    exit_requested: bool = False
    saved: bool = False
    confirming_exit: bool = False
    resume: Callable[[], None] | None = None


@dataclass(frozen=True, eq=False)
class _Role:
    """Keep a reference to a one-frame card, never copy a performance into undo."""
    card: object
    name: str

    def __eq__(self, other):
        # A Take contains NumPy arrays, whose equality is not scalar.
        return isinstance(other, _Role) and self.card is other.card and self.name == other.name


class Studio:
    # The controller is created on demand, after the main interface is ready.
    updater = None

    def __init__(self, root, api=None, cfg=None):
        self.root = root
        ui.configure(root)
        icon = ROOT / "desktop" / "gnm.ico"
        if icon.is_file() and os.name == "nt":
            try:
                root.iconbitmap(default=str(icon))
            except tk.TclError:
                pass
        self.api = api or production_api()
        self.cfg = {**wf.DEFAULTS, **(cfg or wf.paths_from_settings())}
        self.worker = wf.Worker()
        self.engine = None
        self.busy = self.previewing = self.playing = self.closing = False
        self.cancellable = False
        self.pending_save = None
        self.inspections = 0
        self.retry_action = None
        self.preview_wanted = False
        self.preview_job = None
        self.play_job = self.next_frame_at = None
        self.preview_serial = 0
        self.preview_error = self.comparison_image = self.body_editor = None
        self.project_quality = None
        self.comparing = self.split_drag = False
        self.divider = .5
        self.parameters = {}
        self.buttons, self.checks = {}, {}
        self.live_inputs = []
        self.undo_baseline = None
        self._pending_edit = self._saved_edits = None
        self.future = []
        self.quality_source = self.uncertain = self.noise = self.fills = None
        self.can_refine = self.can_fast_video = False
        self.offline_reference = None
        self.doc_path = self.last_export = None
        self.snapshot_name = ""
        self.frame = 0
        self.first = self.last = self.offset = 0
        self.total, self.fps = 1, 30.0
        self.media = self.take = self.original_take = self.track = self.card = None
        self.card_name = ""
        self.history = []
        self.box = self.drag = self.display_rect = self.current_image = None
        self.box_frame = self.shown_frame = self.shown_view = self.drag_frame = None
        self.repair_backup = None
        self.photos_backup = None
        self.shot_cuts = None
        self.cam_a = self.cam_b = self.face_a = self.face_b = None
        self.live2d = wf.live2d_mapping({})
        self.quality_render = wf.quality.options()
        self.quality_panel = None
        self.edit_cache = self.curve_cache = self.track_key = None
        self.has_unsaved = False
        self.last_output = None
        self.progress_time = 0
        self.source_title = tk.StringVar(root, "尚未导入")
        self.info = tk.StringVar(root, "照片  /  视频  /  参数")
        self.box_label = tk.StringVar(root, "在原图上拖动，框选目标人脸")
        self.card_label = tk.StringVar(root, "未指定目标角色")
        self.report_label = tk.StringVar(root, "未分析")
        self.clock = tk.StringVar(root, "00:00.000")
        self.counter = tk.StringVar(root, "1 / 1")
        self.interval = tk.StringVar(root, "1 — 1")
        self.frame_input = tk.StringVar(root, "1")
        self.notice = tk.StringVar(root, "就绪")
        self.layer_info = tk.StringVar(root, "原始坐标")
        self.neutral_label = tk.StringVar(root, "未校准")
        self.tab = tk.StringVar(root, "表演")
        self.export_format = tk.StringVar(root, wf.FORMATS[0])
        self.device_info = tk.StringVar(root, "")
        self.document = tk.StringVar(root, "")
        self.loop = tk.BooleanVar(root, False)
        self.summary = tk.StringVar(root, "")
        self.vars = {}
        for key, val in CONTROLS.items():
            cls = {bool: tk.BooleanVar, str: tk.StringVar, float: tk.DoubleVar, int: tk.IntVar}[type(val)]
            self.vars[key] = cls(root, val)
        self.build()
        self._collect_inputs(self.root)
        self.reset_history()
        self._checkpoint()
        self.events_id = root.after(25, self.poll)
        root.bind("<Destroy>", self._cancel_timers, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.status("选择素材、载入已有表演，或从模板头开始")
        self.describe()

    def apply_cache(self):
        path = Path(self.cfg["cache"])
        path.mkdir(parents=True, exist_ok=True)
        for name in ("TMP", "TEMP", "TMPDIR", "NUMBA_CACHE_DIR"):
            os.environ[name] = str(path)
        tempfile.tempdir = str(path)

    def build(self):
        root = self.root
        root.title(f"GNM Studio {__version__}   ·   角色与表演")
        root.configure(bg=ui.LINE)
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        dpi = float(root.tk.call("tk", "scaling")) / (96 / 72)
        scale = min(1.65, max(.9, dpi), screen_w / 1120)
        width = min(screen_w - 32, int(1490 * scale))
        height = min(screen_h - int(92 * scale), int(920 * scale))
        root.geometry(f"{width}x{height}+{(screen_w-width)//2}+{max(0, (screen_h-height)//3)}")
        root.minsize(min(int(1000 * scale), width), min(int(625 * scale), height))
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        bar = tk.Frame(root, bg=ui.HEADER, padx=14, pady=8)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 1))
        from desktop import credits
        self.brand = ui.glyph(root, "brand", ACCENT, 29)
        self.credits_button = credits.brand(bar, self)
        tk.Frame(bar, width=1, bg=ui.BRAND).pack(side="left", padx=(0, 10), pady=5, fill="y")
        for title, cmd, icon, hint in (("导入素材", self.import_media, "import", "导入照片或视频   Ctrl+O"),
                                       ("打开工程", self.open_project, "folder", "选择工程目录中的 scene.json"),
                                       ("保存工程", self.save_project, "save", "保存新快照   Ctrl+S   ·   命名保存   Ctrl+Shift+S")):
            action = self.buttons[title] = button(bar, title, cmd, "subtle", icon=icon, hint=hint)
            action.pack(side="left", padx=1)
            if icon == "import":
                self.import_options = button(bar, "▾", self.more_inputs, "subtle", padx=3,
                                             hint="载入表演、浮点 RGB 视频、镜头边界与恒帧率转换")
                self.import_options.pack(side="left", padx=(0, 3))
                self.import_menu = tk.Menu(bar, tearoff=False, bg=SOFT, fg=TEXT, borderwidth=0,
                                           activebackground=DEEP, activeforeground=ACCENT, font=(FONT, 9))
                self.import_menu.add_command(label="导入照片或视频", command=self.import_media, accelerator="Ctrl+O")
                self.import_menu.add_command(label="载入表演参数", command=self.import_take)
                self.import_menu.add_separator()
                self.import_menu.add_command(label="转为恒帧率副本…", command=self.convert_dialog,
                                             accelerator="Ctrl+T")
                self.import_menu.add_command(label="镜头边界…", command=self.edit_shots, accelerator="Ctrl+B",
                                             state="disabled")
                self.import_menu.add_command(label="导入浮点 RGB 视频…", command=self.import_float_video,
                                             accelerator="Ctrl+Shift+O")
                self.import_menu.add_separator()
                self.import_menu.add_command(label="恢复上次修正前的快照…", command=self.restore_repair,
                                             state="disabled")
        self.buttons["快照"] = button(bar, "快照", self.browse_projects, "subtle", padx=6,
                                       hint="查找、打开和命名保存工程快照   Ctrl+P")
        self.buttons["快照"].pack(side="left", padx=1)
        button(bar, "导出作品", self.show_export, "primary", icon="export", padx=13,
               hint="打开输出面板   Ctrl+E").pack(side="right")
        button(bar, "模型与设置", self.settings, "subtle", icon="settings").pack(side="right", padx=(2, 10))
        button(bar, "", self.help, "subtle", icon="help", hint="操作指南与快捷键   F1").pack(side="right")
        label(bar, textvariable=self.document, size=8, fg=MUTED, anchor="center",
              width=1).pack(side="left", fill="x", expand=True, padx=8)

        content = self.content = tk.Frame(root, bg=ui.HOVER)
        self.stage_only = False
        self.panel_widths = int(235 * scale), int(278 * scale)
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, minsize=int(235 * scale))
        content.columnconfigure(1, weight=1)
        content.columnconfigure(2, minsize=int(278 * scale))
        content.rowconfigure(0, weight=1)
        self.left = ui.ScrollArea(content)
        self.left.grid(row=0, column=0, sticky="nsew")
        self.build_left(self.left.body)
        center = tk.Frame(content, bg=STAGE)
        center.grid(row=0, column=1, sticky="nsew", padx=2)
        self.build_view(center)
        right = self.right = tk.Frame(content, bg=PANEL)
        right.grid(row=0, column=2, sticky="nsew")
        self.build_right(right)

        status_bar = tk.Frame(root, bg=PANEL, padx=12, pady=4)
        status_bar.grid(row=2, column=0, sticky="ew", pady=(1, 0))
        self.indicator = label(status_bar, "●", fg=ui.GOOD, size=9)
        self.indicator.pack(side="left", padx=(0, 6))
        self.release_btn = button(status_bar, "释放模型", self.release_models, "subtle", pady=2,
                                  hint="释放本应用的推理模型、几何和曲线缓存，保留当前工程")
        self.release_btn.pack(side="right", padx=(6, 0))
        self.update_badge = button(status_bar, "", self.updates, "accent", pady=2, hint="打开软件更新")
        label(status_bar, textvariable=self.device_info, fg=SUB, size=8).pack(side="right", padx=5)
        tk.Frame(status_bar, width=1, bg=LINE).pack(side="right", fill="y", pady=5, padx=5)
        self.stop_btn = button(status_bar, "取消", self.cancel, "normal", pady=2)
        self.stop_btn.pack(side="right", padx=(5, 0))
        ui.enabled(self.stop_btn, False)
        self.restart_btn = button(status_bar, "重试", self.retry, "normal", pady=2)
        self.restart_btn.pack(side="right")
        ui.enabled(self.restart_btn, False)
        self.progress = ttk.Progressbar(status_bar, length=104)
        self.progress.pack(side="right", padx=10)
        self.status_widget = label(status_bar, textvariable=self.notice, fg=SUB, size=9, width=1)
        self.status_widget.pack(side="left", fill="x", expand=True)
        ui.tooltip(self.status_widget, self.notice.get)

        root.bind("<ButtonPress-1>", self.commit_field, add="+")
        for seq, fn in (("<Control-o>", self.import_media), ("<Control-s>", self.save_project),
                        ("<Control-p>", self.browse_projects), ("<Control-Shift-S>", self.name_project),
                        ("<Control-t>", self.convert_dialog), ("<Control-r>", self.repair_shot),
                        ("<Control-g>", self.focus_clock),
                        ("<Control-b>", self.edit_shots), ("<Control-Shift-O>", self.import_float_video),
                        ("<Control-e>", self.show_export), ("<Control-z>", self.undo),
                        ("<Control-y>", self.redo), ("<Control-Shift-Z>", self.redo),
                        ("<Escape>", self.escape), ("<space>", self.toggle_play),
                        ("<Left>", lambda: self.seek(self.frame - 1)),
                        ("<Right>", lambda: self.seek(self.frame + 1)),
                        ("<Home>", lambda: self.seek(self.first)), ("<End>", lambda: self.seek(self.last)),
                        ("<Key-bracketleft>", lambda: self.next_shot(-1)),
                        ("<Key-bracketright>", lambda: self.next_shot(1)),
                        ("<Key-c>", self.toggle_comparison), ("<F1>", self.help), ("<F11>", self.toggle_panels),
                        ("<Key-i>", lambda: self.trim("in")), ("<Key-o>", lambda: self.trim("out"))):
            root.bind(seq, lambda event, action=fn: self.shortcut(event, action))

    def commit_field(self, event=None):
        focus = self.root.tk.call("focus")
        if not focus or event is not None and focus == str(event.widget):
            return
        for parameter in self.parameters.values():
            if str(parameter.entry) == focus:
                parameter.commit(event)
                break

    def shortcut(self, event, action):
        # A local grab redirects pointer events only. While focus is moving
        # to a modal dialog, a repeated key may still reach the root.
        try:
            owner = self.root.grab_current()
        except (KeyError, tk.TclError):  # a native menu / ttk popdown
            return "break"
        if owner is not None and owner is not self.root:
            return "break"
        if event.keysym == "Escape" and self.busy:
            self.escape()
            return "break"
        if self.busy or self.closing:
            return
        if isinstance(event.widget, (tk.Entry, tk.Text, ttk.Entry)) and not (
                isinstance(event.widget, ttk.Combobox) and event.widget.instate(["readonly"])):
            # Leave ordinary typing, caret navigation and local text shortcuts
            # to the active field. Document actions still commit a pending edit.
            if event.keysym not in ("F1", "F11") and not (
                    event.state & 4 and event.keysym.lower() in ("s", "o", "e", "t", "g", "p")):
                return
            self.commit_field()
            self.canvas.focus_set()
        if event.keysym in ("space", "Left", "Right", "Home", "End") and isinstance(
                event.widget, (tk.Scale, tk.Button, ttk.Checkbutton, tk.Listbox, ttk.Combobox)):
            return
        action()
        return "break"

    def build_left(self, body):
        def group(text, index):
            row = tk.Frame(body, bg=PANEL)
            row.pack(fill="x", pady=(1, 4))
            label(row, index, mono=True, size=9, fg=ACCENT, bg=DEEP, padx=5, pady=1).pack(side="left")
            label(row, text, bold=True, size=10).pack(side="left", padx=7)
            return row
        sources = group("素材与工程", "01")
        self.relink_btn = button(sources, "重新关联", lambda: self.import_media(relink=True), "subtle",
                                 hint="关联移动后的源文件，保留现有分析和编辑", padx=2, pady=1)
        self.relink_btn.pack(side="right")
        label(body, textvariable=self.source_title, bold=True).pack(fill="x", pady=(2, 0))
        label(body, textvariable=self.info, fg=SUB, size=8).pack(fill="x", pady=(1, 3))
        self.files = tk.Listbox(body, height=3, width=1, bd=0, highlightthickness=0,
                                bg=BG, fg=SUB, font=(FONT, 9), relief="flat",
                                activestyle="none", selectbackground=DEEP, selectforeground=ACCENT,
                                exportselection=False)
        self.files.bind("<<ListboxSelect>>", self.pick_file)
        self.sort_photos = button(body, "整理参考照片…", self.review_photos, "accent",
                                  hint="预览、检查误差、排序并重新计算，不会改动照片文件")
        self.photo_menu_visible = False
        self.source_actions = self.row(body, ("载入参数", self.import_take), ("模板头", self.template))
        self.demo_path = ROOT / "data" / "projects" / "First-Take" / "scene.json"
        if not self.demo_path.is_file():
            self.demo_path = ROOT / "examples" / "First-Take" / "scene.json"
        if self.demo_path.is_file():
            self.row(body, ("身体摆姿", self.body_pose),
                     ("打开示例", lambda: self.open_project(self.demo_path)))
        else:
            button(body, "身体摆姿", self.body_pose).pack(fill="x", pady=3)
        line(body, 6)
        analysis = group("分析设置", "02")
        self.buttons["修正本镜头"] = button(analysis, "修正本镜头", self.repair_shot, "accent",
                                              padx=4, pady=1, hint="回到原图框选正确目标，单独重算当前镜头   Ctrl+R")
        self.mode_picker = combo(body, self.vars["mode"], OPTIONS["mode"], self.changed)
        self.mode_picker.pack(fill="x")
        self.cut_settings = button(body, "", self.edit_shots, "accent", pady=2, padx=2,
                                   hint="设置下次分析的镜头边界。当前结果保持不变   Ctrl+B")
        label(body, textvariable=self.box_label, fg=SUB, size=8).pack(fill="x", pady=(5, 0))
        self.check(body, "fixed", "仅用固定框，跳过定位")
        advanced = self.camera_group = ui.Disclosure(body, "相机内参")
        advanced.pack(fill="x")
        label(advanced.body, "fx, fy, cx, cy  ·  像素，留空自动估计", fg=SUB, size=8).pack(fill="x")
        self.intrinsics = entry(advanced.body, self.vars["camera"], 16)
        self.intrinsics.pack(fill="x", ipady=4, pady=4)
        self.intrinsics.bind("<FocusOut>", lambda _e: self.changed())
        self.intrinsics.bind("<Return>", lambda _e: self.canvas.focus_set())
        self.intrinsics.bind("<KeyRelease>", lambda _e: self._sync_dirty(self._edit_state()) if self.media else None)
        self.row(body, ("清除选框", self.clear_box), ("跟踪预览", lambda: self.analyze(True)))
        actions = tk.Frame(body, bg=body["background"])
        actions.pack(fill="x", pady=(3, 0))
        self.buttons["分析"] = button(actions, "计算三维表演", self.analyze, "primary", padx=4)
        self.buttons["分析"].pack(side="left", fill="x", expand=True)
        self.hold_button = button(actions, "定格优化…", lambda: self.analyze(holds=True), "accent", padx=5,
                                  hint="单独分析定格、逐帧动画或重复升帧素材。仅合并连续且像素相同的画面，保留原片时间轴。")
        report_row = tk.Frame(body, bg=body["background"])
        report_row.pack(fill="x", pady=(5, 0))
        self.analysis_button = button(report_row, "分析信息", self.analysis_info, "subtle",
                                      pady=1, padx=3, font=(ui.FONT, 8),
                                      hint="查看定位、预测、设备、核验和回退记录")
        self.analysis_button.pack(side="right")
        report = label(report_row, textvariable=self.report_label, fg=ACCENT, size=8, width=1)
        report.pack(side="left", fill="x", expand=True)
        ui.tooltip(report, self.analysis_summary)
        self.noise_label = label(body, fg=SUB, size=8)
        ui.tooltip(self.noise_label, "当前帧 729 个关键点位置标准差中位数与人脸框对角线之比。"
                   "超过 1.5% 标黄，建议核对画面。手动框和补帧没有原始定位测量。")
        self.analysis_separator = tk.Frame(body, height=1, bg=LINE)
        self.analysis_separator.pack(fill="x", pady=6)
        roles = group("目标角色", "03")
        label(body, textvariable=self.card_label, fg=SUB, size=8).pack(fill="x")
        self.row(body, ("载入角色", self.load_card), ("存为角色", self.save_card))
        self.check(body, "use_card", "用目标角色承接表演")
        self.buttons["清除角色"] = button(roles, "清除", self.clear_card, "subtle",
                                          hint="从当前工程移除目标角色，不删除磁盘文件", padx=2, pady=1)
        self.buttons["清除角色"].pack(side="right")

    def row(self, body, *actions):
        row = tk.Frame(body, bg=PANEL)
        row.pack(fill="x", pady=3)
        for i, (text, action) in enumerate(actions):
            row.columnconfigure(i, weight=1, uniform="btn")
            btn = self.buttons[text] = button(row, text, action, padx=2, pady=4)
            btn.grid(row=0, column=i, sticky="ew", padx=(4 if i else 0, 0))
        return row

    def check(self, body, key, name):
        check = self.checks[key] = ttk.Checkbutton(body, text=name, variable=self.vars[key],
                                                   command=self.changed)
        check.pack(fill="x", pady=2)
        return check

    def build_view(self, frame):
        header = tk.Frame(frame, bg=PANEL, padx=9, pady=5)
        header.pack(fill="x")
        self.view_picker = combo(header, self.vars["view"], OPTIONS["view"], self.layer_changed, width=7)
        self.view_picker.pack(side="left", padx=(0, 7))
        self.views = {}
        for name in ("原图", "白模", "叠加"):
            widget = self.views[name] = button(header, name, lambda n=name: self.layer(n), "subtle", pady=3, padx=6)
            widget.pack(side="left", padx=1)
        self.compare_btn = button(header, "对比", self.toggle_comparison, "subtle", icon="split", pady=3,
                                  hint="左侧显示原图，拖动分隔线比较渲染结果   C")
        self.compare_btn.pack(side="left", padx=(5, 0))
        self.focus_btn = button(header, "专注", self.toggle_panels, "subtle", pady=3, padx=6,
                                hint="显示或隐藏左右面板   F11")
        self.focus_btn.pack(side="right")
        label(header, textvariable=self.layer_info, fg=SUB, mono=True, size=9, anchor="e",
              width=1).pack(side="right", expand=True, fill="x")
        self.canvas = tk.Canvas(frame, bg=STAGE, width=1, height=1, bd=0, highlightthickness=0)
        self.welcome = tk.Frame(self.canvas, bg=STAGE)
        button(self.welcome, "导入素材", self.import_media, "primary", icon="import", padx=12).pack(side="left")
        if self.demo_path.is_file():
            button(self.welcome, "打开示例", lambda: self.open_project(self.demo_path), padx=12).pack(side="left", padx=(8, 0))
        else:
            button(self.welcome, "创建模板头", self.template, padx=12).pack(side="left", padx=(8, 0))
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self.draw())
        self.canvas.bind("<Button-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<Motion>", self.cursor_hint)
        self.canvas.bind("<ButtonRelease-1>", self.end_drag)
        self.canvas.bind("<Button-3>", lambda _e: self.clear_box() if self.vars["view"].get() == "原图" else None)
        self.canvas.bind("<MouseWheel>", self.zoom)
        self.canvas.bind("<Double-Button-1>", lambda _e: self.import_media() if self.media is self.take is None else None)
        self.hint = label(frame, "", fg=MUTED, size=8, anchor="center")
        self.hint.pack(fill="x", pady=(0, 6))
        timeline = tk.Frame(frame, bg=PANEL, padx=10, pady=7)
        timeline.pack(fill="x")
        controls = tk.Frame(timeline, bg=PANEL)
        controls.pack(fill="x", pady=(0, 7))
        self.transport = []
        for text, action, hint in (("│◀", lambda: self.next_shot(-1), "本镜头起点或上个镜头   ["),
                                   ("◀", lambda: self.seek(self.frame-1), "上一帧   ←"),
                                   ("播放", self.toggle_play, "播放或暂停   空格"),
                                   ("▶", lambda: self.seek(self.frame+1), "下一帧   →"),
                                   ("▶│", lambda: self.next_shot(1), "下个镜头   ]")):
            control = button(controls, text, action, "accent" if text == "播放" else "subtle", hint=hint,
                             pady=2, padx=5 if text == "播放" else 3)
            control.pack(side="left")
            if text == "播放":
                self.play = control
            self.transport.append(control)
        self.time_box = entry(controls, self.clock, width=10)
        self.time_box.configure(font=(MONO, 10), fg=ACCENT, justify="center",
                                background=STAGE, highlightbackground=ui.HOVER)
        self.time_box.pack(side="left", padx=5, ipady=2)
        ui.tooltip(self.time_box, "按时间定位   Ctrl+G   ·   输入 1:23.500 或 83.5 秒，按回车跳转")
        self.loop_btn = ttk.Checkbutton(controls, text="循环", variable=self.loop)
        self.loop_btn.pack(side="left")
        label(controls, textvariable=self.counter, mono=True, size=10, fg=SUB).pack(side="right", padx=(6, 0))
        jump = self.jump = entry(controls, self.frame_input, width=6)
        jump.pack(side="right", ipady=2)
        ui.tooltip(jump, "输入帧号或 +10、-10，按回车定位。也可输入 1:23.500")
        for field in (jump, self.time_box):
            field.bind("<Return>", self.goto)
            field.bind("<KP_Enter>", self.goto)
            field.bind("<FocusIn>", lambda _e: self.pause())
            field.bind("<FocusOut>", self.restore_position)
            field.bind("<Escape>", self.cancel_position)
        self.timeline = ui.Timeline(timeline, self.seek, self.trim_range)
        self.timeline.pack(fill="x")
        trim = tk.Frame(timeline, bg=PANEL)
        trim.pack(fill="x", pady=(6, 0))
        for txt, kind in (("入点 I", "in"), ("出点 O", "out"), ("全段", "all")):
            widget = button(trim, txt, lambda k=kind: self.trim(k), "subtle", pady=2, padx=5)
            widget.pack(side="left")
            self.transport.append(widget)
        self.issue_btn = button(trim, "检查帧", self.next_issue, "subtle", pady=2, padx=4,
                                hint="跳至下一处原始缺帧或定位不确定度较高的帧")
        self.issue_btn.pack(side="left")
        label(trim, textvariable=self.interval, fg=SUB, size=8, width=1,
              anchor="e").pack(side="right", expand=True, fill="x")

    def build_right(self, frame):
        top = tk.Frame(frame, bg=PANEL, padx=12, pady=8)
        top.pack(fill="x")
        label(top, "属性", size=10, bold=True).pack(side="left")
        self.redo_btn = button(top, "", self.redo, "subtle", icon="redo", hint="重做   Ctrl+Y", pady=3)
        self.redo_btn.pack(side="right")
        self.undo_btn = button(top, "", self.undo, "subtle", icon="undo", hint="撤销   Ctrl+Z", pady=3)
        self.undo_btn.pack(side="right")
        button(top, "还原参数", self.reset, "subtle", pady=3).pack(side="right")
        ui.Tabs(frame, self.tab, ("表演", "镜头", "输出"), self.change_tab).pack(fill="x", padx=9)
        self.export_action = tk.Frame(frame, bg=PANEL, padx=12, pady=8)
        self.summary_line = label(self.export_action, textvariable=self.summary, size=8, fg=SUB, anchor="center")
        self.summary_line.pack(fill="x", pady=(0, 6))
        self.summary_line.bind("<Configure>", lambda event: self.summary_line.configure(
            wraplength=max(1, event.width - 4)))
        self.fit_action = button(self.export_action, "使用已分析范围", self.fix_export, "accent", pady=3)
        self.buttons["导出"] = button(self.export_action, "开始导出", self.export, "primary", icon="export")
        self.buttons["导出"].pack(fill="x")
        self.pages = {key: ui.ScrollArea(frame) for key in ("表演", "镜头", "输出")}
        self.change_tab()
        p = self.pages["表演"].body
        label(p, "表演调整", bold=True, size=10).pack(fill="x", pady=(4, 6))
        self.slider(p, "strength", "表情强度", .01)
        self.slider(p, "smooth", "平滑半径 · 帧")
        self.slider(p, "gap", "允许补齐 · 帧")
        self.check(p, "pose", "跟随头部姿态")
        self.check(p, "translation", "跟随平移与相机")
        self.check(p, "eyes", "跟随眼球旋转")
        self.check(p, "mirror", "左右镜像")
        self.check(p, "original", "查看原始解，略过角色与编辑")
        line(p, 7)
        face = self.face_group = ui.Disclosure(p, "局部表情")
        face.pack(fill="x")
        label(face.body, "将表情叠加在当前表演上，需要 OpenXR 头部模型。", fg=SUB, size=8,
              wraplength=ui.pixels(p, 226), justify="left").pack(fill="x", pady=4)
        for key, title in EXPRESSIONS.items():
            self.slider(face.body, key, title, .01)
        self.row(face.body, ("记录首帧表情", lambda: self.expression_key("a")),
                 ("记录尾帧表情", lambda: self.expression_key("b")))
        self.check(face.body, "expression_motion", "在选段内插值首尾表情")
        self.face_hint = label(face.body, "尚未记录首尾表情", size=8, fg=SUB)
        self.face_hint.pack(fill="x", pady=(0, 3))
        self.row(face.body, ("清除局部表情", self.reset_expression), ("扩展为动画", self.extend_dialog))
        eyes = ui.Disclosure(p, "眼动与视线")
        eyes.pack(fill="x")
        self.check(eyes.body, "eye_link", "眼动强度跟随表情强度")
        self.slider(eyes.body, "eye_strength", "眼动强度", .01)
        self.slider(eyes.body, "gaze_x", "视线向右 °", .1)
        self.slider(eyes.body, "gaze_y", "视线向下 °", .1)
        head = ui.Disclosure(p, "头部姿态偏移")
        head.pack(fill="x")
        self.slider(head.body, "head_yaw", "向右转头 °", .1)
        self.slider(head.body, "head_pitch", "向下低头 °", .1)
        self.slider(head.body, "head_roll", "顺时针侧倾 °", .1)
        line(p, 7)
        label(p, "中性表情校准", bold=True).pack(fill="x")
        label(p, textvariable=self.neutral_label, fg=SUB, size=8).pack(fill="x", pady=3)
        self.row(p, ("用当前帧", self.mark_neutral), ("取消校准", lambda: self.set_neutral(-1)))
        line(p)
        label(p, "拟合精修", bold=True).pack(fill="x")
        label(p, "视频按阶段和时间窗分别计步。", fg=SUB, size=8).pack(fill="x", pady=4)
        combo(p, self.vars["steps"], OPTIONS["steps"], self.changed).pack(fill="x", pady=4)
        self.check(p, "fast_video", "视频精修加速")
        ui.tooltip(self.checks["fast_video"], "需要同一镜头内至少两个连续有效帧，以及原始关键点观测。"
                   "保留完整表情基底，只计算约束所用顶点。关闭时使用常规精修。")
        self.fit_hint = label(p, size=8, fg=SUB, wraplength=ui.pixels(p, 224), justify="left")
        self.fit_hint.pack(fill="x", pady=(1, 4))
        self.row(p, ("精修表演", self.refine), ("退回初始解", self.revert))
        self.row(p, ("只精修本镜", self.refine_shot), ("逐帧质检", self.inspect_fit))
        ui.tooltip(self.buttons["只精修本镜"], "仅重新拟合播放头所在的完整镜头，优先使用保存的初始解。"
                   "无需重复跟踪，其他镜头保持原样。")
        ui.tooltip(self.buttons["逐帧质检"], "比较三维预测与原始二维关键点。查看误差峰值、缺帧与初始解对比。")
        self.buttons["曲线"] = button(p, "预览 OpenXR 曲线", self.curves, "accent")
        self.buttons["曲线"].pack(fill="x", pady=5)

        c = self.pages["镜头"].body
        label(c, "机位与构图", bold=True, size=10).pack(fill="x", pady=(4, 6))
        combo(c, self.vars["size"], wf.SIZES, self.changed).pack(fill="x", pady=(0, 5))
        for key, title in zip(CAMERA_KEYS, ("水平旋转 °", "俯仰 °", "倾斜 °", "缩放")):
            self.slider(c, key, title, .01 if key == "zoom" else .1)
        self.row(c, ("记为首帧", lambda: self.keyframe("a")), ("记为尾帧", lambda: self.keyframe("b")))
        self.check(c, "motion", "在选段内插值首尾机位")
        self.key_hint = label(c, "尚未保存首尾机位", size=8, fg=SUB)
        self.key_hint.pack(fill="x")
        line(c)
        label(c, "光照与显示", bold=True).pack(fill="x")
        self.slider(c, "light", "主光方位 °")
        self.slider(c, "opacity", "叠加不透明度", .01)
        self.slider(c, "line_width", "线框宽度", .1)
        self.check(c, "fast_preview", "快速预览，三维长边限制 960")
        line(c)
        label(c, "遮罩与法线", bold=True).pack(fill="x", pady=(0, 6))
        combo(c, self.vars["region"], wf.REGIONS, self.changed).pack(fill="x")
        self.slider(c, "dilate", "收缩 / 膨胀 · 像素")
        self.slider(c, "feather", "羽化 · 像素")
        self.check(c, "invert", "反选遮罩")
        self.check(c, "flip_y", "翻转法线 Y 轴")

        e = self.pages["输出"].body
        label(e, "导出内容", bold=True, size=10).pack(fill="x", pady=(4, 7))
        combo(e, self.export_format, wf.FORMATS, self.changed).pack(fill="x")
        self.export_note = label(e, fg=SUB, size=8, justify="left", wraplength=ui.pixels(e, 230))
        self.export_note.pack(fill="x", pady=7)
        label(e, "输出图层", fg=SUB).pack(fill="x", pady=(8, 4))
        self.output_view = combo(e, self.vars["view"], wf.VIEWS, self.layer_changed)
        self.output_view.pack(fill="x")
        label(e, "输出画幅", fg=SUB).pack(fill="x", pady=(10, 4))
        self.output_size = combo(e, self.vars["size"], wf.SIZES, self.changed)
        self.output_size.pack(fill="x")
        self.check(e, "audio", "视频带入选段原声")
        self.check(e, "supersample", "2 倍超采样导出，增加内存占用")
        button(e, "编辑 Live2D 参数映射", self.live2d_dialog, "accent").pack(fill="x", pady=4)
        self.export_abc_button = button(e, "导出 Alembic 选段 · ABC", self.export_alembic, "subtle")
        self.export_abc_button.pack(fill="x", pady=(0, 2))
        self.quality_button = button(e, "Mitsuba 精渲…", self.quality_dialog, "accent",
                                     hint="离线路径追踪，输出透明单帧、线性 EXR、透明序列或带声视频")
        self.quality_button.pack(fill="x", pady=(0, 4))
        line(e)
        self.out_label = label(e, output_label(self.cfg["output"]), fg=SUB, size=8,
                               wraplength=ui.pixels(e, 228), justify="left")
        self.out_label.pack(fill="x", pady=(0, 5))
        self.row(e, ("更改目录", self.choose_output), ("打开目录", self.show_output))
        label(e, "每次导出创建独立目录，保留已有作品。", fg=MUTED,
              size=8, wraplength=ui.pixels(e, 230), justify="left").pack(fill="x")
        self.explain_export()

    def export_problem(self, name):
        """Return an early warning and, when possible, an explicit recovery action."""
        single = name in wf.SINGLE_FRAME
        a, b = (self.frame, self.frame) if single else (self.first, self.last)
        stop = self.offset + len(self.take)
        if not self.offset <= a <= b < stop:
            what = "当前帧" if single else "选段"
            return f"{what}超出分析范围  {self.offset+1}–{stop}", "使用已分析范围", None
        if name.startswith("动画 GLB") and b - a + 1 > 4096:
            return "请缩短选段，每段最多 4096 帧", "", None
        images = "PNG" in name or name.endswith("MP4")
        view = self.vars["view"].get()
        if images and view == "原图":
            return "请先选择三维输出图层", "", None
        if self.media is None and (name == "对照视频 MP4" or images and view == "叠加"):
            return "请先重新关联原始素材", "", None
        if images or name in ("角色多视角", "三机位九宫格"):
            w, h = self.output_dimensions(self.vars["size"].get())
            if w*h > wf.MAX_RENDER_PIXELS:
                return "请降低输出分辨率", "", None
            if self.vars["supersample"].get() and 4*w*h > wf.MAX_RENDER_PIXELS:
                return "请关闭超采样或降低分辨率", "", None
        if single or name == wf.ALEMBIC or name.startswith(("动画 GLB", "Live2D")):
            original = self.vars["original"].get()
            take = self.original_take if original and self.original_take is not None else self.take
            gap = 0 if original else self.vars["gap"].get()
            bad = wf.quality.unresolved_frame(take, a-self.offset, b-self.offset, gap)
            if bad is not None:
                number = bad + self.offset + 1
                if not single:
                    return f"第 {number} 帧缺失，请补齐或调整范围", f"定位第 {number} 帧", number-1
                # Prefer forward on equal distance. Never silently move the frame or the trim.
                left, right = take.valid[:bad], take.valid[bad+1:]
                candidates = []
                if right.any():
                    candidates.append(bad + 1 + int(np.argmax(right)))
                if left.any():
                    candidates.append(bad - 1 - int(np.argmax(left[::-1])))
                if candidates:
                    nearest = min(candidates, key=lambda i: abs(i-bad)) + self.offset
                    return f"第 {number} 帧无有效人脸", f"转到有效帧 · 第 {nearest+1} 帧", nearest
                return "没有有效人脸，请重新分析", "", None
        return "", "", None

    def fix_export(self):
        if self.take is None or self.busy:
            return
        warning, action, target = self.export_problem(self.export_format.get())
        if target is not None:
            self.seek(target)
            self.status(warning if self.export_format.get() not in wf.SINGLE_FRAME else action)
        elif action:
            self.fit_analysis()

    def explain_export(self):
        name = self.export_format.get()
        note = "导出入点到出点的完整选段。"
        if name.startswith("静态网格"):
            note = "只导出当前有效帧的网格几何。"
        elif name.startswith("OpenXR"):
            note = "输出选段的具名表情系数与姿态。需要本地表情映射器。"
        elif name.startswith("Live2D"):
            note = "实验功能。将 OpenXR 与头姿转为 motion3.json，需在已有绑定的角色上检查参数 ID 和幅度。"
        elif name.startswith("动画 GLB"):
            note = "实验功能。包含表情与头姿，不烘焙输出机位。选段应连续有效，超过 300 帧时文件较大。"
        elif name == "三机位九宫格":
            note = "当前帧按 3 个机位和 3 档表情强度生成白模，保留独立图和拼图。"
        elif name == "角色多视角":
            note = "当前帧生成正面、左右 45° 及左右侧面白模。"
        elif name == "对照视频 MP4":
            note = "原素材在左，所选图层在右。保留所选帧的显示时间。"
        elif name.endswith("MP4"):
            note = "按表演时间戳编码，变帧率保留原始节奏。如需恒帧率，按 Ctrl+T 另存副本。"
        elif name.endswith("PNG"):
            note = "仅导出当前帧，透明 PNG 使用当前遮罩作为透明度。"
        images = "PNG" in name or name.endswith("MP4")
        needs_layer = images and self.vars["view"].get() == "原图"
        needs_source = self.media is None and (name == "对照视频 MP4" or images and self.vars["view"].get() == "叠加")
        if needs_layer:
            note += " 当前为原图，请先选择要输出的三维图层。"
        if needs_source:
            note += " 请先重新关联原始素材。"
        if (name.endswith("MP4") and self.take is not None and self.take.mode == "video"
                and self.vars["view"].get() in ("白模", "叠加") and self.last-self.first+1 >= 120
                and not self.vars["supersample"].get()):
            if self.cfg["low_memory"]:
                note += " 低内存模式逐帧渲染。"
            else:
                note += " 高清输出可按可用内存自动并行，最多 3 帧。"
        if self.vars["original"].get():
            note += " 当前正在查看原始解，将跳过编辑和目标角色。"
        self.export_note.config(text=note)
        warning = action = ""
        if self.take is not None:
            single = name in wf.SINGLE_FRAME
            span = self.last - self.first + 1
            warning, action, _ = self.export_problem(name)
            duration = self.seconds_at(self.last+1) - self.seconds_at(self.first)
            line1 = f"第 {self.frame+1} 帧" if single else f"{span} 帧  ·  {duration:.2f} 秒"
            if images or name in ("三机位九宫格", "角色多视角"):
                w, h = self.output_dimensions(self.vars["size"].get())
                if name == "对照视频 MP4":
                    w *= 2
                if name.endswith("MP4"):
                    w, h = w + w%2, h + h%2
                line1 += f"  ·  {w} × {h}"
            self.summary.set(warning or line1)
        else:
            self.summary.set("先计算三维表演或载入参数")
        self.summary_line.config(fg=WARN if warning else SUB)
        ui.enabled(self.buttons["导出"], self.take is not None and not warning and not self.busy)
        if action:
            self.fit_action.configure(text=action)
            if not self.fit_action.winfo_manager():
                self.fit_action.pack(before=self.buttons["导出"], fill="x", pady=(0, 4))
        else:
            self.fit_action.pack_forget()

    def fit_analysis(self):
        if self.busy or self.take is None:
            return
        self.pause()
        self.first, self.last = self.offset, self.offset + len(self.take) - 1
        self.frame = max(self.first, min(self.frame, self.last))
        self.timeline.fit()
        self.sync_timeline()
        self.changed()

    def change_tab(self):
        if self.tab.get() == "输出":
            self.export_action.pack(side="bottom", fill="x")
            if self.take and self.vars["view"].get() == "原图":
                self.layer("白模")
        else:
            self.export_action.pack_forget()
        for key, widget in self.pages.items():
            if key == self.tab.get():
                widget.pack(fill="both", expand=True)
            else:
                widget.pack_forget()

    def toggle_panels(self):
        self.stage_only = not self.stage_only
        for idx, panel, width in zip((0, 2), (self.left, self.right), self.panel_widths):
            if self.stage_only:
                panel.grid_remove()
            else:
                panel.grid()
            self.content.columnconfigure(idx, minsize=0 if self.stage_only else width)
        self.focus_btn.configure(text="还原布局" if self.stage_only else "专注")
        ui.selected(self.focus_btn, self.stage_only)
        self.canvas.focus_set()

    def slider(self, parent, key, text, step=1):
        slider = self.parameters[key] = ui.Parameter(parent, text, self.vars[key], RANGES[key], step,
                                                      CONTROLS[key], self.remember, self.changed, self.status)
        slider.pack(fill="x", pady=(3, 2))

    def _collect_inputs(self, parent):
        for child in parent.winfo_children():
            if isinstance(child, tk.Toplevel):
                continue
            if isinstance(child, (tk.Button, tk.Entry, tk.Listbox, ttk.Combobox, ttk.Checkbutton)):
                if child not in (self.stop_btn, self.restart_btn):
                    self.live_inputs.append(child)
            self._collect_inputs(child)

    def lock_inputs(self, busy):
        for widget in self.live_inputs:
            ui.enabled(widget, not busy)
        for parameter in self.parameters.values():
            parameter.set_active(not busy)
        if not busy:
            self.refresh()

    def refresh(self):
        """Enable actions only when they can run against this document."""
        if self.busy or self.closing:
            return
        has_take, has_media = self.take is not None, self.media is not None
        loaded = has_take or has_media or self.track is not None
        ui.enabled(self.quality_button, has_take)
        ui.enabled(self.export_abc_button, has_take)
        video = has_take and self.take.mode == "video"
        fmt = self.export_format.get()
        images = "PNG" in fmt or fmt.endswith("MP4")
        render = images or fmt in ("角色多视角", "三机位九宫格")
        old = self.vars["original"].get()
        animate_face = self.vars["expression_motion"].get() and self.first < self.last
        animate_camera = self.vars["motion"].get() and self.first < self.last
        for key, ok in {
            "保存工程": loaded, "清除选框": self.box is not None, "跟踪预览": has_media, "分析": has_media,
            "存为角色": has_take, "清除角色": self.card is not None, "用当前帧": has_take,
            "取消校准": self.vars["neutral"].get() >= 0, "退回初始解": self.original_take is not None,
            "只精修本镜": bool(video and self.can_refine),
            "逐帧质检": bool(has_take and self.take.meta.get("landmark_indices") is not None
                           and not self.take.meta.get("edited") and not self.take.meta.get("retargeted")),
            "精修表演": self.can_refine,
            "曲线": has_take,
            "扩展为动画": has_take and len(self.take) == 1 and self.take.valid[0],
            "记录首帧表情": not old and not animate_face, "记录尾帧表情": not old and not animate_face,
            "记为首帧": not animate_camera, "记为尾帧": not animate_camera,
        }.items():
            ui.enabled(self.buttons[key], ok)
        show_holds = bool(has_media and self.media.video and len(self.media) > 1)
        if show_holds and not self.hold_button.winfo_manager():
            self.hold_button.pack(side="right", fill="y", padx=(5, 0))
        elif not show_holds and self.hold_button.winfo_manager():
            self.hold_button.pack_forget()
        ui.enabled(self.hold_button, show_holds and self.first < self.last)
        ui.enabled(self.relink_btn, has_take or self.track is not None)
        photos = bool(self.media and not self.media.video and len(self.media.paths) > 1)
        if photos != self.photo_menu_visible:
            if photos:
                self.import_menu.insert_command(4, label="整理参考照片…", command=self.review_photos)
            else:
                self.import_menu.delete(4)
            self.photo_menu_visible = photos
        is_clip = has_media and self.media.video
        self.import_menu.entryconfigure(5 if photos else 4, state="normal" if is_clip else "disabled")
        applied = self.take.meta if self.take is not None else self.track.source if self.track is not None else {}
        if is_clip and (self.shot_cuts is not None or applied.get("cut_frames") is not None):
            if not self.cut_settings.winfo_manager():
                self.cut_settings.pack(fill="x", after=self.mode_picker, pady=(3, 0))
            if self.shot_cuts is None:
                title = "下次分析   ·   自动识别"
            else:
                count = shot_editor.count_in(self.shot_cuts, self.first, self.last+1)
                title = f"下次分析   ·   自定 {count+1} 镜"
            self.cut_settings.configure(text=title)
        else:
            self.cut_settings.pack_forget()
        self.import_menu.entryconfigure("end", state="normal" if self.repair_backup or self.photos_backup else "disabled",
                                        label="恢复上次整理前的快照…" if self.photos_backup else "恢复上次修正前的快照…")
        repair = self.buttons["修正本镜头"]
        if self.can_repair():
            if not repair.winfo_manager():
                repair.pack(side="right")
            ui.enabled(repair, True)
        else:
            repair.pack_forget()
            ui.enabled(repair, False)
        ui.enabled(self.mode_picker, has_media and not self.media.video)
        ui.enabled(self.intrinsics, has_media)
        layers = tuple(k for k in wf.VIEWS if has_take and (has_media or k != "叠加"))
        choices = (("原图",) if has_media else ()) + (
            layers if has_take else ("关键点",) if self.track is not None else ())
        for box, options in ((self.view_picker, choices), (self.output_view, layers)):
            if tuple(box["values"]) != options:
                box.configure(values=options)
        ui.enabled(self.view_picker, len(choices) > 1)
        ui.enabled(self.output_view, images and has_take)
        ui.enabled(self.output_size, render)
        ui.enabled(self.undo_btn, bool(self.history))
        ui.enabled(self.redo_btn, bool(self.future))
        ui.enabled(self.release_btn, self.engine is not None or self.curve_cache is not None)
        ui.enabled(self.compare_btn, has_take and has_media)
        ui.selected(self.compare_btn, self.comparing)
        for name, button_ in self.views.items():
            ui.enabled(button_, (has_media if name == "原图" else has_take and (name != "叠加" or has_media)))
            ui.selected(button_, self.vars["view"].get() == name)
        for key, condition in {
            "fast_video": self.can_fast_video,
            "fixed": has_media, "use_card": self.card is not None, "eye_link": self.vars["eyes"].get() and not old,
            "motion": bool(self.cam_a and self.cam_b and self.last > self.first),
            "expression_motion": bool(not old and self.face_a and self.face_b and self.last > self.first),
            "audio": fmt.endswith("MP4") and has_media and self.media.video,
            "supersample": render, "original": has_take,
        }.items():
            ui.enabled(self.checks[key], condition)
        for key in ("mirror", "pose", "translation", "eyes"):
            ui.enabled(self.checks[key], not old)
        for key in EXPRESSIONS:
            self.parameters[key].set_active(not old and not animate_face)
        for key in CAMERA_KEYS:
            self.parameters[key].set_active(not animate_camera)
        for key in EDIT_KEYS:
            if key in self.parameters:
                active = not old
                if key in ("smooth", "gap"):
                    active = active and video
                if key == "eye_strength":
                    active = active and self.vars["eyes"].get() and not self.vars["eye_link"].get()
                self.parameters[key].set_active(active)
        self.sync_readouts()
        for control in (*self.transport, self.jump, self.time_box, self.loop_btn):
            ui.enabled(control, self.total - (0 if self.media else self.offset) > 1)
        ui.enabled(self.issue_btn, bool(len(getattr(self, "issues", ()))))
        self.explain_export()
        self.document.set(("●   " if self.has_unsaved else "") + (
            display_name(self.snapshot_name or self.doc_path.parent, 25) if self.doc_path else
            self.source_title.get() if loaded else ""))
        device = self.cfg["device"]
        label_ = {"auto": "自动 · CPU", "cuda": "CUDA · 精确预测", "gpu": "CPU 定位 / WebGPU"}.get(wf.DEVICES[device], device)
        if self.quality == "review" and not self.vars["fixed"].get():
            label_ = {"auto": "CPU 复核", "cpu": "CPU 复核", "cuda": "CUDA 复核 / GMR",
                      "gpu": "CPU 复核 / GPU 实验", "tensor": "CUDA 复核 / Tensor Core",
                      "tensor_exact": "CUDA 复核 / 逐帧核验", "cuda_base": "CUDA 复核 / 基础 FP32"}[wf.DEVICES[device]]
        self.device_info.set(label_ + ("  /  低内存" if self.cfg["low_memory"] else ""))

    def release_models(self):
        self.pause()
        if self.busy or self.previewing:
            self.status("请等当前操作完成后再释放模型")
            return
        if self.body_open():
            self.status("身体摆姿窗口仍在使用模型，请先关闭该窗口", True)
            return
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.preview_job, self.preview_wanted = None, False
        def run(_p):
            if self.engine:
                self.engine.close()
            if self.media:
                self.media.clear_cache()
        def done(_):
            self.engine = self.curve_cache = self.edit_cache = None
            self.refresh()
            self.status("本应用的模型与计算缓存已释放，工程和当前画面已保留")
        self.submit("释放模型", run, done, cancellable=False)

    # Task scheduling and cancellation ----------------------------------------------------
    def status(self, text, error=False):
        self.notice.set(str(text).replace("\n", "  ·  "))
        self.status_widget.config(fg=RED if error else SUB)
        self.indicator.config(fg=RED if error else WARN if self.busy else ui.GOOD)

    def failure(self, exc):
        message = str(exc).strip() or type(exc).__name__
        self.status(message, True)
        messagebox.showerror("未能完成操作", message[:1800], parent=self.root)

    @property
    def quality(self):
        return self.project_quality or wf.QUALITIES[self.cfg["quality"]]

    def restore_quality(self, choice):
        """Project-specific locator selection never changes settings on disk."""
        requested = choice if choice in wf.QUALITIES.values() else None
        if (requested or wf.QUALITIES[self.cfg["quality"]]) != self.quality:
            if self.body_open():
                return False
            if self.engine is not None:
                self.engine.close()
                self.engine = None
        self.project_quality = requested
        return True

    def get_engine(self):
        if self.engine is None:
            c = self.cfg
            self.apply_cache()
            self.engine = self.api.Engine(c["model"], device=wf.DEVICES[c["device"]],
                                          quality=self.quality, threads=int(c["threads"]),
                                          low_memory=c["low_memory"], portable_crops=c["portable_crops"])
        return self.engine

    def submit(self, text, work, done, retry=None, *, cancellable=True, publishes=False, on_abort=None):
        if self.busy or self.closing:
            self.status("已有任务在运行，请等候或取消当前任务")
            return
        self.pause()
        if self.drag is not None:
            self.drag = None
            self.draw()
        self.busy = True
        self.cancellable = cancellable
        self.lock_inputs(True)
        ui.enabled(self.stop_btn, cancellable)
        ui.enabled(self.restart_btn, False)
        self.progress["value"] = 0
        self.status(text)
        self.progress_time = time.monotonic()
        self.task_message, self.last_update = text, self.progress_time
        self.retry_action = retry
        def finished(result, error):
            self.busy = False
            self.cancellable = False
            self.pending_save = None
            if error is not None and not cancellable:
                self.closing = False
            ui.enabled(self.stop_btn, False)
            self.lock_inputs(False)
            if error is None and cancellable and not publishes and self.worker.cancel.is_set():
                # A native model call can finish between the last progress callback and cancellation.
                for value in (result if isinstance(result, tuple) else (result,)):
                    if isinstance(value, wf.Media):
                        value.close()
                error = wf.Cancelled()
            if error is None:
                self.progress["value"] = 100
                self.retry_action = None
                self.status(f"{text}完成    ·    {time.monotonic() - self.progress_time:.1f} 秒")
                try:
                    done(result)
                except Exception as exc:
                    self.progress["value"] = 0
                    self.failure(exc)
                self.refresh()
            else:
                self.progress["value"] = 0
                if self.retry_action:
                    ui.enabled(self.restart_btn, True)
                if isinstance(error, wf.Cancelled) or self.worker.cancel.is_set():
                    self.status("已取消，保留上一次完成的结果")
                elif not self.closing:
                    self.failure(error)
                if on_abort is not None and not self.closing:
                    on_abort()
        self.worker.submit(work, finished)

    def inspect_media(self, work, done):
        """Finish reading modal preview frames before closing the decoder on exit."""
        if self.closing:
            return
        self.inspections += 1
        def finished(value, error):
            self.inspections -= 1
            if not self.closing:
                done(value, error)
        self.worker.submit(work, finished)

    def poll(self):
        pending_progress = None
        try:
            if self.updater is not None and self.updater.running and not self.closing:
                self.updater.poll()
            for _ in range(1000):
                try:
                    kind, event = self.worker.events.get_nowait()
                except queue.Empty:
                    break
                if kind == "progress":
                    pending_progress = event
                else:
                    pending_progress = None
                    callback, value, error = event
                    callback(value, error)
            if self.busy and not self.worker.cancel.is_set():
                now = time.monotonic()
                if pending_progress is not None:
                    n, total, text = pending_progress
                    self.progress["value"] = n * 100 / max(total, 1)
                    self.task_message = text if "/" in text else f"{text}   {n} / {total}"
                if pending_progress is not None or now - self.last_update > .5:
                    self.status(f"{self.task_message}   ·   {now - self.progress_time:.1f} 秒")
                    self.last_update = now
            if self.preview_wanted and not (self.previewing or self.busy or self.closing):
                self.preview()
        except Exception as exc:
            self.failure(exc)
        if self.closing and not self.busy and not self.previewing and not self.inspections:
            if self.media:
                self.media.close()
            if self.engine:
                self.engine.close()
            self.worker.close()
            self.root.destroy()
            return
        self.events_id = self.root.after(8 if self.playing or self.previewing else 32, self.poll)

    def cancel(self):
        if self.busy and self.cancellable:
            self.worker.cancel.set()
            self.status("正在停止，等待当前步骤退出…")
            ui.enabled(self.stop_btn, False)

    def retry(self):
        if self.retry_action and not self.busy:
            self.retry_action()

    def escape(self):
        self.pause()
        self.cancel()

    def close(self):
        if self.closing:
            return
        self.commit_field()
        pending = self.pending_save
        if pending is not None:
            if pending.confirming_exit:
                return
            pending.confirming_exit = True
            try:
                pending.exit_requested = messagebox.askyesno(
                    "关闭工作室", "正在保存工程。保存成功后退出吗？\n写入失败时会保留当前工作区。", parent=self.root)
            finally:
                pending.confirming_exit = False
            if pending.saved:
                if pending.exit_requested:
                    self.close()
                elif pending.resume:
                    pending.resume()
            return
        if self.busy and not messagebox.askyesno("关闭工作室", "取消当前任务并退出？" if self.cancellable
                                                  else "等待当前操作完成后退出？", parent=self.root):
            return
        if self.has_unsaved:
            if self.busy:
                if not messagebox.askyesno("关闭工作室", "当前任务尚未结束。放弃未保存的编辑并退出吗？",
                                          parent=self.root, default=messagebox.NO):
                    return
            elif not self.confirm_edits("关闭工作室"):
                return
        if self.body_open() and self.body_editor.close() is False:
            return
        self.closing = True
        self.pause()
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
            self.preview_job = None
        self.cancel()

    def _cancel_timers(self, event):
        # Also handle a parent Tk application destroying the window directly.
        if event.widget is self.root:
            if self.updater is not None:
                self.updater.cancel.set()
                self.updater = None
            self.retry_action = self.pending_save = None
            for timer in (self.preview_job, self.play_job, self.events_id):
                if timer is not None:
                    self.root.after_cancel(timer)

    # Inputs and processing -------------------------------------------------------------
    def current_name(self):
        return self.media.paths[0].stem if self.media else "GNM"

    def body_open(self):
        return self.body_editor is not None and self.body_editor.win.winfo_exists()

    def confirm_edits(self, title, resume=None):
        """Continue now only when no save is needed. Resume a switch on successful save."""
        if not self.has_unsaved:
            return True
        self.pause()
        choice = messagebox.askyesnocancel(
            title, "是否先保存当前工程的修改？",
            detail="选择「是」新建快照后继续，「否」放弃修改，「取消」留在当前工作区。",
            default=messagebox.CANCEL, parent=self.root)
        if choice:
            self.save_project(resume=resume, exit_after=resume is None)
            return False
        return choice is False

    def more_inputs(self):
        if self.busy:
            return
        try:
            self.import_menu.tk_popup(self.import_options.winfo_rootx(),
                                      self.import_options.winfo_rooty()+self.import_options.winfo_height())
        finally:
            self.import_menu.grab_release()

    def convert_dialog(self):
        if self.busy:
            return
        self.pause()
        pop = self.dialog("转为恒帧率副本")
        label(pop, "另存为恒帧率 MP4", size=12, bold=True).pack(fill="x")
        label(pop, "适用于手机录制的变帧率视频，以及无法正确读取帧数的素材。转换会重新编码画面，"
                   "保留原文件和可用音轨。", wraplength=ui.pixels(pop, 445), fg=SUB, justify="left").pack(fill="x", pady=7)
        path = tk.StringVar(pop, str(self.media.paths[0]) if self.media and self.media.video else "")
        rate = tk.StringVar(pop, "30")
        def browse():
            picked = filedialog.askopenfilename(parent=pop, title="选择源视频", filetypes=[("视频", MOVIES)])
            if picked:
                path.set(picked)
        row = tk.Frame(pop, bg=PANEL)
        row.pack(fill="x", pady=5)
        label(row, "源视频", fg=SUB, width=9).pack(side="left")
        entry(row, path, 38).pack(side="left", fill="x", expand=True, ipady=4, padx=5)
        button(row, "选择", browse).pack(side="left")
        row = tk.Frame(pop, bg=PANEL)
        row.pack(fill="x", pady=5)
        label(row, "目标帧率", fg=SUB, width=9).pack(side="left")
        entry(row, rate, 14).pack(side="left", ipady=4, padx=5)
        label(row, "1–240  ·  如 25 或 30000/1001", fg=SUB, size=8).pack(side="left")
        label(pop, "保存到  " + self.cfg["output"], wraplength=ui.pixels(pop,445),
              fg=SUB, justify="left", size=8).pack(fill="x", pady=8)
        def start():
            source, fps = path.get().strip(), rate.get().strip()
            if not source or not fps:
                messagebox.showerror("恒帧率转换", "请选择源视频并填写目标帧率", parent=pop)
                return
            pop.destroy()
            self.convert(source, fps)
        button(pop, "取消", pop.destroy, "subtle").pack(side="left")
        button(pop, "开始转换", start, "primary").pack(side="right")

    def convert(self, source, fps):
        output = self.cfg["output"]
        def done(path):
            self.last_output = self.last_export = path.parent
            self.status(f"已生成恒帧率副本   ·   {path}")
            if not self.closing and messagebox.askyesno(
                    "转换完成", f"已保存到 {path}\n\n现在导入这个副本吗？", parent=self.root):
                self.import_media(files=[path])
        self.submit("转换视频", lambda p: wf.convert_video(source, output, fps, p), done,
                    lambda: self.convert(source, fps), publishes=True)

    def import_float_video(self):
        self.import_media(float_rgb=True)

    def _move_clip_origin(self, first):
        """Keep selection, cursor and undo records attached to the same frames."""
        delta = first - self.offset
        if not delta:
            return
        self.offset = first
        self.first += delta
        self.last += delta
        self.frame += delta
        if self.shot_cuts is not None:
            self.shot_cuts = tuple(i + delta for i in self.shot_cuts)
        seen = set()
        for state in [self.undo_baseline, *self.history, *self.future]:
            if not state or id(state) in seen:
                continue
            seen.add(id(state))
            for key in ("first", "last", "box_frame"):
                if state.get(key) is not None:
                    state[key] += delta
            if state.get("shot_cuts") is not None:
                state["shot_cuts"] = tuple(i + delta for i in state["shot_cuts"])

    def import_media(self, relink=False, files=None, *, float_rgb=False):
        if self.busy or self.closing:
            return
        probe = self.take if self.take is not None else self.track
        if relink and probe is None:
            self.status("请先打开含有分析结果的工程", True)
            return
        if files is None and float_rgb:
            path = filedialog.askopenfilename(parent=self.root, title="选择视频 · 浮点 RGB 解码",
                                              filetypes=[("视频", MOVIES)])
            files = [path] if path else []
        if files is None:
            files = filedialog.askopenfilenames(parent=self.root, title="选择单段视频或一组照片",
                                                filetypes=[("照片与视频", PICTURES + " " + MOVIES),
                                                           ("照片", PICTURES), ("视频", MOVIES)])
        if not files:
            return
        if not relink and not self.confirm_edits(
                "切换素材", lambda: self.import_media(files=files, float_rgb=float_rgb)):
            return
        specification = None
        if relink:
            specification = (self.offline_reference[1] if self.offline_reference else
                             self.media.specification() if self.media else None)
            if specification is None:
                specification = probe.meta if self.take is not None else probe.source
        def read(progress):
            options = wf.input_options(specification) if relink else ({"float_rgb": True} if float_rgb else {})
            paths = wf.relink_paths(files, self.offline_reference) if relink else files
            return wf.Media(paths, progress=progress, **options)
        def done(media):
            if relink:
                try:
                    if self.offline_reference:
                        media.verify_specification(self.offline_reference[1])
                    elif self.media:
                        media.verify_specification(self.media.specification())
                    first = media.linked_frame(probe, self.offset)
                    for item in (self.take, self.original_take, self.track):
                        if item is not None:
                            media.verify_timing(item, first)
                except Exception:
                    media.close()
                    raise
                if first < 0 or media.total < first + len(probe) or media.size != (probe.width, probe.height):
                    media.close()
                    raise ValueError("素材尺寸或帧数与已有参数不匹配")
                if ((self.media and (media.video, media.total) != (self.media.video, self.media.total))
                        or (probe.mode != "manual" and media.video != (probe.mode == "video"))):
                    media.close()
                    raise ValueError("请选择相同类型、帧数与顺序的素材")
                if media.video and abs(media.fps - probe.fps) > .01:
                    media.close()
                    raise ValueError("视频帧率与已有参数不匹配")
                if self.media:
                    self.media.close()
                self._move_clip_origin(first)
                self.media = media
                media.low_memory(self.cfg["low_memory"])
                self.offline_reference = None
                if media.timing.pts is not None:
                    for item in (self.take, self.original_take, self.track):
                        if item is not None:
                            media.bind_timing(item, self.offset, analysis=False)
                self.box_frame = None
                self.edit_cache = self.curve_cache = None
                self.total, self.fps = len(media), media.fps
                self.track_key = None
                self.timeline.fit()
                self.touch()
                self.describe()
                self.request_preview()
            else:
                self.replace(media)
                if media.float_rgb:
                    self.status("浮点 RGB 视频已载入。对照原生 VIDEO 时请使用相同选段、设备和定位档。")
                elif getattr(media, "variable_timing", False):
                    self.status("已按视频时间戳建立索引。需要恒帧率副本时可按 Ctrl+T")
                elif media.video:
                    self.status("先设入点与出点，再跟踪预览。变帧率素材可按 Ctrl+T 转换")
                else:
                    self.status("可在原图拖动选脸，或直接点击「计算三维表演」")
        self.submit("读取素材", read, done)

    def import_take(self, path=None):
        if self.busy or self.closing:
            return
        path = path or filedialog.askopenfilename(parent=self.root, title="载入表演参数",
                                                 filetypes=[("GNM 参数", "*.npz")])
        if path and self.confirm_edits("载入表演参数", lambda: self.import_take(path)):
            self.submit("载入表演", lambda _p: self.api.load_take(path),
                        lambda take: self.replace(None, take, offset=wf.source_offset(take)))

    def review_photos(self, previous=None):
        if self.busy or self.closing:
            return
        if not self.media or self.media.video or len(self.media.paths) < 2:
            self.status("请先导入至少两张参考照片", True)
            return
        if self.vars["mode"].get() == "单人视频":
            self.status("请选择「同人多图」或「独立批图」后再整理照片", True)
            return
        from desktop.photo_review import PhotoReview, observations
        def run(progress):
            return observations(self.get_engine, self.take, self.track, len(self.media), self.offset, progress)
        self.submit("检查参考照片", run, lambda data: PhotoReview(self, data, self.apply_photos, previous),
                    lambda: self.review_photos(previous))

    def apply_photos(self, selected, save_first, previous):
        """Only release the current document after the complete new prediction is ready."""
        if self.busy or not selected or self.media is None:
            return
        if len(selected) > 200_000:
            self.status("参考照片超过 20 万张，请分批处理", True)
            return
        snapshot, old = self.project_state(), self.media
        mode = ADAPTERS[snapshot["mode"]]
        paths = [old.paths[i] for i in selected]
        neutral = self.offset+snapshot["neutral"] if snapshot["neutral"] >= 0 else None
        def run(progress):
            progress(0, 1, "检查参考照片")
            source = wf.Media(paths, progress=progress)
            try:
                source.low_memory(self.cfg["low_memory"])
                camera_text = snapshot["camera"] if selected[0] == 0 and old.size == source.size else ""
                camera = self.api.parse_camera(camera_text)
                backup = None
                if save_first:
                    progress(0, 1, "保存整理前的快照")
                    backup = self.write_project(snapshot, name=self.current_name()[:36]+"_整理前")
                token = self.tracking_token(0, len(source), None, mode, False, media=source)
                engine = self.get_engine()
                images = source[:]
                progress(0, len(source), "重新定位参考照片")
                track = engine.track(images, fps=source.fps, mode=mode, box=None, manual=False, progress=progress)
                track.source["studio_track"] = token
                source.bind_timing(track, 0)
                if not np.any(track.valid):
                    raise ValueError("保留的照片均未检测到人脸，原工作区未变。可点重试调整选择。")
                take = engine.predict(images, track, progress=progress, camera=camera)
                source.bind_timing(take, 0)
                if not np.any(take.valid):
                    raise ValueError("所选照片未得到有效的三维结果，原工作区未变")
                if (token != self.tracking_token(0, len(source), None, mode, False, media=source)
                        or source.photo_fingerprint(progress) != source.photo_order_hash):
                    raise ValueError("处理期间照片或定位模型已变化，请重试")
                return source, take, track, token, backup, camera_text
            except BaseException:
                source.close()
                raise
        def done(result):
            source, take, track, token, backup, camera_text = result
            position = selected.index(snapshot["frame"]) if snapshot["frame"] in selected else 0
            if not take.valid[position]:
                position = int(np.flatnonzero(take.valid)[0])
            index = selected.index(neutral) if neutral in selected else -1
            if index >= 0 and not take.valid[index]:
                index = -1
            snapshot.update(fixed=False, neutral=index, camera=camera_text, original=False, fast_video=False)
            if snapshot["view"] == "原图":
                snapshot["view"] = "白模"
            self.replace(source, take, track, locator=self.quality)
            self.fill_controls(snapshot)
            self.frame, self.track_key, self.photos_backup = position, token, backup
            self.touch()
            self.reset_history()
            self.describe()
            self.request_preview()
            result = f"已保留 {len(source)} 张  ·  {int(take.valid.sum())} 张有效"
            if neutral is not None and index < 0:
                result += "  ·  已取消中性校准"
            if backup:
                result += "  ·  已另存整理前快照"
            self.status(result)
        self.submit("重算参考照片", run, done, lambda: self.review_photos(previous))

    def template(self):
        if not self.busy and not self.closing and self.confirm_edits("创建模板头", self.template):
            self.submit("创建模板头", lambda _p: self.get_engine().template(),
                        lambda take: self.replace(None, take), self.template)

    def extend_dialog(self):
        if self.busy or self.take is None or len(self.take) != 1 or not self.take.valid[0]:
            self.status("请先载入模板或单帧角色参数", True)
            return
        self.pause()
        pop = self.dialog("扩展为动画")
        label(pop, "从单帧建立表演轨道", bold=True, size=12).pack(fill="x")
        label(pop, "将当前单帧扩展为独立动画，保留编辑与角色。新轨道不引用原始照片，"
                   "请先保存需要保留的旧工程。", fg=SUB, wraplength=ui.pixels(pop, 355),
              justify="left").pack(fill="x", pady=8)
        frames, fps = tk.StringVar(pop, "30"), tk.StringVar(pop, "30")
        for name, var in (("总帧数", frames), ("每秒帧数", fps)):
            row = tk.Frame(pop, bg=PANEL)
            row.pack(fill="x", pady=3)
            label(row, name, width=10, fg=SUB).pack(side="left")
            entry(row, var, 10).pack(side="left", fill="x", expand=True, ipady=4)
        def start():
            try:
                n, rate = int(frames.get()), float(fps.get())
                if not 2 <= n <= 4096 or not 1 <= rate <= 240:
                    raise ValueError
            except (ValueError, OverflowError):
                messagebox.showerror("扩展为动画", "请输入 2–4096 帧，帧率 1–240", parent=pop)
                return
            pop.destroy()
            state, source = self.controls(), self.take
            state.update(view="白模", mode="单人视频", fixed=False, neutral=-1, original=False)
            def done(result):
                self.replace(None, result)
                self.fill_controls(state)
                self.reset_history()
                self.touch()
                self.describe()
                self.request_preview()
                self.status("动画轨道已创建。记录首尾表情或镜头，勾选插值后播放及导出。")
            self.submit("创建动画轨道", lambda _p: self.api.repeat_template(source, n, rate), done)
        line(pop, 8)
        button(pop, "取消", pop.destroy, "subtle").pack(side="left")
        button(pop, "创建动画", start, "primary").pack(side="right")

    def body_pose(self):
        self.pause()
        if self.body_open():
            self.body_editor.win.deiconify()
            self.body_editor.win.lift()
            if self.body_editor.win.grab_current() is None:
                self.body_editor.stage.focus_set()
            return
        if self.busy or self.previewing:
            self.status("请等待当前任务或预览结束")
            return
        try:
            from desktop.body import open_body
            self.body_editor = open_body(self.root, self.get_engine())
            self.body_editor.win.bind("<Destroy>", self.body_closed, add="+")
            self.refresh()
        except Exception as exc:
            self.failure(exc)

    def body_closed(self, event):
        if self.body_editor is not None and event.widget is self.body_editor.win:
            self.body_editor = None

    def replace(self, media, take=None, track=None, *, offset=0, locator=None):
        applied = self.restore_quality(locator)
        if self.media and self.media is not media:
            self.media.close()
        self.media, self.take = media, take
        if media:
            media.low_memory(self.cfg["low_memory"])
        self.offline_reference = None
        self.original_take = self.track_key = self.doc_path = None
        self.snapshot_name = ""
        self.track = track
        self.edit_cache = self.curve_cache = None
        self.comparing = self.split_drag = False
        self.comparison_image = self.preview_error = None
        self.timeline.window = None
        self.box = self.cam_a = self.cam_b = self.current_image = self.display_rect = None
        self.box_frame = self.shown_frame = self.shown_view = self.drag_frame = None
        self.repair_backup = None
        self.photos_backup = None
        self.shot_cuts = None
        self.offset = offset
        self.first = self.frame = 0 if media else offset
        timeline = media or take or track
        self.total = self.first + len(timeline) if timeline else 1
        self.last = self.total - 1
        self.fps = timeline.fps if timeline else 30
        self.export_format.set(wf.FORMATS[0])
        self.fill_controls({**CONTROLS, "mode": "单人视频" if media and media.video or
                            take is not None and take.mode == "video" else "独立批图",
                            "use_card": not (take is not None and take.meta.get("template")),
                            "view": "白模" if take else "关键点" if track is not None and not media else "原图"})
        self.has_unsaved = False
        self.reset_history()
        self.describe()
        self._checkpoint()
        self.draw()
        self.request_preview()
        if not applied:
            self.status("身体摆姿仍在使用模型，本次沿用当前定位档。关闭摆姿窗口后可在设置中切换。", True)

    def pick_file(self, _event):
        index = self.files.curselection()
        if index and self.media and not self.media.video and self.frame != index[0]:
            self.seek(index[0])

    def describe(self):
        self.files.delete(0, "end")
        self.files.pack_forget()
        self.sort_photos.pack_forget()
        if self.media:
            self.source_title.set(display_name(self.media.paths[0], 21))
            w, h = self.media.size
            rate = f"  ·  {self.fps:.2f} fps" if self.media.video else f"  ·  {self.total} 张"
            if getattr(self.media, "variable_timing", False):
                rate = "  ·  变帧率  Ctrl+T"
            if getattr(self.media, "float_rgb", False):
                rate = "  ·  浮点 RGB" + ("  ·  变帧率" if self.media.variable_timing else "")
            self.info.set(f"{w} × {h}" + rate)
            for i, p in enumerate(self.media.paths):
                self.files.insert("end", f" {i + 1:02d}    {display_name(p, 21)}")
            if len(self.media.paths) > 1:
                self.files.configure(height=min(4, self.media.total))
                self.files.pack(before=self.source_actions, fill="x", ipady=3, pady=3)
                self.sort_photos.pack(before=self.source_actions, fill="x", pady=(0, 4))
        elif self.take is not None:
            self.source_title.set("角色动画" if self.take.meta.get("generated_timeline") else
                                  "模板头" if self.take.meta.get("template") else "本地表演参数")
            self.info.set(f"{self.take.width} × {self.take.height}  ·  {len(self.take)} 帧")
        elif self.track is not None:
            self.source_title.set("跟踪数据  ·  需重新关联素材")
            self.info.set(f"{self.track.width} × {self.track.height}  ·  {len(self.track)} 帧")
        else:
            self.source_title.set("尚未导入")
            self.info.set("照片  /  视频  /  参数")
        self.card_label.set(self.card_name or "未指定目标角色")
        current = self.take if self.take is not None else self.track
        if current is not self.quality_source:
            self.quality_source = current
            self.can_refine, self.can_fast_video = refinement_modes(self.take)
            self.noise = ui.landmark_noise(current) if current is not None else None
            self.uncertain = self.noise > .015 if self.noise is not None else None
            self.fills = getattr(current, "interpolated", None)
        if not self.can_fast_video:
            self.vars["fast_video"].set(False)
        self.fit_hint.config(text=("JAX CPU · 加速时只计算约束顶点，保留完整表情基底。"
                                   "结果与常规精修有细微数值差异。" if self.can_fast_video else
                                   "加速需要同镜头连续两帧有效定位。"))
        ui.enabled(self.analysis_button, current is not None)
        if current is not None:
            self.noise_label.pack(fill="x", before=self.analysis_separator, pady=(1, 0))
            valid = current.valid
            self.paint_quality(current)
            self.issues = np.flatnonzero(~valid | self.uncertain) + self.offset
            kind = "精修" if self.original_take else "三维" if self.take is not None else "跟踪"
            shots = f" · {len(self.timeline.cuts)+1} 镜" if current.mode == "video" else ""
            meta = current.meta if self.take is not None else current.source
            reviewed = " · 复核" if isinstance(meta.get("glr_review"), dict) else ""
            self.report_label.set(f"{kind}   {int(np.sum(valid))}/{len(valid)} 帧有效{shots}{reviewed}")
        else:
            self.noise_label.pack_forget()
            self.issues = np.array([], np.int64)
            self.timeline.validity()
            self.report_label.set("未分析")
        self.issue_btn.configure(text=f"待查 {len(self.issues)}" if len(self.issues) else "待查 0" if current else "未分析",
                                 fg=WARN if len(self.issues) else MUTED)
        self.hints()
        self.sync_timeline()
        self.refresh()

    @staticmethod
    def _tensor_summary(info):
        mode = "逐帧核验" if info.get("exact") else "抽帧核验"
        line = (f"三维计算  Tensor Core {info.get('tensor_frames', 0)} 帧 · "
                f"FP32 {info.get('fp32_frames', 0)} 帧 · {mode} {info.get('checks', 0)} 帧")
        if info.get("fallback_reason"):
            line += "\n已回退 CUDA FP32  " + str(info["fallback_reason"])[:88]
        elif info.get("exact"):
            line += f"\n原始数值有差异 {info.get('different_checks', 0)} 帧，保留精确结果"
        return line

    def analysis_info(self):
        if self.take is None and self.track is None:
            return
        self.pause()
        pop = self.dialog("分析信息")
        pop.resizable(True, True)
        label(pop, "当前分析", bold=True, size=13).pack(fill="x")
        label(pop, self.report_label.get(), fg=ACCENT).pack(fill="x", pady=(4, 10))
        foot = tk.Frame(pop, bg=PANEL)
        foot.pack(fill="x", side="bottom", pady=(12, 0))
        button(foot, "关闭", pop.destroy, "accent").pack(side="right")
        label(foot, "按 Esc 关闭   ·   选中文本后可复制", fg=SUB, size=8).pack(side="left")
        region = tk.Frame(pop, bg=BG)
        region.pack(fill="both", expand=True)
        lines = self.analysis_summary()
        meta = self.take.meta if self.take is not None else self.track.source
        tc = meta.get("tensor_core")
        history = meta.get("shot_repairs")
        if not tc and isinstance(history, list) and history and isinstance(history[-1], dict):
            tc = history[-1].get("tensor_core")
        if isinstance(tc, dict) and tc.get("checks"):
            maxima, limits = tc.get("checked_max_abs"), tc.get("tolerances")
            if isinstance(maxima, dict) and isinstance(limits, dict):
                lines += "\n\n对照帧最大绝对差    /    回退阈值"
                for key, name in (("identity.coefficients", "头型系数"), ("expression.coefficients", "表情系数"),
                                  ("rotations.rotmats", "旋转矩阵"), ("translation.camera", "相机平移")):
                    x, limit = maxima.get(key), limits.get(key)
                    if isinstance(x, (float, int)) and isinstance(limit, (float, int)):
                        lines += f"\n{name}      {x:.5g}    /    {limit:.5g}"
                lines += ("\n\n逐帧核验保留 CUDA FP32 输出。" if tc.get("exact") else
                          "\n\n仅统计已核验的输入。未抽中的帧仍可能存在误差。")
        height = max(5, min(16, lines.count("\n")+2, int((pop.winfo_screenheight()-240)/ui.pixels(pop, 24))))
        view = tk.Text(region, width=59, height=height, padx=12, pady=10, bd=0, wrap="word",
                       relief="flat", bg=BG, fg=TEXT, selectbackground=ui.DEEP, selectforeground=TEXT,
                       font=(ui.FONT, 9), spacing3=4, highlightthickness=0)
        scroll = ttk.Scrollbar(region, command=view.yview)
        scroll.pack(side="right", fill="y")
        view.configure(yscrollcommand=scroll.set)
        view.pack(fill="both", expand=True)
        view.insert("end", lines)
        view.configure(state="disabled")

    def analysis_summary(self):
        result = self.take if self.take is not None else self.track
        if result is None:
            return "导入素材后可先跟踪检查目标，或直接点计算三维表演。"
        meta = result.meta if self.take is not None else result.source
        lines = [f"分析范围  {self.offset+1}–{self.offset+len(result)} 帧"]
        if result.mode == "video":
            mode = "自定切点" if meta.get("cut_frames") is not None else "自动识别"
            lines.append(f"当前镜头  {mode}  ·  {len(self.timeline.cuts)+1} 镜")
            holds = meta.get("hold_analysis")
            if isinstance(holds, dict) and all(type(holds.get(k)) is int for k in ("frames", "analyzed", "reused")):
                lines.append(f"初始定格优化  分析 {holds['analyzed']} / {holds['frames']} 帧，复用 {holds['reused']} 帧")
            if self.media:
                lines.append("Ctrl+B 设置下次分析的镜头边界")
        for key, name in (("tracking", "定位"), ("prediction", "三维预测")):
            if meta.get(key):
                lines.append(f"{name}  {meta[key]}")
        if type(meta.get("cuda_fused_graph")) is bool:
            lines.append("CUDA 计算图  " + ("融合优化" if meta["cuda_fused_graph"] else "标准"))
        tc = meta.get("tensor_core")
        if isinstance(tc, dict):
            lines.append(self._tensor_summary(tc))
        if meta.get("portable_crops") is True:
            lines.append("跨平台裁剪  自动跟踪框按 1/32 像素对齐")
        review = meta.get("glr_review")
        if isinstance(review, dict):
            lines.append(f"大模型复核  {review.get('backend', '')}")
            lines.append(f"采用 {review.get('accepted', 0)} 帧，保留初始定位 {review.get('fallback', 0)} 帧")
        repairs = meta.get("shot_repairs")
        if isinstance(repairs, list) and repairs and isinstance(repairs[-1], dict):
            last = repairs[-1]
            if all(type(last.get(k)) is int for k in ("first", "last")):
                a, b = (self.offset+1+last[k] for k in ("first", "last"))
                anchor = last.get("anchor")
                point = f"框选帧 {self.offset+1+anchor}" if type(anchor) is int else "框选帧在选段外"
                lines.append(f"最近修正  第 {a}–{b} 帧，{point}")
                lines.append(f"镜头定位  {last.get('tracking', '')}  ·  {last.get('prediction', '')}")
                if isinstance(last.get("tensor_core"), dict):
                    lines.append(self._tensor_summary(last["tensor_core"]))
                detail = last.get("glr_review")
                if isinstance(detail, dict):
                    lines.append(f"本镜头复核  采用 {detail.get('accepted', 0)} 帧，保留 {detail.get('fallback', 0)} 帧")
        if "camera_source" in meta:
            lines.append("相机内参  " + ("手动指定" if meta.get("camera_calibrated") else "自动估计"))
        if "refinement" in meta and isinstance(meta["refinement"], dict):
            detail = meta["refinement"]
            mode = "视频精修加速" if detail.get("fast_video") else "常规精修"
            if detail.get("per_shot"):
                mode = "按镜头精修"
            lines.append(f"{mode}  {detail.get('executed_steps', 0)} 步")
            unchanged = detail.get("unchanged_frames", [])
            if isinstance(unchanged, list):
                lines.append(f"已更新 {len(result)-len(unchanged)} 帧，保留 {len(unchanged)} 帧")
        return "\n".join(lines)

    def paint_quality(self, timeline):
        self.timeline.validity(timeline.valid, self.offset,
                               shots=timeline.shots if timeline.mode == "video" else None,
                               uncertain=self.uncertain, interpolated=self.fills)

    def edit_shots(self):
        if self.busy or self.closing:
            return
        if self.media is None or not self.media.video:
            self.status("请先导入或重新关联一段视频", True)
            return
        self.pause()
        source = self.media
        def commit(value):
            if self.busy or self.closing or self.media is not source or value == self.shot_cuts:
                return
            self.remember()
            self.shot_cuts = shot_editor.validate_cuts(value, len(source))
            self.changed(record=False)
            label = ("自动识别" if value is None else
                     f"自定 {shot_editor.count_in(value, self.first, self.last+1)+1} 镜")
            self.status(f"已设置{label}   ·   重新跟踪或分析后生效，当前结果未变")
        shot_editor.ShotEditor(self, commit)

    def tracking_token(self, start, stop, box, mode, fixed, *, media=None):
        """Use source file revisions and model fingerprints, never the output camera."""
        revision = hashlib.sha256()
        source = self.media if media is None else media
        # The full check runs on the worker before reuse or publication.
        source.verify_video_file(deep=False)
        if source.video:
            revision.update(source.video_content_hash.encode("ascii"))
        for path in source.paths:
            st = path.stat()
            revision.update(repr((str(path), st.st_mtime_ns, st.st_size, st.st_ino)).encode("utf8"))
        device = wf.DEVICES[self.cfg["device"]]
        backend = "自动"
        if fixed:
            model_key = "manual"
        elif self.quality == "review":
            model_key = tuple(self.api.fingerprint(self.cfg["model"], key) for key in ("small", "large"))
            backend = "review-cuda" if device in ("cuda", "tensor", "tensor_exact", "cuda_base") else "review-cpu"
        else:
            model_key = self.api.fingerprint(self.cfg["model"], "small" if self.quality == "fast" else "large")
        revision.update(repr((start, stop, box, mode, backend, model_key)).encode("utf8"))
        # Retain 1.7 cache keys when disabled. A manual box bypasses GLR.
        if not fixed and self.cfg["portable_crops"]:
            revision.update(b"portable-crops-1/32-v1")
        if getattr(source, "float_rgb", False) or getattr(source, "crop", None):
            revision.update(repr(("video_rgb", source.float_rgb, source.crop)).encode("ascii"))
        if mode == "video" and self.shot_cuts is not None:
            revision.update(b"shot_cuts")
            revision.update(np.asarray(shot_editor.for_range(self.shot_cuts, start, stop), dtype="<i8"))
        return revision.hexdigest()

    def analyze(self, tracking=False, *, holds=False):
        if self.busy:
            return
        if self.media is None:
            self.status("请先导入照片或视频", True)
            return
        fixed = self.vars["fixed"].get()
        if fixed and self.box is None:
            self.status("请先切换原图，拖动选出一个固定框", True)
            self.layer("原图")
            return
        start, stop = self.first, self.last + 1
        if stop-start > 200_000:
            self.status("选段超过工程单条轨道的 20 万帧上限，请按镜头分段分析", True)
            return
        if stop-start > 3000:
            estimate = (stop-start) * (8777 if tracking else 20200) / 2**20
            if not messagebox.askyesno("长片分析", f"选段共 {stop-start} 帧，跟踪与参数数组预计约 {estimate:.0f} MiB。"
                                       "模型、解码和编辑还需额外内存，建议先按镜头分段处理。继续吗？",
                                       parent=self.root):
                return
        mode = ADAPTERS[self.vars["mode"].get()]
        if self.media.video and mode != "video":
            self.status("视频请使用「单人视频」模式", True)
            return
        if mode == "video" and not self.media.video:
            self.status("照片请选择「同人多图」或「独立批图」", True)
            return
        if holds and (tracking or mode != "video" or stop-start < 2):
            self.status("定格优化需要选中至少两帧视频", True)
            return
        images = self.media[start:stop]
        box = self.box
        cuts = shot_editor.for_range(self.shot_cuts, start, stop) if mode == "video" else None
        try:
            key = self.tracking_token(start, stop, box, mode, fixed)
            camera = None if tracking else self.api.parse_camera(self.vars["camera"].get())
        except (ValueError, OSError) as err:
            self.failure(err)
            return
        # A held run has one identity observation, irrespective of its duration.
        # Never reuse this sparse analysis as a normal per-frame track.
        cache_key = hashlib.sha256(("held-v1:" + key).encode("ascii")).hexdigest() if holds else key
        reused = self.track if cache_key == self.track_key else None
        if tracking and reused is not None:
            media = self.media
            def can_reuse(progress):
                media.verify_video_file(progress=progress)
                return (media.photo_fingerprint(progress) == media.photo_order_hash
                        and self.tracking_token(start, stop, box, mode, fixed) == key)
            def checked(match):
                if self.closing or self.media is not media or self.track is not reused:
                    return
                if not match:
                    self.track_key = None
                    self.analyze(True)
                    return
                self.layer("关键点")
                self.status("已复用当前跟踪结果，三维分析与编辑已保留")
            self.submit("核对跟踪素材", can_reuse, checked, lambda: self.analyze(True))
            return
        if holds:
            message = ("适用于定格、逐帧动画和重复升帧的视频。\n\n"
                       "同一镜头内，连续且像素完全相同的画面只计算一次。保留全部帧、原始时间和手工切点。\n"
                       "跟踪和头型可能与常规分析不同。没有重复帧时会多一次扫描。")
            if self.take is not None and self.has_unsaved:
                message += "\n\n将替换当前未保存的三维结果，建议先另存工程。"
            if not messagebox.askokcancel("定格优化", message+"\n\n开始重新分析吗？", parent=self.root):
                return
        elif self.take is not None and self.has_unsaved and not messagebox.askyesno(
                "重新分析", "这次分析会替换现有三维结果。是否继续？", parent=self.root):
            return
        def run(progress):
            engine = self.get_engine()
            track = reused
            self.media.verify_video_file(progress=progress)
            photos = self.media.photo_fingerprint(progress)
            if photos != self.media.photo_order_hash:
                self.media.clear_cache()
                track = None
            predicted = None
            if track is None or holds:
                args = dict(fps=self.fps, box=box, mode=mode, manual=fixed, progress=progress)
                if cuts is not None:
                    args["cuts"] = cuts
                if holds:
                    from desktop import hold_analysis
                    track, predicted = hold_analysis.analyze(engine, images, camera=camera, cached=track, **args)
                elif (not tracking and mode == "video" and getattr(engine, "device", None) in ("cuda", "gpu", "tensor", "tensor_exact", "cuda_base")
                        and not engine.low_memory):
                    track, predicted = engine.analyze(images, camera=camera, **args)
                else:
                    track = engine.track(images, **args)
                track.source["studio_track"] = cache_key
                self.media.bind_timing(track, start)
            if tracking or not np.any(track.valid):
                predicted = None
            else:
                if predicted is None:
                    progress(0, len(images), "开始三维预测")
                    predicted = engine.predict(images, track, progress=progress, camera=camera)
                self.media.bind_timing(predicted, start)
            self.media.verify_video_file(progress=progress)
            if (self.tracking_token(start, stop, box, mode, fixed) != key
                    or self.media.photo_fingerprint(progress) != photos):
                self.media.clear_cache()
                raise ValueError("分析期间素材或定位模型已变化，请重新分析")
            return track, predicted, photos
        def done(result):
            found, predicted, photos = result
            if (self.take is not None or self.track is not None) and not np.any(
                    (predicted if predicted is not None else found).valid):
                self.status("本次未找到有效人脸，已保留此前的分析。请核对选段或重新框选。", True)
                return
            self.track, self.take = found, predicted
            self.media.photo_order_hash = photos
            self.box_frame = None
            self.track_key, self.offset = cache_key, start
            self.original_take = None
            self.vars["neutral"].set(-1)
            self.vars["original"].set(False)
            self.touch()
            self.frame = start
            self.edit_cache = self.curve_cache = None
            self.describe()
            self.layer("白模" if self.take is not None else "关键点")
            self.reset_history()
            self.refresh()
            if not np.any(self.track.valid):
                self.status("未找到有效人脸，请切换原图并手动框选", True)
            elif (self.take and isinstance(self.take.meta.get("tensor_core"), dict)
                  and self.take.meta["tensor_core"].get("fallback_reason")):
                self.status("Tensor Core 已回退到 CUDA FP32，详细原因见分析信息", True)
            elif holds:
                summary = self.track.source["hold_analysis"]
                label = "定格优化 · 复用跟踪" if summary["reused_track"] else "定格优化"
                self.status(f"{label}  ·  分析 {summary['analyzed']} 帧  ·  复用 {summary['reused']} 帧"
                            f"  ·  时间轴保留 {summary['frames']} 帧")
            elif isinstance(self.track.source.get("glr_review"), dict):
                report = self.track.source["glr_review"]
                self.status(f"{'复用' if found is reused else ''}大模型复核  ·  采用 {report.get('accepted', 0)} 帧"
                            f"  ·  保留初始定位 {report.get('fallback', 0)} 帧  ·  {report.get('backend', '')}")
            elif self.engine and getattr(self.engine, "logs", []):
                method = self.take.meta.get("prediction", "") if self.take else self.track.source.get("tracking", "")
                self.status(f"{'复用跟踪' if found is reused else '分析完成'}  ·  {method}  ·  {self.engine.logs[-1]}")
        title = "定格优化" if holds else "跟踪定位" if tracking else "三维分析"
        self.submit(title, run, done, lambda: self.analyze(tracking, holds=holds))

    def can_repair(self):
        return bool(self.media and self.media.video and self.take is not None and self.take.mode == "video"
                    and not any(self.take.meta.get(k) for k in ("edited", "retargeted", "generated_timeline")))

    def restore_repair(self):
        backup = self.photos_backup or self.repair_backup
        if backup and backup.is_file():
            self.open_project(backup)
        else:
            self.status("未找到上次快照，请从工程目录中打开已有快照", True)

    def repair_shot(self):
        """Confirm the exact shot and anchor before starting any model work."""
        if self.busy or self.closing:
            return
        self.pause()
        if not self.can_repair():
            self.status("请先打开已关联原视频的三维分析工程。已烘焙编辑的参数不能单独修正镜头。", True)
            return
        take, original, media = self.take, self.original_take, self.media
        frame, offset, box = self.frame, self.offset, self.box
        index = frame - offset
        if not 0 <= index < len(take):
            self.status(f"请先在已分析的第 {offset+1}–{offset+len(take)} 帧内选择清晰画面", True)
            return
        if self.vars["view"].get() != "原图":
            self.layer("原图")
            self.status("已回到原图。在本镜头的清晰帧框选目标，再按 Ctrl+R 或点「修正本镜头」")
            return
        if self.shown_view != "原图" or self.shown_frame != frame:
            self.status("请等当前帧的原图显示后再框选目标")
            return
        if box is None or self.box_frame != frame:
            self.status("请在当前帧重新拖框选中目标人脸，其他帧的选框不会用于局部修正", True)
            return
        if not (len(box) == 4 and 0 <= box[0] <= box[2]-8 <= take.width-8
                and 0 <= box[1] <= box[3]-8 <= take.height-8):
            self.status("选框需要在画面内且宽高至少 8 像素，请重新框选", True)
            return
        def verify_source(progress=None):
            media.verify_video_file(deep=progress is not None, progress=progress)
            media.verify_repair_source(take, offset)
            if original is not None:
                media.verify_repair_source(original, offset)
        try:
            start, stop = self.api.shot_bounds(take, index)
            verify_source()
        except (OSError, ValueError) as error:
            self.failure(error)
            return
        prompt = self.dialog("修正本镜头")
        width = ui.pixels(prompt, 404)
        interval = f"第 {offset+start+1}–{offset+stop} 帧"
        label(prompt, f"{interval}    ·    共 {stop-start} 帧", size=13, bold=True).pack(fill="x")
        label(prompt, f"从第 {frame+1} 帧的新选框向前、向后重新跟踪。\n"
                      "只重算当前完整镜头，不受入点和出点限制。\n保留其他镜头、目标角色和编辑参数。",
              wraplength=width, justify="left", fg=SUB).pack(fill="x", pady=(8, 4))
        locator = next(k for k, v in wf.QUALITIES.items() if v == self.quality)
        label(prompt, f"定位   {locator}      设备   {self.cfg['device']}",
              fg=ACCENT, wraplength=width, justify="left").pack(fill="x", pady=3)
        detail = "沿用原分析相机，使用 GLR 重新定位。\n完成后会清除选框并关闭固定框模式。"
        try:
            repair_input = shot_fit.for_repair(take, start, stop)
        except (TypeError, ValueError) as error:
            prompt.destroy()
            self.status(str(error), True)
            return
        fit = repair_input.meta.get("refinement")
        if isinstance(fit, dict):
            detail += f"\n本镜头会沿用 {fit.get('steps', '原')} 步预设重新精修。"
            if original is None:
                detail += "\n工程未保留初始解，修正后仍无法退回初始解。"
        label(prompt, detail, fg=SUB, wraplength=width, justify="left", size=8).pack(fill="x", pady=3)
        line(prompt, 8)
        backup = tk.BooleanVar(prompt, True)
        ttk.Checkbutton(prompt, text="修正前另存工程快照（推荐）", variable=backup).pack(fill="x")
        label(prompt, "修正后会清空撤销记录。如已备份，可从\n「导入素材」右侧菜单恢复修正前的快照。",
              wraplength=width, justify="left", fg=WARN, size=8).pack(fill="x", pady=(4, 10))
        def start_job():
            save_first = backup.get()
            prompt.destroy()
            if (self.take is not take or self.media is not media or self.frame != frame or
                    self.box != box or self.box_frame != frame):
                self.status("素材、当前帧或选框已改变，请重新确认镜头", True)
                return
            snapshot = self.project_state()
            def run(progress):
                verify_source(progress)
                progress(0, 1, "准备修正本镜头")
                saved = None
                if save_first:
                    progress(0, 1, "正在保存修正前的快照")
                    saved = self.write_project(snapshot, name=self.current_name()[:36]+"_修正前")
                    progress(0, 1, "已另存修正前快照")
                updated, prior = self.get_engine().repair_shot(
                    media[offset:offset+len(take)], repair_input, index, box, original=original, progress=progress)
                shot_fit.keep_presets(updated, take)
                media.verify_video_file(progress=progress)
                if (prior is None) != (original is None):
                    raise ValueError("修正前后的初始解不匹配，已保留旧工程")
                for result in (updated, prior):
                    if result is None:
                        continue
                    if (not np.array_equal(result.times, take.times) or
                            not np.array_equal(result.shots, take.shots)):
                        raise ValueError("修正结果改变了时间线或切镜边界，已保留旧工程")
                    result.meta["source_sample_sha256"] = media.video_hash
                    result.meta["source_content_sha256"] = media.video_content_hash
                return updated, prior, saved
            def done(result):
                self.take, self.original_take, self.repair_backup = result
                self.track = self.track_key = self.box = self.box_frame = None
                self.edit_cache = self.curve_cache = None
                self.vars["fixed"].set(False)
                self.frame = frame
                neutral = self.vars["neutral"].get()
                cleared = neutral >= 0 and not self.take.valid[neutral]
                if cleared:
                    self.vars["neutral"].set(-1)
                self.touch()
                self.layer("叠加")
                self.reset_history()
                self.describe()
                valid = int(self.take.valid[start:stop].sum())
                status = f"已修正{interval}  ·  {valid}/{stop-start} 帧有效"
                if cleared:
                    status += "  ·  原中性帧失效，已取消校准"
                if self.repair_backup:
                    status += "  ·  已另存修正前快照"
                self.status(status, cleared)
            self.submit("修正本镜头", run, done, self.repair_shot)
        button(prompt, "开始修正", start_job, "primary").pack(side="right")
        button(prompt, "取消", prompt.destroy, "subtle").pack(side="right", padx=8)

    def inspect_fit(self):
        if self.busy or self.take is None:
            return
        from desktop import fit_review
        take, original, offset = self.take, self.original_take, self.offset
        def run(progress):
            return fit_review.measure(self.get_engine(), take, original, offset, progress)
        self.submit("逐帧质检", run, lambda data: fit_review.show(self, data), self.inspect_fit)

    def refine_shot(self):
        if self.busy or self.take is None or not self.can_refine:
            return
        take, original = self.take, self.original_take
        index = self.frame-self.offset
        if not 0 <= index < len(take):
            self.status("请将播放头移到已分析的镜头内", True)
            return
        steps = self.vars["steps"].get()
        fast = self.can_fast_video and self.vars["fast_video"].get()
        def run(progress):
            return shot_fit.run(self.get_engine(), take, original, index, steps, fast, progress)
        def done(payload):
            current, (first, stop, count) = payload
            if self.original_take is None:
                self.original_take = take
            self.take = current
            self.edit_cache = self.curve_cache = None
            self.vars["original"].set(False)
            self.touch()
            self.describe()
            detail = current.meta["refinement"]
            self.status(f"只精修第 {first+self.offset+1}–{stop+self.offset} 帧   ·   更新 {count} 帧"
                        f"   ·   本次 {detail['last_executed_steps']} 步，其他镜头已保留")
            self.request_preview()
        self.submit("只精修本镜", run, done, self.refine_shot)

    def refine(self):
        if self.take is None:
            self.status("请先计算三维表演", True)
            return
        steps = self.vars["steps"].get()
        take = self.take
        accelerated = self.can_fast_video and self.vars["fast_video"].get()
        def run(progress):
            engine = self.get_engine()
            if accelerated:
                return engine.refine(take, steps=steps, progress=progress, fast_video=True)
            return engine.refine(take, steps=steps, progress=progress)
        def done(result):
            if self.original_take is None:
                self.original_take = self.take
            self.take = result
            self.edit_cache = self.curve_cache = None
            self.vars["original"].set(False)
            self.touch()
            self.describe()
            detail = self.take.meta.get("refinement", {})
            if detail:
                unchanged = len(detail.get("unchanged_frames", ()))
                mode = "视频精修加速" if detail.get("fast_video") else "常规精修"
                self.status(f"{mode} {detail['backend']}  ·  执行 {detail['executed_steps']} 步  ·  "
                            f"{len(self.take)-unchanged}/{len(self.take)} 帧已更新")
            self.request_preview()
        self.submit("视频精修加速" if accelerated else "精修", run, done, self.refine)

    def revert(self):
        if self.busy or self.original_take is None:
            self.status("没有可恢复的初始解")
            return
        self.take, self.original_take = self.original_take, None
        self.edit_cache = self.curve_cache = None
        self.touch()
        self.describe()
        self.request_preview()

    def load_card(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(parent=self.root, title="选择角色参数",
                                         filetypes=[("GNM 参数", "*.npz")])
        if not path:
            return
        def done(card):
            valid = np.flatnonzero(card.valid)
            if not len(valid):
                raise ValueError("角色卡没有有效帧")
            self.card = card.slice(int(valid[0]), int(valid[0]) + 1)
            self.card_name = display_name(path, 21)
            self.vars["use_card"].set(True)
            self.vars["original"].set(False)
            self.edit_cache = self.curve_cache = None
            self.describe()
            self.changed()
        self.submit("载入目标角色", lambda _p: self.api.load_take(path), done)

    def save_card(self):
        if self.busy:
            return
        idx = self.frame - self.offset
        if self.take is None or not (0 <= idx < len(self.take)) or not self.take.valid[idx]:
            self.status("请定位到一个有效三维帧", True)
            return
        path = filedialog.asksaveasfilename(parent=self.root, title="保存当前素材角色（使用原始头型）",
                                            initialfile=self.current_name() + "_角色.npz",
                                            defaultextension=".npz", filetypes=[("GNM 角色卡", "*.npz")],
                                            confirmoverwrite=False)
        if not path:
            return
        def run(_):
            if Path(path).exists():
                raise FileExistsError("同名角色已存在，请换一个文件名")
            card = self.take.slice(idx, idx + 1)
            self.api.save_take(Path(path), card)
            return card
        def done(card):
            self.card, self.card_name = card, display_name(path, 21)
            self.vars["use_card"].set(True)
            self.vars["original"].set(False)
            self.edit_cache = self.curve_cache = None
            self.describe()
            self.changed()
            self.status(f"角色已保存。导入新的表演后将复用目标角色   ·   {path}")
        self.submit("保存角色", run, done, cancellable=False)

    def clear_card(self):
        if not self.busy:
            self.card, self.card_name = None, ""
            self.edit_cache = self.curve_cache = None
            self.describe()
            self.changed()

    # Edit state ------------------------------------------------------------------------
    def controls(self):
        return {**{key: v.get() for key, v in self.vars.items()}, "cam_a": self.cam_a, "cam_b": self.cam_b,
                "face_a": self.face_a, "face_b": self.face_b, "first": self.first, "last": self.last,
                "live2d": self.live2d, "quality_render": self.quality_render.copy(),
                "export_format": self.export_format.get()}

    def fill_controls(self, state):
        valid = validate_controls(state)
        for key, val in valid.items():
            self.vars[key].set(val)
        self.cam_a, self.cam_b = state.get("cam_a"), state.get("cam_b")
        self.face_a, self.face_b = state.get("face_a"), state.get("face_b")
        self.live2d = wf.live2d_mapping(state.get("live2d", {}))
        self.quality_render = wf.quality.options(state.get("quality_render"))
        if state.get("export_format") in wf.FORMATS:
            self.export_format.set(state["export_format"])

    def hints(self):
        neutral = self.vars["neutral"].get()
        self.neutral_label.set(f"中性帧   {neutral + self.offset + 1}" if neutral >= 0 else "未校准")
        self.box_label.set("选框  " + ", ".join(map(str, self.box)) if self.box else "在原图上拖动，框选目标人脸")
        for label_, key, start, end in ((self.key_hint, "motion", self.cam_a, self.cam_b),
                                        (self.face_hint, "expression_motion", self.face_a, self.face_b)):
            if self.vars[key].get() and self.first < self.last:
                label_.config(text="显示当前帧数值，取消插值后可修改")
            else:
                label_.config(text=f"首帧 {'已设定' if start else '—'}     尾帧 {'已设定' if end else '—'}")
        self.face_group.name = "局部表情" + ("  ·  插值" if self.vars["expression_motion"].get() else
            "  ·  已叠加" if any(self.vars[k].get() for k in EXPRESSIONS) else "")
        self.face_group.header.configure(text=("▾   " if self.face_group.opened else "▸   ") + self.face_group.name)
        if not self.camera_group.opened:
            self.camera_group.header.configure(text="▸   相机内参" + ("  ·  自定义" if self.vars["camera"].get() else ""))

    def snapshot(self):
        return dict(self.controls(), first=self.first, last=self.last, box=self.box, box_frame=self.box_frame,
                    shot_cuts=self.shot_cuts)

    def _edit_state(self):
        state = self.snapshot()
        # The viewport and playhead are navigation, not part of a parameter edit.
        state.pop("view")
        state["_role"] = _Role(self.card, self.card_name)
        return state

    def _checkpoint(self):
        self._saved_edits = self._edit_state()
        self.has_unsaved = False

    def reset_history(self):
        self.history.clear()
        self.future.clear()
        self._pending_edit = None
        self.undo_baseline = self._edit_state()

    def _record(self, state):
        if state and (not self.history or self.history[-1] != state):
            self.history.append(state)
            del self.history[:-64]
        self.future.clear()

    def remember(self):
        # A press, a clamp at the end of a slider, or a reset can be a no-op.
        # Preserve redo until this gesture makes its first real change.
        self._pending_edit = self._edit_state()

    def _restore(self, state):
        self._pending_edit = None
        role = state["_role"]
        if role.card is not self.card:
            self.edit_cache = self.curve_cache = None
        self.card, self.card_name = role.card, role.name
        self.card_label.set(self.card_name or "未指定目标角色")
        self.fill_controls(dict(state, view=self.vars["view"].get()))
        self.first, self.last, self.box = state["first"], state["last"], state["box"]
        self.box_frame = state.get("box_frame")
        self.shot_cuts = state.get("shot_cuts")
        self.sync_timeline()
        self.changed(record=False)

    def undo(self):
        if self.busy:
            return
        while self.history and self.history[-1] == self._edit_state():
            self.history.pop()
        if self.history:
            self.future.append(self._edit_state())
            self._restore(self.history.pop())
        else:
            self.status("没有可撤销的参数调整")
            self.refresh()

    def redo(self):
        if self.busy or not self.future:
            self.status("没有可重做的参数调整")
            return
        self.history.append(self._edit_state())
        self._restore(self.future.pop())

    def reset(self):
        if self.busy:
            return
        self.remember()
        self.fill_controls({**CONTROLS, "view": self.vars["view"].get(), "mode": self.vars["mode"].get(),
                            "live2d": self.live2d, "quality_render": self.quality_render,
                            "camera": self.vars["camera"].get()})
        self.changed(record=False)

    def touch(self):
        """Source, tracking or solver data changed outside parameter undo."""
        self._saved_edits = None
        self._sync_dirty(None)

    def _sync_dirty(self, state):
        loaded = self.take is not None or self.media is not None or self.track is not None
        self.has_unsaved = loaded and (self._saved_edits is None or self._saved_edits != state)
        title = self.document.get().removeprefix("●   ")
        self.document.set(("●   " if self.has_unsaved else "") + title)

    def changed(self, immediate=True, *, record=True):
        if self.busy or self.closing:
            return
        state = self._edit_state()
        previous = self.undo_baseline
        if self.undo_baseline != state:
            if record:
                self._record(self.undo_baseline)
            elif self._pending_edit is not None and self._pending_edit != state:
                self._record(self._pending_edit)
            self._pending_edit = None
            self.undo_baseline = state
            self._sync_dirty(state)
        self.hints()
        self.refresh()
        if previous and previous.get("fast_video") != state["fast_video"]:
            mode = "视频精修加速" if state["fast_video"] else "常规精修"
            self.status(f"已选择{mode}，点击「精修表演」后生效")
        if previous is not None and previous != state and all(
                k in NO_PREVIEW_CHANGE or previous.get(k) == v for k, v in state.items()):
            return
        self.request_preview(5 if immediate else 85)

    def mark_neutral(self):
        idx = self.frame - self.offset
        if self.take is None or not (0 <= idx < len(self.take)) or not self.take.valid[idx]:
            self.status("当前没有有效的三维帧", True)
        else:
            self.set_neutral(idx)

    def set_neutral(self, index):
        self.remember()
        self.vars["neutral"].set(index)
        self.changed(record=False)

    def keyframe(self, end):
        self.remember()
        setattr(self, "cam_" + end, {k: self.vars[k].get() for k in CAMERA_KEYS})
        self.changed(record=False)
        self.status(("首帧" if end == "a" else "尾帧") + "机位已记录")

    def expression_key(self, end):
        self.remember()
        setattr(self, "face_" + end, {k: self.vars[k].get() for k in EXPRESSIONS})
        self.changed(record=False)
        self.status(("首帧" if end == "a" else "尾帧") + "表情已记录")

    def reset_expression(self):
        self.remember()
        self.face_a = self.face_b = None
        self.vars["expression_motion"].set(False)
        for key in EXPRESSIONS:
            self.vars[key].set(0.)
        self.changed(record=False)

    def edited(self, s):
        take = self.take
        if s["original"]:
            return self.original_take if self.original_take is not None else take
        card = self.card if s["use_card"] else None
        first, last = s.get("first", self.first), s.get("last", self.last)
        start, end = s.get("face_a"), s.get("face_b")
        motion = s["expression_motion"] and start and end and first < last
        face_key = ((first, last, tuple(start.values()), tuple(end.values())) if motion
                    else tuple(s[k] for k in EXPRESSIONS))
        key = (id(take), id(card), face_key, *(s[k] for k in EDIT_KEYS))
        if self.edit_cache and self.edit_cache[0] == key:
            return self.edit_cache[1]
        if card is None and all(s[k] == CONTROLS[k] for k in EDIT_KEYS if k != "use_card"):
            result = take
        else:
            result = self.api.edit(card if card is not None else take,
                                   driver=take if card is not None else None,
                                   strength=s["strength"], smooth=s["smooth"], gap=s["gap"],
                                   pose=s["pose"], eyes=s["eyes"], mirror=s["mirror"],
                                   translation=s["translation"],
                                   eye_strength=None if s["eye_link"] else s["eye_strength"],
                                   **{k: s[k] for k in ROTATION_KEYS},
                                   neutral=s["neutral"] if s["neutral"] >= 0 else None)
        if motion and (any(start.values()) or any(end.values())):
            a, b = self.seconds_at(first), self.seconds_at(last)
            if take.mode == "video" and b > a:
                t = np.clip((take.times - a) / (b-a), 0., 1.)
            else:
                t = np.clip((np.arange(len(result)) + self.offset - first)/(last-first), 0., 1.)
            weights = {k: start[k]+(end[k]-start[k])*t for k in EXPRESSIONS}
            result = self.get_engine().express(result, weights)
        elif not motion and any(s[k] for k in EXPRESSIONS):
            result = self.get_engine().express(result, {k: s[k] for k in EXPRESSIONS})
        if self.curve_cache and self.curve_cache[0] is not result:
            self.curve_cache = None
        self.edit_cache = key, result
        return result

    # Viewport and playback --------------------------------------------------------------
    def layer(self, value):
        if self.busy:
            return
        self.vars["view"].set(value)
        self.layer_changed()

    def layer_changed(self):
        if self.vars["view"].get() == "原图":
            self.comparing = False
        self.refresh()
        self.request_preview()

    def toggle_comparison(self):
        if self.busy or self.take is None or self.media is None:
            self.status("对比需要原始素材与三维表演参数")
            return
        self.comparing = not self.comparing
        self.split_drag = False
        if self.comparing and self.vars["view"].get() == "原图":
            self.vars["view"].set("白模")
        self.layer_changed()

    def cursor_hint(self, event):
        view = self.vars["view"].get()
        if self.split_drag or self._near_divider(event.x):
            cursor = "sb_h_double_arrow"
        elif self.display_rect is not None:
            cursor = "crosshair" if view == "原图" else "fleur"
        else:
            cursor = "arrow"
        if self.canvas["cursor"] != cursor:
            self.canvas.configure(cursor=cursor)

    def _near_divider(self, x):
        if not self.comparing or self.comparison_image is None or self.display_rect is None:
            return False
        left, _, width, _ = self.display_rect
        return abs(x - left - width*self.divider) <= ui.pixels(self.canvas, 11)

    def request_preview(self, delay=10):
        self.preview_serial += 1
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        def queue_preview():
            self.preview_job = None
            self.preview_wanted = True
            if not (self.previewing or self.busy or self.closing):
                self.preview()
        self.preview_job = self.root.after(delay, queue_preview)

    def preview(self):
        self.preview_wanted = False
        serial, comparing = self.preview_serial, self.comparing
        frame, index, state = self.frame, self.frame - self.offset, self.controls()
        view = state["view"]
        camera = wf.camera_values(state, frame, self.first, self.last, seconds=self.seconds_at)
        self.canvas.config(cursor="crosshair" if view == "原图" else "fleur")
        if not self.media and self.take is None and self.track is None:
            self.draw()
            return
        self.previewing = True

        def run(_p):
            original = self.media[:][frame] if self.media and (comparing or view in ("原图", "叠加", "关键点")) else None
            if view == "原图":
                if original is None:
                    raise ValueError("此工程只有参数，载入源素材后可预览原图")
                return original, None, None
            if view == "关键点" and self.track is not None and self.take is None:
                if not 0 <= index < len(self.track.valid):
                    raise ValueError("该帧在跟踪选段以外，请查看原图或重新跟踪")
                if original is None:
                    # The track coordinates are scaled to the preview raster by api.preview.
                    w, h = self.track.width, self.track.height
                    scale = min(1., 1920 / max(1, w, h))
                    original = np.full((max(1, round(h*scale)), max(1, round(w*scale)), 3), 24, np.uint8)
                return self.api.preview(original, self.track, index), None, None
            if self.take is None:
                raise ValueError("请先计算三维表演")
            if not 0 <= index < len(self.take):
                raise ValueError("该帧在已分析范围以外，请查看原图或重新选段")
            if view == "叠加" and original is None:
                raise ValueError("叠加视图需要关联原始素材")
            edited = self.edited(state)
            rgb = wf.render(self.get_engine(), edited, index, state,
                            image=original if view in ("叠加", "关键点") else None,
                            camera=camera, preview=True)[0]
            return rgb, original if comparing else None, edited

        def finish(result, error):
            self.previewing = False
            if serial != self.preview_serial or frame != self.frame or view != self.vars["view"].get() or self.closing:
                return
            if error:
                self.pause()
                self.current_image = self.comparison_image = self.display_rect = None
                self.shown_frame = self.shown_view = None
                self.preview_error = str(error)[:350]
                self.draw()
                self.layer_info.set("暂无预览")
                self.status(error, True)
                return
            rgb, source, edited = result
            self.preview_error = None
            self.current_image = Image.fromarray(np.asarray(rgb))
            self.shown_frame, self.shown_view = frame, view
            self.comparison_image = Image.fromarray(source) if source is not None else None
            if edited is not None and self.fills is not edited.interpolated:
                self.fills = edited.interpolated
                self.paint_quality(edited)
                self.update_noise_label()
            w, h = self.current_image.size
            offline_track = self.media is None and self.take is None and self.track is not None
            self.layer_info.set("离线跟踪" if offline_track else f"{w} × {h}")
            ui.enabled(self.release_btn, not self.busy and self.engine is not None)
            self.draw()
            if self.playing:
                self.schedule_advance()
        self.worker.submit(run, finish)

    def draw(self):
        canvas = self.canvas
        if self.current_image is None:
            if self.preview_error or self.media or self.take is not None or self.track is not None:
                canvas.delete("all")
                canvas.create_text(canvas.winfo_width()/2, canvas.winfo_height()/2,
                                   width=max(100, canvas.winfo_width()-70), font=(FONT, 10),
                                   fill=SUB, text=self.preview_error or "正在准备预览…", justify="center")
                self.hint.config(text="切换视图或检查选段" if self.preview_error else "")
            else:
                ui.empty_canvas(canvas, self.welcome)
                self.hint.config(text="F1  操作指南     ·     Ctrl + O  导入素材")
            return
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if min(w, h) < 8:
            return
        src = self.current_image
        scale = min((w - 6) / src.width, (h - 6) / src.height)
        mw, mh = max(1, round(src.width * scale)), max(1, round(src.height * scale))
        x, y = (w - mw) // 2, (h - mh) // 2
        self.display_rect = (x, y, mw, mh)
        frame = src.resize((mw, mh), Image.Resampling.BILINEAR)
        split = self.comparing and self.comparison_image is not None
        if split:
            left = ImageOps.pad(self.comparison_image, (mw, mh), method=Image.Resampling.BILINEAR)
            clip = round(mw*self.divider)
            frame.paste(left.crop((0, 0, clip, mh)), (0, 0))
        self.photo = ImageTk.PhotoImage(frame, master=self.root)
        canvas.delete("all")
        canvas.create_image(x, y, image=self.photo, anchor="nw")
        view = self.vars["view"].get()
        if split:
            px = x + clip
            canvas.create_line(px, y, px, y+mh, width=4, fill=ui.INK)
            canvas.create_line(px, y, px, y+mh, width=2, fill=ACCENT)
            canvas.create_oval(px-10, h//2-10, px+10, h//2+10, fill=DEEP, outline=ACCENT)
            canvas.create_text(px, h//2, text="↔", fill=ACCENT, font=(FONT, 9, "bold"))
            self.hint.config(text=f"左侧原图  ·  右侧{view}  ·  拖动分隔线对比，按 C 退出")
        elif view == "原图":
            self.hint.config(text="框选目标后按 Ctrl+R 修正本镜头  ·  右键清除" if self.can_repair() else
                                 "拖动框选目标人脸  ·  右键清除选框")
        elif self.take is None:
            self.hint.config(text="检查跟踪框和关键点，确认后计算三维表演")
        elif self.vars["motion"].get() and self.cam_a and self.cam_b and self.first != self.last:
            self.hint.config(text="正在插值首尾机位  ·  修改镜头前请关闭插值")
        else:
            self.hint.config(text="拖动旋转  ·  滚轮缩放" + ("  ·  C 对比原图" if self.media else ""))
        if view == "原图" and self.box is not None and self.media:
            x0, y0, x1, y1 = self.box
            sx, sy = mw / self.media.size[0], mh / self.media.size[1]
            canvas.create_rectangle(x + sx*x0, y + sy*y0, x + sx*x1, y + sy*y1, outline=ACCENT,
                                    width=2, tags="box")
        index = self.frame - self.offset
        current = self.take if self.take is not None else self.track
        if current is not None and 0 <= index < len(current.valid):
            badge = ""
            if self.fills is not None and self.fills[index] and view != "原图":
                badge = "插值补帧"
            elif not current.valid[index]:
                badge = "原始跟踪无效"
            elif self.uncertain is not None and self.uncertain[index]:
                badge = "定位不确定度较高"
            if badge:
                item = canvas.create_text(18, 20, text=badge, anchor="w", fill=WARN, font=(FONT, 9))
                x0, y0, x1, y1 = canvas.bbox(item)
                bg = canvas.create_rectangle(x0-5, y0-4, x1+5, y1+4, fill=BG, outline="")
                canvas.tag_lower(bg, item)

    def start_drag(self, event):
        self.canvas.focus_set()
        if self.busy or self.display_rect is None:
            return
        self.pause()
        if self.vars["view"].get() == "原图" and (self.shown_frame != self.frame or self.shown_view != "原图"):
            self.status("正在载入当前帧，请等原图显示后再框选")
            return
        if self._near_divider(event.x):
            self.split_drag = True
            return
        if (self.vars["view"].get() != "原图" and
                (self.take is None or self.vars["motion"].get() and self.first != self.last)):
            return
        self.drag = (event.x, event.y, self.vars["yaw"].get(), self.vars["pitch"].get())
        self.drag_frame = self.frame
        if self.vars["view"].get() != "原图":
            self.remember()

    def motion(self, event):
        if self.split_drag and self.display_rect:
            self.divider = min(.98, max(.02, (event.x - self.display_rect[0])/self.display_rect[2]))
            self.draw()
            return
        if self.drag is None:
            return
        x, y, yaw, pitch = self.drag
        if self.vars["view"].get() == "原图":
            self.canvas.delete("box")
            self.canvas.create_rectangle(x, y, event.x, event.y, outline=ACCENT, width=2, tags="box")
        else:
            self.vars["yaw"].set(round(max(-180, min(180, yaw + (event.x - x) * .45)), 1))
            self.vars["pitch"].set(round(max(-90, min(90, pitch + (event.y - y) * .45)), 1))
            self.changed(False, record=False)

    def end_drag(self, event):
        if self.split_drag:
            self.split_drag = False
            return
        if not self.drag:
            return
        if self.vars["view"].get() == "原图" and self.media and self.display_rect:
            if self.drag_frame != self.frame or self.shown_view != "原图":
                self.drag = None
                self.draw()
                self.status("框选期间画面已变化，请在当前帧重新框选", True)
                return
            box = ui.inside_box(self.drag[:2], (event.x, event.y), self.display_rect, self.media.size)
            if box is not None:
                self.box = box
                self.box_frame = self.frame
                self.changed()
            self.draw()
            if box:
                self.status("已选脸。按 Ctrl+R 修正本镜头，或重新分析选段" if self.can_repair() else
                            "已选脸。重新执行跟踪或三维分析时生效，右键可清除")
        else:
            self.changed(record=False)
        self.drag = None

    def clear_box(self):
        if self.busy:
            return
        self.box = self.drag = self.box_frame = None
        self.vars["fixed"].set(False)
        self.changed()
        self.draw()

    def zoom(self, event):
        if (self.busy or self.take is None or self.vars["view"].get() == "原图"
                or self.vars["motion"].get() and self.first != self.last):
            return
        self.remember()
        zoom = self.vars["zoom"]
        zoom.set(round(max(.3, min(3., zoom.get() + (.08 if event.delta > 0 else -.08))), 2))
        self.changed(False, record=False)

    def sync_readouts(self):
        """Show the animated frame while preserving the user's static edit values."""
        camera = {}
        if self.vars["motion"].get() and self.first < self.last:
            camera = wf.camera_values(self.controls(), self.frame, self.first, self.last, seconds=self.seconds_at)
        for key in CAMERA_KEYS:
            self.parameters[key].readout(camera.get(key))
        weights = {}
        if self.vars["expression_motion"].get() and self.face_a and self.face_b and self.first < self.last:
            t = wf.blend_position(self.frame, self.first, self.last, self.seconds_at)
            weights = {key: self.face_a[key] + (self.face_b[key] - self.face_a[key]) * t for key in EXPRESSIONS}
        for key in EXPRESSIONS:
            self.parameters[key].readout(weights.get(key))
        linked = self.vars["eye_link"].get() and self.vars["eyes"].get()
        self.parameters["eye_strength"].readout(self.vars["strength"].get() if linked else None)

    def seconds_at(self, frame):
        if self.media:
            return self.media.timing.seconds(frame)
        item = self.take if self.take is not None else self.track
        i = frame - self.offset
        if item is not None and 0 <= i <= len(item):
            return wf.frame_seconds(item, i)
        return frame / self.fps

    def update_noise_label(self):
        item, i = self.quality_source, self.frame - self.offset
        if item is None:
            return
        if i < 0 or i >= len(item):
            text, color = "当前帧在分析范围外", MUTED
        elif self.fills is not None and self.fills[i]:
            text, color = "已补帧  ·  请核对动作连续性", ui.BLUE
        elif not item.valid[i]:
            text, color = "当前帧未找到人脸", RED
        elif not np.isfinite(self.noise[i]):
            text, color = "无定位观测", MUTED
        else:
            text = f"定位不确定度  {self.noise[i]:.2%}" + ("  ·  待查" if self.uncertain[i] else "")
            color = WARN if self.uncertain[i] else SUB
        self.noise_label.config(text=text, fg=color)

    def sync_timeline(self):
        self.sync_readouts()
        self.update_noise_label()
        self.counter.set(f"{self.frame + 1} / {self.total}")
        self.frame_input.set(str(self.frame + 1))
        self.clock.set(ui.clock(self.seconds_at(self.frame), 1.))
        self.interval.set(f"{self.first + 1} — {self.last + 1}    ·    {self.last - self.first + 1} 帧")
        self.timeline.frame, self.timeline.total = self.frame, self.total
        self.timeline.floor = 0 if self.media else self.offset
        self.timeline.first, self.timeline.last = self.first, self.last
        self.timeline.follow()
        self.timeline.draw()
        self.explain_export()
        if self.media and not self.media.video and self.files.curselection() != (self.frame,):
            self.files.selection_clear(0, "end")
            self.files.selection_set(self.frame)
            self.files.see(self.frame)

    def seek(self, value, manual=True):
        if self.busy:
            return
        if manual:
            self.pause()
        self.frame = min(self.total - 1, max(0 if self.media else self.offset, int(value)))
        self.sync_timeline()
        self.request_preview(2)

    def focus_clock(self):
        if not self.busy and str(self.time_box["state"]) != "disabled":
            self.pause()
            self.time_box.focus_set()
            self.time_box.selection_range(0, "end")
            self.time_box.icursor("end")

    def restore_position(self, _event=None):
        self.frame_input.set(str(self.frame + 1))
        self.clock.set(ui.clock(self.seconds_at(self.frame), 1.))

    def cancel_position(self, _event=None):
        self.restore_position()
        self.canvas.focus_set()
        return "break"

    def goto(self, event):
        if self.busy:
            return "break"
        timed = getattr(event, "widget", None) is self.time_box
        value = (self.clock if timed else self.frame_input).get().strip()
        floor = 0 if self.media else self.offset
        try:
            if timed or ":" in value or "：" in value:
                frame = wf.clock_frame(value, floor, self.total - 1, self.seconds_at)
            else:
                digits = value[1:] if value.startswith(("+", "-")) else value
                if not digits.isdecimal() or len(digits) > 12:
                    raise ValueError("请输入帧号或相对帧数，例如 25、+10、-5")
                frame = self.frame + int(value) if value != digits else int(value) - 1
                if not floor <= frame < self.total:
                    raise ValueError(f"帧号超出范围，可定位到第 {floor + 1} 至 {self.total} 帧")
            self.seek(frame)
        except ValueError as error:
            self.restore_position()
            self.status(str(error), True)
        else:
            self.canvas.focus_set()
            self.status(f"已定位到第 {self.frame + 1} 帧   ·   {self.clock.get()}")
        return "break"

    def trim(self, action):
        if self.busy:
            return
        self.pause()
        if action == "in":
            self.first = self.frame
            self.last = max(self.last, self.first)
        elif action == "out":
            self.last = self.frame
            self.first = min(self.first, self.last)
        else:
            self.first, self.last = 0 if self.media else self.offset, self.total - 1
            self.timeline.fit()
        self.sync_timeline()
        self.changed()

    def trim_range(self, first, last, phase):
        if self.busy:
            return
        if phase == "begin":
            self.pause()
            self.remember()
        floor = 0 if self.media else self.offset
        self.first, self.last = sorted((max(floor, first), max(floor, last)))
        self.frame = max(floor, last)
        self.sync_timeline()
        self.changed(phase == "end", record=False)

    def next_shot(self, direction):
        cuts = np.r_[self.offset, self.timeline.cuts]
        if direction < 0:
            idx = np.searchsorted(cuts, self.frame, "left")-1
            self.seek(cuts[idx] if idx >= 0 else 0)
        else:
            idx = np.searchsorted(cuts, self.frame, "right")
            self.seek(cuts[idx] if idx < len(cuts) else self.total - 1)

    def next_issue(self):
        if len(self.issues):
            self.seek(self.issues[np.searchsorted(self.issues, self.frame, "right") % len(self.issues)])

    def pause(self):
        self.playing = False
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
        self.play_job = self.next_frame_at = None
        self.play.config(text="播放")

    def toggle_play(self):
        if self.playing:
            self.pause()
        elif self.first != self.last and not self.busy:
            self.playing = True
            self.play.config(text="暂停")
            self.next_frame_at = time.monotonic()
            if not self.first <= self.frame < self.last:
                self.seek(self.first, False)
            else:
                self.request_preview()

    def schedule_advance(self):
        if self.play_job is not None:
            self.root.after_cancel(self.play_job)
        now = time.monotonic()
        interval = self.seconds_at(self.frame+1) - self.seconds_at(self.frame)
        self.next_frame_at = max(now, (self.next_frame_at or now) + max(0., interval))
        self.play_job = self.root.after(max(1, round(1000 * (self.next_frame_at - now))), self.advance)

    def advance(self):
        self.play_job = None
        if not self.playing or self.busy or self.previewing:
            return
        if self.frame >= self.last:
            if self.loop.get():
                self.seek(self.first, False)
            else:
                self.pause()
        else:
            self.seek(self.frame + 1, False)

    # Save, restore and export -----------------------------------------------------------
    def project_state(self):
        return dict(self.snapshot(), offset=self.offset, frame=self.frame, card_name=self.card_name,
                    locator=self.quality, snapshot_name=self.snapshot_name)

    def write_project(self, snapshot, name=None):
        self.api.parse_camera(snapshot["camera"])
        return wf.save_project(self.cfg["project"], name or snapshot.get("snapshot_name") or self.current_name(),
                               self.media, self.take,
                               self.card, snapshot, self.api, self.original_take, track=self.track,
                               offline=self.offline_reference)

    def browse_projects(self):
        if not self.busy and not self.closing:
            from desktop.projects import Browser
            return Browser(self, folder)

    def name_project(self):
        if self.busy or self.closing:
            return
        if self.media is None and self.take is None and self.track is None:
            self.status("请先导入素材或载入参数", True)
            return
        from desktop.projects import name_dialog
        return name_dialog(self)

    def _after_save(self, pending):
        if pending.confirming_exit:
            return
        if pending.exit_requested:
            self.root.after_idle(self.close)
        elif pending.resume:
            pending.resume()

    def save_project(self, *, name=None, resume=None, exit_after=False):
        if self.busy or self.closing:
            return
        if not self.media and self.take is None and self.track is None:
            self.status("请先导入素材或载入参数", True)
            return
        snapshot = self.project_state()
        if name is not None:
            snapshot["snapshot_name"] = wf.snapshot_title(name)
        pending = self.pending_save = PendingSave(exit_requested=exit_after, resume=resume)
        def run(_):
            return self.write_project(snapshot)
        def done(path):
            self.snapshot_name = snapshot["snapshot_name"]
            self._checkpoint()
            self.doc_path = path
            if self.last_output is None:
                self.last_output = path.parent
            self.status(f"已保存工程   ·   {path}")
            pending.saved = True
            self._after_save(pending)
        self.submit("保存工程", run, done, lambda: self.save_project(name=name), cancellable=False)

    def open_project(self, path=None):
        if self.busy or self.closing:
            return
        path = path or filedialog.askopenfilename(parent=self.root, title="打开工程清单", initialdir=self.cfg["project"],
                                         filetypes=[("GNM Studio 工程", "scene.json"), ("JSON", "*.json")])
        if not path or not self.confirm_edits("打开工程", lambda: self.open_project(path)):
            return
        def read(progress):
            result = wf.open_project(path, self.api, progress=progress, allow_offline=True)
            media, take, _, _, state, missing = result
            if (missing and media is None and take is None and state.get("_track") is None
                    and state.get("_offline")):
                return result
            return validate_project(result, self.api)
        def done(result):
            media, take, card, original, state, missing = result
            if media is None and take is None and state.get("_track") is None:
                # No analysis exists yet. Keep the old workspace alive until both
                # the replacement media and the pending edit state have passed validation.
                reference = state.pop("_offline")
                paths, recorded = reference
                reason = "素材已改变" if state.pop("_source_error", None) else "素材已移动"
                prompt = (f"请选择原素材 {paths[0].name}" if len(paths) == 1 else
                          f"选择全部 {len(paths)} 张原图，整体移走时可只选其中一张")
                files = filedialog.askopenfilenames(
                    parent=self.root, title=f"{reason} · {prompt}",
                    filetypes=[("照片与视频", PICTURES + " " + MOVIES), ("照片", PICTURES), ("视频", MOVIES)])
                if not files:
                    self.status("未关联素材，已保留当前工作区")
                    return
                def restore(progress):
                    selected = wf.relink_paths(files, reference)
                    if len(selected) != len(paths):
                        raise ValueError(f"该工程需要 {len(paths)} 个素材文件，请按原顺序重新关联")
                    fresh = wf.Media(selected, progress=progress, **wf.input_options(recorded))
                    try:
                        fresh.verify_specification(recorded)
                    except BaseException:
                        fresh.close()
                        raise
                    return validate_project((fresh, None, card, original, state, False), self.api)
                def linked(validated):
                    install(validated)
                    self.touch()
                    self.status("已关联并恢复工程。按 Ctrl+S 保存新快照，原工程保持不变。")
                self.submit("重新关联工程素材", restore, linked, retry=lambda: self.open_project(path))
                return
            install(result)
        def install(result):
            media, take, card, original, state, missing = result
            issue = state.pop("_source_error", None)
            if issue and not messagebox.askyesno(
                    "源素材无法使用", issue + "\n\n要先打开保存的分析与编辑，稍后重新关联原始素材吗？",
                    parent=self.root):
                self.status("未切换工程，已保留当前工作区")
                return
            track = state.pop("_track", None)
            self.replace(media, take, track, offset=state["offset"], locator=state.get("locator"))
            self.offline_reference = state.pop("_offline", None)
            self.doc_path = Path(path)
            if isinstance(state.get("snapshot_name"), str):
                self.snapshot_name = wf.snapshot_title(state["snapshot_name"])
            self.card, self.original_take = card, original
            self.track_key = track.source.get("studio_track") if track is not None else None
            self.shot_cuts = state.get("shot_cuts")
            self.card_name = str(state.get("card_name", ""))
            self.offset = max(0, int(state["offset"]))
            if media is None:
                self.total = self.offset + len(take if take is not None else track)
            self.first = min(self.total - 1, max(0, int(state["first"])))
            self.last = min(self.total - 1, max(self.first, int(state["last"])))
            self.frame = min(self.total - 1, max(0, int(state["frame"])))
            self.box = tuple(state["box"]) if state.get("box") else None
            drawn = state.get("box_frame")
            if self.box and type(drawn) is int and 0 <= drawn < self.total:
                self.box_frame = drawn
            self.fill_controls(state)
            if missing:
                self.status("未找到原素材，已保留分析参数。可点击「重新关联素材」恢复原图", True)
            self.reset_history()
            self.describe()
            self._checkpoint()
            self.request_preview()
        self.submit("恢复工程", read, done)

    def choose_output(self):
        if self.busy:
            return
        path = filedialog.askdirectory(parent=self.root, title="输出目录", initialdir=self.cfg["output"])
        if path:
            try:
                self.test_writable(path)
                updated = dict(self.cfg, output=path)
                wf.save_settings(updated)
                self.cfg = updated
                self.last_output = self.last_export = None
                self.out_label.config(text=output_label(path))
            except OSError as exc:
                self.failure(exc)

    def show_output(self):
        try:
            folder(self.last_export if self.last_export and self.last_export.is_dir() else self.cfg["output"])
        except OSError as exc:
            self.failure(exc)

    def show_export(self):
        if not self.busy:
            if self.stage_only:
                self.toggle_panels()
            self.tab.set("输出")
            self.change_tab()
            self.status("请选择导出内容与图层，再点击「开始导出」")

    def export_alembic(self):
        self.export(alembic=True)

    def output_dimensions(self, size):
        target = self.take
        if self.vars["original"].get():
            if self.original_take is not None:
                target = self.original_take
        elif self.card is not None and self.vars["use_card"].get() and not self.vars["translation"].get():
            target = self.card
        w, h = wf.SIZES[size]
        return w or target.width, h or target.height

    def quality_dialog(self):
        if self.busy or self.take is None:
            return
        self.pause()
        from desktop.quality_ui import QualityDialog
        if self.quality_panel is not None:
            self.quality_panel.pop.lift()
            self.quality_panel.pop.focus_set()
            return
        pop = self.dialog("Mitsuba · 离线精渲")
        self.quality_panel = QualityDialog(self, pop)
        def release(event):
            if event.widget is pop:
                self.quality_panel = None
        pop.bind("<Destroy>", release, add="+")

    def export(self, *, alembic=False, quality_format=None):
        if self.busy:
            return
        if self.tab.get() != "输出":
            self.show_export()
            return
        if self.take is None:
            self.status("请先计算三维表演或载入参数", True)
            return
        state = self.controls()
        fmt = quality_format or (wf.ALEMBIC if alembic else self.export_format.get())
        if not quality_format:
            warning, _, _ = self.export_problem(fmt)
            if warning:
                self.status(warning, True)
                return
        first, last = self.first - self.offset, self.last - self.offset
        if fmt.startswith("动画 GLB") and last - first + 1 > 300:
            if not messagebox.askyesno("动画 GLB", "选段超过 300 帧，动画文件可能较大。建议先补齐无效帧并检查选段。继续导出？",
                                       parent=self.root):
                return
        output = self.cfg["output"]
        detail = {}
        def run(progress):
            take = self.edited(state)
            cached = self.curve_cache
            data = cached[3] if cached and cached[0] is take and cached[1:3] == (first, last) else None
            exporter = wf.Export(self.get_engine(), self.api, take, state, self.media, self.offset, first, last,
                                 self.frame - self.offset, fmt, output, self.current_name(), data)
            path = exporter.run(progress)
            if exporter.quality_result:
                detail.update(exporter.quality_result)
            if exporter.curves is not None:
                self.curve_cache = take, first, last, exporter.curves
            return path
        def done(path):
            self.last_output = self.last_export = path
            note = ""
            if detail:
                device = wf.quality.DEVICES[detail["actual"]]
                note = f"   ·   {device}" if not detail.get("fallback") else "   ·   已回退到 CPU"
            self.status(f"导出完成{note}   ·   {path}")
        retry = self.quality_dialog if quality_format else (self.export_alembic if alembic else self.export)
        self.submit("导出 " + fmt, run, done, retry, publishes=True)

    def curves(self):
        if self.take is None:
            self.status("请先计算表演或载入参数", True)
            return
        s = self.controls()
        first, last = self.first - self.offset, self.last - self.offset
        if not 0 <= first <= last < len(self.take):
            self.status("请将选段设置在已分析范围内", True)
            return
        def run(p):
            take = self.edited(s)
            cached = self.curve_cache
            if cached and cached[0] is take and cached[1:3] == (first, last):
                return cached[3]
            data = self.get_engine().curves(take.slice(first, last + 1), progress=p)
            self.curve_cache = take, first, last, data
            return data
        def done(data):
            pop = self.dialog("OpenXR 表情曲线")
            from desktop.curves import CurveInspector
            CurveInspector(pop, data, self.first, self.frame, self.seek)
        self.submit("提取曲线", run, done, self.curves)

    def dialog(self, name):
        pop = tk.Toplevel(self.root, bg=PANEL, padx=18, pady=15)
        pop.title(name)
        pop.transient(self.root)
        pop.grab_set()
        pop.focus_set()
        pop.resizable(False, False)
        def place():
            if not pop.winfo_exists():
                return
            pop.update_idletasks()
            if not pop.winfo_exists():
                return
            width, height = pop.winfo_reqwidth(), pop.winfo_reqheight()
            x = self.root.winfo_rootx() + (self.root.winfo_width() - width)//2
            y = self.root.winfo_rooty() + (self.root.winfo_height() - height)//2
            x = max(0, min(x, pop.winfo_screenwidth()-width-12))
            y = max(10, min(y, pop.winfo_screenheight()-height-80))
            pop.geometry(f"+{x}+{y}")
        # Nested controls may force idle layout while the dialog is still
        # being built. Wait for the next event turn before final centring.
        # The popup can be destroyed and another one opened before this
        # turn ends. A timer registered on the destroyed popup can then
        # reference a deleted (or reused) Tcl command. Keep both callbacks
        # on the living root, and only lay out a popup that still exists.
        def ready():
            if pop.winfo_exists():
                self.root.after_idle(place)
        self.root.after(0, ready)
        pop.bind("<Escape>", lambda _e: pop.destroy())
        return pop

    def update_service(self):
        if self.updater is None:
            from desktop.update_ui import Updates
            self.updater = Updates(self, ROOT)
        return self.updater

    def updates(self, owner=None):
        self.update_service().show(owner)

    def help(self):
        self.pause()
        pop = self.dialog("GNM Studio   ·   操作指南")
        from desktop import credits
        heading = tk.Frame(pop, bg=PANEL)
        heading.pack(fill="x")
        label(heading, f"GNM Studio {__version__}", bold=True, size=14).pack(side="left")
        credits.author_button(heading, self, previous=pop).pack(side="right")
        button(heading, "软件更新", lambda: self.updates(pop), "subtle", pady=3).pack(side="right", padx=6)
        label(pop, "导入素材 → 选择目标 → 跟踪预览 → 计算三维表演 → 编辑与导出", fg=ACCENT).pack(fill="x", pady=6)
        label(pop, "多人画面请先在原图上拖动选脸。视频建议先设入点和出点。保存工程会创建快照，"
                   "请保留源素材。只需更换角色或镜头时，无需重新分析。", fg=SUB,
              wraplength=ui.pixels(pop, 475), justify="left").pack(fill="x")
        line(pop, 8)
        for key, action in (("Ctrl + O / S / E", "导入素材、保存工程、显示输出面板"),
                            ("Ctrl+P / Ctrl+Shift+S", "浏览工程快照、命名保存"),
                            ("Ctrl + G", "按时间定位。帧号框支持 +10、-10 跳转"),
                            ("Ctrl + T", "另存恒帧率视频，保留原件"),
                            ("Ctrl + B", "比较相邻画面，设置下次分析的镜头边界"),
                            ("Ctrl + R", "在原图框选目标，单独修正当前视频镜头"),
                            ("Ctrl + Z / Y", "撤销或重做参数、选框、选段等调整"),
                            ("空格 / ← / →", "播放暂停、逐帧浏览"),
                            ("I / O  ·  Home / End", "设入点和出点、定位到选段首尾"),
                            ("[ / ]  ·  C  ·  F11", "按镜头跳转、对比原图、隐藏左右面板"),
                            ("Shift + 拖动时间线", "选择区间。Ctrl + 滚轮缩放，双击还原"),
                            ("在滑轨上右键", "还原单项。也可点击数值输入精确参数"),
                            ("Esc", "暂停播放、请求停止后台任务、关闭弹窗")):
            row = tk.Frame(pop, bg=PANEL)
            row.pack(fill="x", pady=2)
            label(row, key, width=21, fg=SUB).pack(side="left")
            label(row, action).pack(side="left")
        line(pop, 8)
        label(pop, "蓝线表示切镜，红段表示原始缺帧，蓝段表示已补齐，橙段提示复查定位。",
              fg=SUB, size=8).pack(fill="x", pady=(0, 4))
        button(pop, "关闭", pop.destroy).pack(side="right")
        manual = ROOT / "中文使用说明.html"
        if manual.is_file():
            def open_manual():
                try:
                    if not manual.is_file():
                        raise FileNotFoundError("图文手册已移动或缺失")
                    os.startfile(str(manual))
                except (OSError, AttributeError) as error:
                    if messagebox.askyesno("未能打开图文手册",
                            f"{error}\n\n请检查本地文件\n{manual}\n\n现在打开所在目录吗？", parent=pop):
                        try:
                            folder(manual.parent)
                        except OSError as issue:
                            messagebox.showerror("请手动打开手册", f"{manual}\n\n{issue}", parent=pop)
            button(pop, "图文手册", open_manual, "primary", hint="使用系统默认程序打开本地说明文件").pack(
                side="left", padx=(0, 8))
        button(pop, "打开工程目录", lambda: folder(self.cfg["project"]), "accent").pack(side="left")

    def report(self, verify=False):
        def done(text):
            pop = self.dialog("模型检查")
            region = tk.Frame(pop, bg=BG)
            region.pack(fill="both", expand=True, pady=(0, 10))
            body = tk.Text(region, bg=BG, fg=TEXT, width=73, height=18, relief="flat", wrap="word",
                           font=(FONT, 9), padx=12, pady=12, selectbackground=DEEP)
            scrollbar = ttk.Scrollbar(region, command=body.yview)
            scrollbar.pack(side="right", fill="y")
            body.configure(yscrollcommand=scrollbar.set)
            body.pack(side="left", fill="both", expand=True)
            body.insert("1.0", text)
            body.config(state="disabled")
            button(pop, "关闭", pop.destroy).pack(side="right")
        self.submit("校验文件" if verify else "检查模型", lambda _p: self.get_engine().report(verify=verify),
                    done, lambda: self.report(verify))

    def live2d_dialog(self):
        if self.busy:
            return
        self.pause()
        pop = self.dialog("Live2D 参数映射")
        from desktop.live_profile_ui import build_dialog
        build_dialog(self, pop)

    def settings(self, staged=None):
        if self.busy or self.previewing or self.closing:
            self.status("请等待当前任务或预览结束")
            return
        self.pause()
        pop = self.dialog("模型与设置")
        heading = tk.Frame(pop, bg=PANEL)
        heading.pack(fill="x", pady=(0, 6))
        label(heading, "工作目录", size=12, bold=True).pack(side="left")
        button(heading, "软件更新", lambda: self.updates(pop), "accent", pady=2).pack(side="right")
        options = self.cfg if staged is None else staged
        values = {key: tk.StringVar(pop, options[key]) for key in self.cfg if key not in ("low_memory", "portable_crops")}
        if staged is None:
            values["quality"].set(next(k for k, value in wf.QUALITIES.items() if value == self.quality))
        low_memory = tk.BooleanVar(pop, options["low_memory"])
        portable_crops = tk.BooleanVar(pop, options["portable_crops"])
        def browse(var):
            path = filedialog.askdirectory(parent=pop, initialdir=var.get())
            if path:
                var.set(path)
        for key, title in (("model", "模型"), ("project", "工程"), ("output", "输出"), ("cache", "缓存")):
            row = tk.Frame(pop, bg=PANEL)
            row.pack(fill="x", pady=3)
            label(row, title, width=6, fg=SUB).pack(side="left")
            entry(row, values[key], 48).pack(side="left", fill="x", expand=True, ipady=4, padx=(0, 9))
            button(row, "浏览", lambda k=key: browse(values[k])).pack(side="right")
        line(pop)
        row = tk.Frame(pop, bg=PANEL)
        row.pack(fill="x", pady=3)
        selectors = {}
        for key, title, opts, width in (("device", "设备", wf.DEVICES, 18),
                                        ("quality", "定位", wf.QUALITIES, 13),
                                        ("threads", "线程", [0, 1, 2, 4, 8, 16], 4)):
            label(row, title, fg=SUB).pack(side="left", padx=(0, 5))
            selectors[key] = combo(row, values[key], opts, width=width)
            selectors[key].pack(side="left", padx=(0, 15))
        extras = tk.Frame(pop, bg=PANEL)
        extras.pack(fill="x", pady=4)
        ttk.Checkbutton(extras, text="低内存模式", variable=low_memory).pack(side="left")
        ttk.Checkbutton(extras, text="跨平台裁剪", variable=portable_crops,
                        command=lambda: explain()).pack(side="left", padx=(16, 0))
        def ready():
            # A scheduled canvas update may have started while the modal
            # dialog was open. Never release an engine in use by the worker.
            if self.busy or self.previewing or self.closing:
                note.set("正在处理画面。请等待预览或当前任务结束后重试，填写的设置已保留。")
                return False
            return True
        def benchmark():
            if not ready():
                return
            from desktop import benchmark_ui
            pending = {k: v.get() for k, v in values.items()}
            pending.update(low_memory=low_memory.get(), portable_crops=portable_crops.get(),
                           _pack=chosen.get(), _source=source.get())
            benchmark_ui.start(self, pop, pending, ROOT)
        button(extras, "本机测速…", benchmark, "accent", pady=3,
               hint="选用 Tensor Core 时对照 CUDA FP32，其他选项对比 CPU 和 CUDA。不自动更改设置。").pack(side="right")
        note = tk.StringVar(pop)
        def explain(*_):
            review = wf.QUALITIES.get(values["quality"].get()) == "review"
            device = wf.DEVICES.get(values["device"].get())
            if device == "cuda_base":
                detail = "原版 CUDA FP32 预测图。小画幅可与精确预测分别测速，再按热运行耗时选择。定位与复核不变。"
            elif device == "cuda":
                detail = "NVIDIA 显卡预测。小模型定位通过本机自检后加速。低内存档使用 CPU 定位。"
                if review:
                    detail += "大模型复核使用 CUDA。"
            elif device == "tensor":
                detail = "Tensor Core 加速三维预测。切镜和定期抽帧对照 CUDA FP32，超差回退。未查帧可能有数值差异。"
            elif device == "tensor_exact":
                detail = "逐帧运行 Tensor Core 与 CUDA FP32，数值不一致时保留 FP32。用于核验，耗时更长。"
            elif device == "gpu":
                detail = "CPU 定位，LiteRT WebGPU 做三维预测。请先核对本机结果。"
            else:
                detail = "使用 CPU 推理。线程 0 表示自动分配。"
            if review:
                detail += "\n需小、大 GLR。小模型锁定人脸框，大模型只复核关键点。"
            elif device in ("auto", "cpu"):
                detail += "\n有 NVIDIA 显卡时，建议先用本机测速比较 CUDA。"
            if portable_crops.get():
                detail += "\n对齐跟踪框以减少跨系统差异。两端都要开启并重新跟踪。"
            note.set(detail)
        for key in ("device", "quality"):
            selectors[key].bind("<<ComboboxSelected>>", explain, add="+")
        explain()
        label(pop, textvariable=note, wraplength=ui.pixels(pop, 445), justify="left",
              size=8, fg=WARN).pack(fill="x", pady=6)
        line(pop)
        packs = {"基础模型 · 约 1.83 GiB": "basic", "快速定位 · 约 33 MB": "small",
                 "精细定位 · 约 1.59 GB": "large", "身体与动作 · 约 96 MB": "body",
                 "头部网格": "head", "三维预测 GMR": "gmr", "表情映射器": "mapper",
                 "OpenXR 头部": "openxr", "大模型复核 · 大小 GLR": "review",
                 "多人选脸 · YuNet": "yunet", "身体动作 · OpenCV": "body_capture", "全部模型": "all"}
        chosen = tk.StringVar(pop, options.get("_pack", next(iter(packs))))
        sources = {"T8star": "mirror", "原始来源": "upstream"}
        source = tk.StringVar(pop, options.get("_source", "T8star"))
        def apply(task=None, download=False):
            if not ready():
                return
            cfg = {k: v.get().strip() for k, v in values.items()}
            try:
                cfg["low_memory"] = low_memory.get()
                cfg["portable_crops"] = portable_crops.get()
                cfg["threads"] = int(cfg["threads"])
                for key in ("model", "project", "output", "cache"):
                    if not cfg[key]:
                        raise ValueError("目录不能为空")
                    cfg[key] = str((ROOT / cfg[key]).resolve())
                    if key == "model":
                        if download and not Path(cfg[key]).exists():
                            Path(cfg[key]).mkdir(parents=True)
                        if not Path(cfg[key]).is_dir():
                            raise ValueError("模型目录不存在，请检查路径。需要创建新模型库时请选择保存并下载。")
                    else:
                        self.test_writable(cfg[key])
                quality_changed = wf.QUALITIES[cfg["quality"]] != self.quality
                rebuild = quality_changed or any(cfg[k] != self.cfg[k] for k in (
                    "model", "device", "threads", "low_memory", "portable_crops", "cache"))
                if rebuild and self.body_open():
                    raise ValueError("身体摆姿正在使用当前模型，请先关闭该窗口再修改计算设置")
                wf.save_settings(cfg)
                if rebuild and self.engine is not None:
                    self.engine.close()
                    self.engine = None
                if rebuild:
                    self.edit_cache = self.curve_cache = None
                self.cfg = cfg
                self.project_quality = None
                if quality_changed and (self.media or self.take is not None or self.track is not None):
                    self.touch()
                if self.media:
                    self.media.low_memory(cfg["low_memory"])
                self.out_label.config(text=output_label(cfg["output"]))
                self.last_output = self.last_export = None
                self.apply_cache()
                self.refresh()
                pop.destroy()
                self.status("设置已保存")
                if task:
                    task()
                else:
                    self.request_preview()
            except Exception as exc:
                messagebox.showerror("设置", str(exc), parent=pop if pop.winfo_exists() else self.root)
        row = tk.Frame(pop, bg=PANEL)
        row.pack(fill="x", pady=5)
        combo(row, source, sources, width=9).pack(side="left", padx=(0, 6))
        combo(row, chosen, packs, width=24).pack(side="left")
        def request_download():
            pack = packs[chosen.get()]
            origin = sources[source.get()]
            apply(lambda: self.download(pack, origin), download=True)
        button(row, "保存并下载", request_download, "accent").pack(side="right")
        label(pop, "仅点下载后连接所选来源。自动复用校验一致的文件，不会切换来源。", fg=SUB, size=8).pack(fill="x", pady=6)
        line(pop)
        button(pop, "保存设置", apply, "primary").pack(side="right")
        button(pop, "取消", pop.destroy, "subtle").pack(side="right", padx=8)
        button(pop, "保存并校验", lambda: apply(lambda: self.report(True))).pack(side="left")
        button(pop, "保存并扫描", lambda: apply(self.report)).pack(side="left", padx=5)

    @staticmethod
    def test_writable(path):
        Path(path).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            pass

    def download(self, pack, source="mirror"):
        def run(progress):
            engine = self.get_engine()
            for key in (("small", "large") if pack == "review" else (pack,)):
                progress(0, 1, "检查所选模型")
                engine.download(pack=key, progress=progress, source=source)
        self.submit("下载模型", run, lambda _result: self.report(),
                    lambda: self.download(pack, source), publishes=True)


def main(*, on_ready=None):
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (OSError, AttributeError):
            pass
    root = tk.Tk()
    root.withdraw()
    try:
        studio = Studio(root)
        root.report_callback_exception = lambda _typ, value, _trace: studio.failure(value)
        root.deiconify()
        root.update_idletasks()
        if on_ready is not None:
            # Import the new updater and initialise the UI before committing
            # the installation. The optional online check cannot block work.
            service = studio.update_service()
            on_ready()
            try:
                service._local_status()
                service.startup()
            except Exception:
                service.running = False
                service.failed = True
                service.message = "未能启动更新检查，可稍后手动重试。"
        root.mainloop()
    except Exception as exc:
        if on_ready is None:
            messagebox.showerror("GNM Studio 启动失败", str(exc), parent=root)
        raise
    finally:
        # The Python hook holds the Studio controller even after Tk has destroyed
        # its commands. Release it on this thread before entering another session.
        root.__dict__.pop("report_callback_exception", None)


if __name__ == "__main__":
    main()
