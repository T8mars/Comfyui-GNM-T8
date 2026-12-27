"""Live2D channel profiles shared by the two independent products.

Only read JSON chosen by the user. A model3 file may reference a sibling
display-info file. No textures, binary models, scripts or SDK are loaded.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path, PureWindowsPath
import re
import stat
import struct

LIVE2D = {"ParamAngleX": ("左右转头", -30, 30), "ParamAngleY": ("抬头低头", -30, 30),
          "ParamAngleZ": ("侧倾", -30, 30), "ParamEyeLOpen": ("左眼开合", 0, 1),
          "ParamEyeROpen": ("右眼开合", 0, 1), "ParamEyeBallX": ("水平视线", -1, 1),
          "ParamEyeBallY": ("垂直视线", -1, 1), "ParamMouthOpenY": ("张嘴", 0, 1),
          "ParamMouthForm": ("嘴形", -1, 1), "ParamBrowLY": ("左眉", -1, 1),
          "ParamBrowRY": ("右眉", -1, 1)}
_NUMERIC = ("gain", "offset", "min", "max")
_FIELDS = frozenset((*_NUMERIC, "id", "enabled"))
_MAX_FILE = 8 << 20
_MAX_IDS = 8192
_FLOAT = struct.Struct("<f")


def _id(value):
    return (isinstance(value, str) and 0 < len(value) <= 128 and
            value.isprintable() and value.strip() == value and
            '"' not in value and "\\" not in value)


def _number(value):
    if isinstance(value, bool):
        raise ValueError("不能用布尔值代替数字")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("请填写数字") from exc
    if not math.isfinite(number) or abs(number) > 3.4028234663852886e38:
        raise ValueError("数字超出有效范围")
    return number


def live2d_mapping(values):
    """Complete partial mappings. Keep the 1.2 shape for all enabled rows."""
    return _mapping(values, allow_empty=False)


def _mapping(values, *, allow_empty):
    if not isinstance(values, dict) or not values.keys() <= LIVE2D.keys():
        raise ValueError("Live2D 映射包含未知参数或无效数据")
    result, ids = {}, set()
    for key, (title, low, high) in LIVE2D.items():
        row = values.get(key, {})
        if not isinstance(row, dict) or not row.keys() <= _FIELDS:
            raise ValueError(f"{title} 的映射格式错误")
        enabled = row.get("enabled", True)
        if type(enabled) is not bool:
            raise ValueError(f"{title} 的启用状态应为布尔值")
        name = row.get("id", key)
        if isinstance(name, str):
            name = name.strip()
        if not _id(name) or enabled and name in ids:
            raise ValueError(f"{title} 的参数 ID 为空、重复、过长或含引号、反斜线及不可见字符")
        try:
            params = {k: _number(row.get(k, default)) for k, default in
                      zip(_NUMERIC, (1, 0, low, high))}
        except ValueError as exc:
            raise ValueError(f"{title} 的增益、偏移和上下限须为有效数字") from exc
        low, high = (_FLOAT.unpack(_FLOAT.pack(params[k]))[0] for k in ("min", "max"))
        if low >= high or round(params["min"], 9) >= round(params["max"], 9):
            raise ValueError(f"{title} 的下限须小于上限，两者在播放器精度下需要可区分")
        result[key] = dict(params, id=name)
        if enabled:
            ids.add(name)
        else:
            result[key]["enabled"] = False
    if not ids and not allow_empty:
        raise ValueError("请至少启用一个 Live2D 参数")
    return result


def _object(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("JSON 中有重复的键")
        obj[key] = value
    return obj


def _read(path):
    if not path.is_file() or path.stat().st_size > _MAX_FILE:
        raise ValueError("未找到 JSON 文件或文件超过 8 MiB")
    with path.open("rb") as stream:
        data = stream.read(_MAX_FILE + 1)
    if len(data) > _MAX_FILE:
        raise ValueError("参数文件超过 8 MiB")
    try:
        doc = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_object)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("参数文件需为有效的 UTF-8 JSON，请检查编码、格式和重复字段") from exc
    if not isinstance(doc, dict):
        raise ValueError("参数文件的根节点应为 JSON 对象")
    return doc


def load_mapping(path):
    """Read a reusable preset, Studio manifest, or a bare channel map."""
    doc = _read(Path(path))
    if doc.get("format") == "gnm-live2d-profile" and doc.get("schema") != 1:
        raise ValueError("无法读取此版本的 Live2D 预设")
    mapping = doc.get("live2d", doc)
    if not mapping:
        raise ValueError("未找到 Live2D 通道，请选择预设或导出清单")
    return live2d_mapping(mapping)


def save_mapping(path, mapping):
    """Export only the choices, never a path or other model data."""
    from .takes import atomic
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("预设文件应以 .json 结尾")
    value = dict(format="gnm-live2d-profile", schema=1, live2d=live2d_mapping(mapping))
    with atomic(path) as pending:
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                           encoding="utf-8")
    return path


@dataclass(frozen=True)
class Catalog:
    """Parameter ID to display label, plus optional (min, default, max) values."""
    labels: dict[str, str]
    limits: dict[str, tuple[float, float, float]]


def _display_path(path, refs):
    name = refs.get("DisplayInfo") if isinstance(refs, dict) else None
    if not isinstance(name, str) or not name.lower().endswith(".cdi3.json"):
        raise ValueError("角色未引用显示信息。请选择该角色的 .cdi3.json 或参数清单")
    # Check the lexical path *before* touching the file system. Do not open
    # arbitrary, network, symlink or junction targets found inside a model.
    win = PureWindowsPath(name)
    if (win.anchor or any(ch in name for ch in ":\x00") or
            any(p in ("", "..") or p.rstrip(". ") != p or PureWindowsPath(p).is_reserved()
                for p in win.parts)):
        raise ValueError("仅可自动读取角色同目录或其子目录内的 .cdi3.json")
    target = path.parent
    for part in win.parts:
        target /= part
        if (target.is_symlink() or
                getattr(target.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("显示信息不能经目录链接跳转，请直接选择 .cdi3.json")
    return target


def read_catalog(path):
    """Read Cubism display information or a numeric SDK parameter snapshot."""
    path = Path(path)
    doc = _read(path)
    if "FileReferences" in doc:
        doc = _read(_display_path(path, doc["FileReferences"]))
    labels, limits = {}, {}
    if "Parameters" in doc:
        entries = doc["Parameters"]
        if not isinstance(entries, list) or not 0 < len(entries) <= _MAX_IDS:
            raise ValueError("显示信息没有有效的参数列表")
        for item in entries:
            key = item.get("Id") if isinstance(item, dict) else None
            if not _id(key) or key in labels:
                raise ValueError("显示信息中的参数 ID 无效或重复")
            label = item.get("Name", "")
            labels[key] = label if isinstance(label, str) and label.isprintable() and len(label) <= 128 else ""
    else:
        ids = doc.get("ids")
        if (not isinstance(ids, list) or not 0 < len(ids) <= _MAX_IDS or
                any(not _id(k) for k in ids) or len(set(ids)) != len(ids) or
                type(doc.get("count", len(ids))) is not int or doc.get("count", len(ids)) != len(ids)):
            raise ValueError("请选择 .model3.json、.cdi3.json 或 SDK 参数清单")
        labels = dict.fromkeys(ids, "")
        names = ("minimumValues", "defaultValues", "maximumValues")
        if any(name in doc for name in names):
            if any(not isinstance(doc.get(name), list) or len(doc[name]) != len(ids) for name in names):
                raise ValueError("参数清单的上下限、默认值与 ID 数量不符")
            for index, key in enumerate(ids):
                bounds = tuple(_number(doc[name][index]) for name in names)
                if not bounds[0] <= bounds[1] <= bounds[2]:
                    raise ValueError("角色默认值应在参数范围内")
                limits[key] = bounds
    return Catalog(labels, limits)


def _normalized(name):
    return re.sub(r"[_\- ]", "", name).casefold()


def match_catalog(catalog, current=None):
    """Only match known IDs and unambiguous spelling variants, never side by order.

    Loading a role replaces the active set, so the user may switch to a model
    with more or fewer bindings. Zero matches are editable before applying.
    """
    # The editor may temporarily have no active IDs after loading a different
    # model. Keep its dormant aliases and gains for the next matching model.
    rows = _mapping({} if current is None else current, allow_empty=True)
    spellings = {}
    for name in catalog.labels:
        spellings.setdefault(_normalized(name), []).append(name)
    used, assigned = set(), set()
    # Resolve existing active assignments before defaults or spelling guesses.
    # Otherwise a disabled row earlier in the table can steal a manual binding.
    for active in (True, False):
        pending = [key for key, row in rows.items() if row.get("enabled", True) is active]
        if not active:
            # When the previous role matched nothing, the user's explicit
            # alias is more informative than an untouched default ID.
            pending.sort(key=lambda key: rows[key]["id"] == key)
        for phase in ("current", "standard", "variant"):
            for key in pending:
                if key in assigned:
                    continue
                row = rows[key]
                if phase == "variant":
                    hits = spellings.get(_normalized(key), [])
                    match = hits[0] if len(hits) == 1 else None
                else:
                    match = row["id"] if phase == "current" else key
                limits = catalog.limits.get(match)
                if (match not in catalog.labels or match in used or
                        limits is not None and limits[0] == limits[2]):
                    continue
                used.add(match)
                assigned.add(key)
                row["id"] = match
                row.pop("enabled", None)
    for key, row in rows.items():
        if key not in assigned:
            row["enabled"] = False
    return rows


def calibrate_channel(key, limits):
    """Fit a single affine map, keeping both directions of a signed source."""
    low, rest, high = map(_number, limits)
    if not low < high or not low <= rest <= high:
        raise ValueError("角色参数的范围不可调")
    _, a, b = LIVE2D[key]
    neutral = 1. if key in ("ParamEyeLOpen", "ParamEyeROpen") else 0.

    def playback(value):
        # motion3 values use nine decimal places and Cubism reads float32.
        return _FLOAT.unpack(_FLOAT.pack(round(value, 9)))[0]

    left, center, right = map(playback, (low, rest, high))
    if not left < right:
        raise ValueError("角色参数的上下限在播放器精度下无法区分")
    if a < neutral < b:
        if center in (left, right):
            # E.g. a mouth shape can default to a full smile. Keeping that
            # endpoint at neutral would clamp one half of the whole curve.
            rest = (low + high) / 2
            if not left < playback(rest) < right:
                raise ValueError("角色参数的范围过窄，播放器无法保留双向变化")
        gain = min((rest-low)/(neutral-a), (high-rest)/(b-neutral))
    elif neutral == b:
        # Eye openness runs from closed to the model's resting open value.
        gain = ((rest-low) if center > left else (rest-high))/(b-a)
    else:
        # Jaw opening starts at rest, reversing only for a high-end default.
        gain = ((high-rest) if center < right else (low-rest))/(b-a)
    return dict(gain=gain, offset=rest-gain*neutral, min=low, max=high)
