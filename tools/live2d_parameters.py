"""Export only numeric IDs and ranges from a trusted local Cubism model.

Optional external environment with a licensed model and live2d-py 1.1.1.
No renderer is started. Textures, motions and scripts are never requested.
The output must be new and on the same drive as the model.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PureWindowsPath
import stat
import sys
import tempfile


def _offline(event, args):
    if event.startswith("socket."):
        raise PermissionError("Offline SDK utility")


def _local(path):
    value = Path(path)
    if os.name == "nt" and (value.drive.startswith("\\") or value.drive.startswith("/")):
        raise ValueError("请选择本地磁盘中的文件")
    return value.resolve()


def _moc(path):
    if path.name.lower().endswith(".moc3"):
        return path
    if not path.name.lower().endswith(".model3.json") or path.stat().st_size > (8 << 20):
        raise ValueError("请选择本地 .moc3 或 .model3.json 文件")
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    ref = doc.get("FileReferences", {}) if isinstance(doc, dict) else {}
    name = ref.get("Moc") if isinstance(ref, dict) else None
    if not isinstance(name, str) or not name.lower().endswith(".moc3"):
        raise ValueError("角色缺少 .moc3 引用")
    relative = PureWindowsPath(name)
    if (relative.anchor or ":" in name or "\x00" in name or
            any(p == ".." or p.rstrip(". ") != p or PureWindowsPath(p).is_reserved() for p in relative.parts)):
        raise ValueError("仅支持角色目录内的 .moc3，请直接选择本地可信文件")
    target = path.parent
    for part in relative.parts:
        target /= part
        if (target.is_symlink() or
                getattr(target.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError("不能经目录链接读取 .moc3，请直接选择本地可信文件")
    return target


def read_parameters(runtime, moc, scratch):
    # Only reference the approved moc file through a private minimal descriptor.
    # No source edits or binary copies, even when the input directory is read-only.
    relative = Path(os.path.relpath(moc, scratch)).as_posix()
    model_file = scratch/"parameters.model3.json"
    spec = {"Version": 3, "FileReferences": {"Moc":relative, "Textures":[]}}
    model_file.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    player = runtime.Model()
    player.LoadModelJson(str(model_file), False)
    ids = list(player.GetParamIds())
    n = player.GetParamCount()
    return dict(count=n, ids=ids, minimumValues=[player.GetParamMinByIndex(i) for i in range(n)],
                maximumValues=[player.GetParamMaxByIndex(i) for i in range(n)],
                defaultValues=[player.GetParamDefaultByIndex(i) for i in range(n)])


def export(source, output):
    source, output = _local(source), _local(output)
    if (source.drive.lower() != output.drive.lower() or not output.parent.is_dir()
            or output.suffix.lower() != ".json"):
        raise ValueError("请选用与角色同盘的现有目录，将参数清单另存为 .json")
    if output.exists():
        raise FileExistsError("请使用新的参数清单文件名")
    moc = _moc(source)
    with moc.open("rb") as fp:
        if fp.read(4) != b"MOC3":
            raise ValueError("角色二进制文件缺少有效标头")
    sys.addaudithook(_offline)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gnmstudio.live_profile import read_catalog
    import live2d
    with tempfile.TemporaryDirectory(prefix=".gnm-params-", dir=output.parent) as tmp:
        scratch = Path(tmp)
        live2d.init()
        try:
            values = read_parameters(live2d, moc, scratch)
        finally:
            live2d.dispose()
        result = json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False)
        staged = scratch/"catalog.json"
        staged.write_text(result, encoding="utf-8")
        catalog = read_catalog(staged)
        if os.name == "nt":
            staged.rename(output)
        else:
            with output.open("x", encoding="utf-8") as fp:
                fp.write(result)
    return len(catalog.labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    count = export(args.model, args.out)
    print(f"已写入 {count} 项参数的 ID、上下限和默认值")
