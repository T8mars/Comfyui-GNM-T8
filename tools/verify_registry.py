"""Check the real 'comfy node pack' output offline, without importing the node."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
try:
    import tomllib
except ImportError:  # Python 3.10 build environments
    import tomli as tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "gnm-t8"
PUBLISHER = "t8star"
REPO = "https://github.com/T8mars/Comfyui-GNM-T8"
MEDIA = {"练习说明.txt", "素材/portrait.png", "素材/performance.mp4", "素材/audio-test.mp4",
         "素材/dual.mp4", "素材/CREDITS.txt", "素材/LICENSE.txt"}


def metadata(root=ROOT):
    config = tomllib.loads((root / "pyproject.toml").read_text("utf8"))
    project, comfy = config["project"], config["tool"]["comfy"]
    version = project["version"]
    if (project["name"] != PACKAGE or comfy["PublisherId"] != PUBLISHER
            or project["urls"]["Repository"] != REPO or project["requires-python"] != ">=3.10"
            or not {"Operating System :: Microsoft :: Windows", "Operating System :: POSIX :: Linux",
                    "Environment :: GPU :: NVIDIA CUDA"}.issubset(project.get("classifiers", ()))
            or not re.fullmatch(r"(0|[1-9]\d*)(\.(0|[1-9]\d*)){2}", version)):
        raise ValueError("Invalid GNM registry identity or version")
    for parent in (root, root / "ComfyUI_GNM"):
        deps = [s.strip() for s in (parent / "requirements.txt").read_text("utf8").splitlines()
                if s.strip() and not s.lstrip().startswith("#")]
        if deps != project["dependencies"]:
            raise ValueError("Registry dependency drift in " + str(parent))
    for module in ("ComfyUI_GNM", "gnmstudio"):
        tree = ast.parse((root / module / "__init__.py").read_text("utf8"))
        versions = [ast.literal_eval(stmt.value) for stmt in tree.body if isinstance(stmt, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "__version__" for t in stmt.targets)]
        if versions != [version]:
            raise ValueError("Version mismatch in " + module)
    flows = sorted((root / "example_workflows").glob("*.json"))
    if [p.name[:2] for p in flows] != [f"{i:02d}" for i in range(1, 9)]:
        raise ValueError("Expected workflows 01 to 08")
    for flow in flows:
        folder = "example_workflows" if flow.name[:2] <= "04" else "extras"
        if flow.read_bytes() != (root / "ComfyUI_GNM" / folder / flow.name).read_bytes():
            raise ValueError("Mismatched workflow copy " + flow.name)
        nodes = [n for n in json.loads(flow.read_bytes())["nodes"] if n["type"].startswith("GNM")]
        if not nodes or any(n["properties"].get("cnr_id") != PACKAGE
                            or n["properties"].get("ver") != version for n in nodes):
            raise ValueError("Wrong registry metadata in " + flow.name)
    return version


def expected_files(root):
    expected = {"__init__.py", "pyproject.toml", "requirements.txt", "requirements-fit.txt",
                "NOTICE.md", "README.md"}
    expected.update("examples/Workflow-Media/" + name for name in MEDIA)
    expected.update("gnmstudio/cuda/linux_x86_64/" + name for name in
                    ("gnm_cuda.so", "gnm_tensor.so", "runtime.json", "tensor_runtime.json"))
    for folder in ("gnmstudio", "ComfyUI_GNM", "example_workflows"):
        for path in (root / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.parent == root / "gnmstudio" and path.match("body*.py"):
                continue
            if path.name == "LICENSE" or path.suffix in {
                    ".py", ".md", ".json", ".txt", ".dll", ".cu", ".cuh", ".npy", ".npz"}:
                expected.add(path.relative_to(root).as_posix())
    return expected


def verify(path, tag=None, *, root=ROOT):
    version = metadata(root)
    if tag is not None and tag != "v" + version:
        raise ValueError("The release tag does not match pyproject.toml")
    expected = expected_files(root)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(n.casefold() for n in names)) or set(names) != expected:
            raise ValueError(f"Wrong Registry ZIP contents. Missing {sorted(expected-set(names))}, "
                             f"unexpected {sorted(set(names)-expected)}")
        for name in names:
            source = root / name
            if (source.name.casefold() == "roadmap.md" or source.is_symlink()
                    or not source.resolve().is_relative_to(root.resolve())
                    or (archive.getinfo(name).external_attr >> 16) & 0o170000 == 0o120000
                    or source.suffix == ".npz" and "vertex_groups" not in source.parts
                    or archive.read(name) != source.read_bytes()):
                raise ValueError("Unreviewed or modified registry file " + name)
    return version, len(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args()
    version, count = verify(args.archive, args.tag)
    print(f"{PUBLISHER}/{PACKAGE} {version} verified | {count} files | 8 workflows")
