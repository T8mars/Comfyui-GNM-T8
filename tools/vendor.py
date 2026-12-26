"""Rebuild the isolated, offline Google GNM source subset from a pinned archive."""
import re
from pathlib import Path
import urllib.request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REV = "69a73d4e70c0daacdb2af9e71cc8e52260868781"
OUT = ROOT / "gnmstudio" / "_google"
IN = ROOT / "work/downloads/up.zip"
IN.parent.mkdir(exist_ok=True, parents=True)
if not IN.exists():
    urllib.request.urlretrieve("https://codeload.github.com/google/GNM/zip/"+REV, IN)
OUT.mkdir(parents=True, exist_ok=True)
with ZipFile(IN) as z:
    prefix="GNM-"+REV+"/"
    (OUT/"LICENSE").write_bytes(z.read(prefix+"LICENSE"))
    for name in z.namelist():
        if not name.startswith(prefix+"gnm/") or name.endswith('/'):
            continue
        p=Path(name.removeprefix(prefix+"gnm/"))
        if ".." in p.parts or p.is_absolute() or "test" in p.stem:
            continue
        if set(p.parts).intersection(("demos","examples","visualization","sample_data","assets","__pycache__")):
            continue
        if p.suffix not in (".py",".txt",".npz") or p.name in ("gnm_tensorflow.py","gnm_jupyter_viewer.py","semantic_sampler.py"):
            continue
        if p.suffix==".npz" and "vertex_groups" not in p.parts:
            continue
        if "conversion" in p.parts and p.name not in (
                "__init__.py","eye_look_converter.py",
                "expression_basis_conversion.py","openxr_to_pca_converter.py"):
            continue
        target=OUT/p
        target.parent.mkdir(parents=True,exist_ok=True)
        data=z.read(name)
        if p.suffix==".py":
            # Avoid host import collisions. Keep all upstream notices.
            src=data.decode("utf8")
            dots="."*len(p.parts)
            src=re.sub(r"^([ \t]*)from gnm(?:\.([\w.]+))? import ",lambda m:m[1]+"from "+dots+(m[2] or "")+" import ",src,flags=re.M)
            src="# Adapted for GNM Studio: package-relative imports, 2026-12-23.\n"+src
            if p.as_posix()=="prediction/fitter/routing.py":
                src=src.replace("package-relative imports, 2026-12-23", "relative imports and static annotation parsing, 2026-12-26",1)
                src=src.replace("import re\n","",1)
                a=src.index("_KEY_ANNOTATION_PATTERN:")
                src=src[:a]+src[src.index("\n\nclass Access(",a):]
                a=src.index("    try:\n",src.index("def _is_key_type_annotation("))
                b=src.index("  if field_type is Key",a)
                src=src[:a]+("    from ....routing_types import key_annotation\n"
                             "    return key_annotation(field_type, Key, globalns)\n")+src[b:]
            if p.as_posix()=="prediction/fitter/first_order_fitter.py":
                src=src.replace("package-relative imports,", "package-relative imports and optional step adapter,",1)
                anchor="  verbose: bool = pytree.field(default=False, pytree_node=False)\n"
                src=src.replace(anchor,anchor+"  step_adapter: object | None = pytree.field(default=None, pytree_node=False)\n",1)
                anchor="    sampler = stage_config.sampler.setup("
                src=src.replace(anchor,"    if self.step_adapter is not None:\n      step_fn = self.step_adapter(stage_index, step_fn)\n"+anchor,1)
            if p.as_posix()=="prediction/predictors/backends/tflite.py":
                src=src.replace("package-relative imports,", "package-relative imports and Windows Unicode runtime path,",1)
                src=src.replace("    compiled_model = litert_compiled_model.CompiledModel.from_buffer(",
                    "    from .....litert_env import runtime_options\n    compiled_model = litert_compiled_model.CompiledModel.from_buffer(")
                src=src.replace("model_bytes, options=litert_options",
                                "model_bytes, options=litert_options, **runtime_options(litert_compiled_model)")
            data=src.encode("utf8")
        target.write_bytes(data)
(OUT/"NOTICE.txt").write_text("Google GNM, Copyright Google LLC, Apache-2.0.\nhttps://github.com/google/GNM/tree/"+REV+"\nSelected runtime modules and fitter vertex groups. Local changes: package-relative imports, Windows Unicode runtime paths, static routing annotation parsing and an optional fitter step adapter.\n",encoding="utf8",newline="\n")
