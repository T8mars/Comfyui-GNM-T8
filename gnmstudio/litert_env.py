"""Keep LiteRT DLL discovery local even on Windows with a non-ASCII home."""
from pathlib import Path
import os


def runtime_options(compiled_model):
    """Return only extra arguments needed on Windows with legacy narrow paths.

    The native accelerator search in LiteRT 2.5 cannot always encode a UTF-8
    absolute runtime_path. Never change the host's CWD, PATH or locale.
    """
    if os.name != "nt":
        return {}
    root = Path(compiled_model.__file__).resolve().parent
    if str(root).isascii():
        return {}
    # The portable launcher starts Python under its own product directory.
    # A relative path can represent the exact same directory without a codepage conversion.
    try:
        rel = os.path.relpath(root)
    except ValueError:  # ComfyUI and its interpreter can live on different drives.
        rel = ""
    if rel and rel != "." and rel.isascii() and Path(rel).samefile(root):
        path = rel
    else:
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        size = ctypes.windll.kernel32.GetShortPathNameW(str(root), buf, len(buf))
        if not (0 < size < len(buf) and buf.value.isascii() and Path(buf.value).samefile(root)):
            raise RuntimeError("LiteRT 无法识别当前运行库目录。请用整合包启动器，"
                               "或将工作目录设在 Python 运行环境的上级目录。模型路径可以包含中文。")
        path = buf.value
    from ai_edge_litert.environment import Environment
    return {"environment": Environment.create(runtime_path=path)}
