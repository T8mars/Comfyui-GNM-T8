"""GNM for ComfyUI. Node discovery must not import the inference stack."""

import sys

__version__ = "1.8.0"

if sys.version_info < (3, 10):
    raise ImportError("GNM v4 需要 Python 3.10 或更高版本。请确认 ComfyUI 正在使用的解释器。")


from .host import register_paths
from .nodes import NODES

register_paths()

try:
    from comfy_api.latest import ComfyExtension, io
except ImportError:
    # Older ComfyUI hosts and headless schema inspection.
    NODE_CLASS_MAPPINGS = {node.__name__: node for node in NODES}
    NODE_DISPLAY_NAME_MAPPINGS = {node.__name__: node.TITLE for node in NODES}
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
else:
    from .extension import as_v3

    class GNMExtension(ComfyExtension):
        async def get_node_list(self):
            return [as_v3(node, io) for node in NODES]

    async def comfy_entrypoint():
        return GNMExtension()

    __all__ = ["comfy_entrypoint"]
