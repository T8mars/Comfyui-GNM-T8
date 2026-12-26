"""GNM for ComfyUI. Node discovery must not import the inference stack."""

__version__ = "1.5.0"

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
