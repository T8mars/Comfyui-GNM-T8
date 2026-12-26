"""Desktop view labels and backwards-compatible rendering entry points."""
import os

from gnmstudio.render_queue import _available_mib, choose as _choose, ordered


def choose(engine, api, count, view, pixels, source_pixels, supersample):
    kind = {"白模": "clay", "叠加": "overlay"}.get(view)
    return _choose(engine, api, count, kind, pixels, source_pixels, supersample,
                   memory=_available_mib)
