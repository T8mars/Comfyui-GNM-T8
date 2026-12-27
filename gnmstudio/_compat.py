"""Public typing and enum backports used by the private GNM source subset.

Keep the host's enum and typing modules untouched, including when several
different custom nodes share a single interpreter.
"""
import sys

if sys.version_info >= (3, 11):
    from enum import StrEnum
    from typing import Never, Self, dataclass_transform
else:
    from backports.strenum import StrEnum
    from typing_extensions import Never, Self, dataclass_transform

if sys.version_info >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

__all__ = ["Never", "Self", "StrEnum", "dataclass_transform", "override"]
