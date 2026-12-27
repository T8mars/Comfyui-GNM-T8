"""File operations shared by the engine and Studio on Python 3.10+."""
import os
import stat

try:
    from hashlib import file_digest
except ImportError:  # Python 3.10. All callers supply readable binary files.
    import hashlib

    def file_digest(stream, algorithm):
        h = hashlib.new(algorithm)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h


def is_junction(entry):
    """Accept a Path or DirEntry. Never follow a directory reparse point."""
    if os.name != "nt":
        return False
    if hasattr(entry, "is_junction"):
        return entry.is_junction()
    info = entry.stat(follow_symlinks=False)
    return bool(info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
