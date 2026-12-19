"""Publish a complete JSON document once, on a filesystem with hard links."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def source_inventory(sources):
    """Identify the complete set of source digests behind an archived measurement."""
    raw = json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def write_record(path, data):
    """Leave the final path absent until the data has been flushed. Never replace a run."""
    path = Path(path)
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    # Keep the temporary file in the destination directory for an atomic
    # create-if-absent. A process failure can leave only a hidden .tmp file
    # before linking, or a second name for a complete file after linking.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    if hasattr(os, "O_DIRECTORY"):
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
