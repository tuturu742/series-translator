"""Small shared helpers: atomic writes and fingerprints."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

_SAMPLE = 1 << 20


def atomic_write_text(path: Path, text: str) -> None:
    """Replace `path` in one step, so a crash never leaves half a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def hash_json(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def fingerprint_file(path: Path) -> str:
    """Content fingerprint from size plus the first and last MiB.

    Hashing whole episodes would read tens of gigabytes on every scan. Modification time is
    left out on purpose: copying or touching a file must not invalidate hours of GPU work.
    """
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(_SAMPLE))
        if size > 2 * _SAMPLE:
            f.seek(-_SAMPLE, os.SEEK_END)
        h.update(f.read(_SAMPLE))
    return h.hexdigest()
