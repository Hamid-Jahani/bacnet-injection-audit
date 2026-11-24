"""Provenance record attached to every result JSON: software versions, platform,
git commit, config hash and input-data checksums."""
from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.config import PROJECT_ROOT


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:
        pass
    return None


_DATA_CACHE: dict[str, str] = {}


def data_checksums(processed_dir: str | Path) -> dict[str, str]:
    """SHA-256 (first 16 hex) of each processed labeled parquet."""
    out = {}
    for p in sorted(Path(processed_dir).glob("*.labeled.parquet")):
        key = str(p)
        if key not in _DATA_CACHE:
            _DATA_CACHE[key] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        out[p.name] = _DATA_CACHE[key]
    return out


def provenance(cfg: dict) -> dict:
    import numpy, sklearn, torch
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__, "numpy": numpy.__version__,
        "sklearn": sklearn.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": cfg.get("device", "cpu"),
        "git": _git_commit(),
        "config_sha256": cfg.get("_config_sha256"),
        "data": data_checksums(cfg["paths"]["processed_dir"]),
    }
