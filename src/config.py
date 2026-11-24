"""Configuration loading and dataset-path resolution.

The raw dataset's parent folder name carries a leading zero-width character, so we
resolve pcap files by globbing rather than by literal path joining.
"""
from __future__ import annotations

from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_pcap(name: str, raw_dir: str | Path) -> Path:
    """Return the absolute path to a pcap, tolerating the zero-width-char folder."""
    direct = Path(raw_dir) / name
    if direct.exists():
        return direct
    hits = list(PROJECT_ROOT.rglob(name))
    if not hits:
        raise FileNotFoundError(f"pcap not found: {name} (searched under {PROJECT_ROOT})")
    return hits[0]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
