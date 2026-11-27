"""Configuration loading and path resolution.

Every path in configs/*.yaml is either absolute or relative to the repository root.
Two environment variables relocate the large artefacts without editing the config:

    BACNET_DATA_DIR     replaces the leading "data/" of raw_dir, interim_dir, processed_dir
    BACNET_RESULTS_DIR  replaces results_dir
    BACNET_DEVICE       overrides the torch device ("cpu" is canonical)

Wireshark tools named without a path are looked up on PATH and then at the default
Windows install location.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
_WIRESHARK_DEFAULT = Path("C:/Program Files/Wireshark")


def _resolve(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else (PROJECT_ROOT / path).resolve())


def _tool(name: str) -> str:
    if Path(name).is_absolute():
        return name
    hit = shutil.which(name)
    if hit:
        return hit
    cand = _WIRESHARK_DEFAULT / f"{name}.exe"
    return str(cand) if cand.exists() else name


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p = cfg["paths"]
    data_dir = os.environ.get("BACNET_DATA_DIR")
    for key in ("raw_dir", "interim_dir", "processed_dir"):
        val = p[key]
        if data_dir and not Path(val).is_absolute() and Path(val).parts[:1] == ("data",):
            val = str(Path(data_dir, *Path(val).parts[1:]))
        p[key] = _resolve(val)
    p["results_dir"] = _resolve(os.environ.get("BACNET_RESULTS_DIR", p["results_dir"]))
    for tool in ("tshark", "editcap"):
        if tool in p:
            p[tool] = _tool(p[tool])
    cfg["device"] = os.environ.get("BACNET_DEVICE", cfg.get("device", "cpu"))
    cfg["_config_path"] = str(Path(path).resolve())
    cfg["_config_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return cfg


def results_path(name: str, config: str | Path | None = None) -> str:
    """Default location of a result file, <results_dir>/<name> (honours BACNET_RESULTS_DIR)."""
    cfg = load_config(config) if config else load_config()
    return str(Path(cfg["paths"]["results_dir"]) / name)


def get_device(cfg: dict | None = None) -> str:
    """Torch device for training and scoring ("cpu" unless overridden)."""
    dev = os.environ.get("BACNET_DEVICE") or (cfg or {}).get("device", "cpu")
    if dev == "cuda":
        import torch
        if not torch.cuda.is_available():
            return "cpu"
    return dev


def resolve_pcap(name: str, raw_dir: str | Path) -> Path:
    """Return the absolute path to a pcap in raw_dir."""
    direct = Path(raw_dir) / name
    if direct.exists():
        return direct
    raise FileNotFoundError(f"pcap not found: {direct}")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
