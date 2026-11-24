"""Phase 2: per-window ground-truth labels from Data-in-Brief Table 3 time ranges.

A window is labeled by which file/segment its start timestamp (UTC epoch) falls in.
Whole-file pcaps (Normal/Falsifying/Modifying) get a single type; the covert-channel
files alternate covert vs normal segments.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from src.config import load_config, ensure_dir

ATTACK_CODE = {"normal": 0, "falsifying": 1, "modifying": 2, "covert": 3}


def _iso_epoch(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=timezone.utc).timestamp()


def _file_entry(stem: str, cfg: dict) -> dict:
    for f in cfg["files"]:
        if Path(f["name"]).stem == stem:
            return f
    raise KeyError(f"no file config entry for {stem}")


def label_features(stem: str, cfg: dict) -> pl.DataFrame:
    proc = Path(cfg["paths"]["processed_dir"])
    feat = pl.read_parquet(proc / f"{stem}.features.parquet")
    entry = _file_entry(stem, cfg)

    ws = pl.col("_window_start")
    if "attack" in entry:
        atype = entry["attack"]
        feat = feat.with_columns(
            pl.lit(atype).alias("attack_type"),
            pl.lit(ATTACK_CODE[atype]).alias("attack_code"),
        )
    else:  # segmented (covert files)
        expr = pl.lit("normal")  # default outside listed segments
        for seg in entry["segments"]:
            in_seg = (ws >= _iso_epoch(seg["start"])) & (ws < _iso_epoch(seg["end"]))
            expr = pl.when(in_seg).then(pl.lit(seg["type"])).otherwise(expr)
        feat = feat.with_columns(expr.alias("attack_type"))
        feat = feat.with_columns(
            pl.col("attack_type").replace_strict(ATTACK_CODE, default=0).alias("attack_code")
        )
    feat = feat.with_columns((pl.col("attack_code") > 0).cast(pl.Int8).alias("is_attack"))
    return feat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="relabel even if the parquet is up-to-date")
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    out_dir = ensure_dir(cfg["paths"]["processed_dir"])
    stem = Path(args.file).stem
    out = out_dir / f"{stem}.labeled.parquet"
    src = out_dir / f"{stem}.features.parquet"
    # idempotent: don't rewrite (and thus invalidate the error cache) if already current
    if out.exists() and not args.force and src.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        print(f"{stem}: {out.name} up-to-date - skip (use --force to relabel)")
        return
    df = label_features(stem, cfg)
    df.write_parquet(out)
    counts = df.group_by("attack_type").len().sort("attack_type")
    print(f"{stem}: {df.height} windows -> {out.name}")
    print(counts)


if __name__ == "__main__":
    main()
