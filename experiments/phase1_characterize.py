"""Phase 1 characterization: verify the object->feature map and per-controller timing.

Reads the interim packets/values parquet for one pcap and reports:
  * per (src, object) present-value statistics  -> sanity-check the object_map
  * per-controller inter-arrival of value-bearing packets -> resolve the
    2 s vs 180 s base-period confound before trusting covert-detection features.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from src.config import load_config, ensure_dir


def characterize(stem: str, cfg: dict) -> None:
    interim = Path(cfg["paths"]["interim_dir"])
    vals = pl.read_parquet(interim / f"{stem}.values.parquet")
    pkts = pl.read_parquet(interim / f"{stem}.packets.parquet")

    ip2role = {c["ip"]: name for name, c in cfg["controllers"].items()}

    print(f"\n===== {stem}: object present-value statistics =====")
    stats = (
        vals.group_by(["src", "obj_key"])
        .agg(
            pl.len().alias("n"),
            pl.col("value").mean().round(3).alias("mean"),
            pl.col("value").min().alias("min"),
            pl.col("value").max().alias("max"),
        )
        .sort(["src", "obj_key"])
    )
    for row in stats.iter_rows(named=True):
        role = ip2role.get(row["src"], "?")
        feat = cfg.get("object_map", {}).get(role, {}).get(row["obj_key"], "")
        print(f"  {role:8s} {row['src']:16s} obj={row['obj_key']:7s} n={row['n']:6d} "
              f"mean={row['mean']} min={row['min']} max={row['max']}  {feat}")

    print(f"\n===== {stem}: per-controller inter-arrival of value packets (apdu_type==3) =====")
    pv = pkts.filter(pl.col("apdu_type") == cfg["bacnet"]["value_apdu_type"]).sort("time")
    for ip, role in ip2role.items():
        s = pv.filter(pl.col("src") == ip).select("time").to_series()
        if s.len() < 3:
            print(f"  {role:8s} {ip:16s} value-packets={s.len()} (insufficient)")
            continue
        iat = s.diff().drop_nulls()
        print(f"  {role:8s} {ip:16s} value-packets={s.len():6d} "
              f"iat_median={iat.median():.3f}s iat_mean={iat.mean():.3f}s "
              f"iat_p10={iat.quantile(0.1):.3f} iat_p90={iat.quantile(0.9):.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    ensure_dir(cfg["paths"]["results_dir"])
    characterize(Path(args.file).stem, cfg)


if __name__ == "__main__":
    main()
