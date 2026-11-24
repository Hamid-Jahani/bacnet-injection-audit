"""Phase 2: build the windowed feature table from per-packet and per-value parquet.

Dual-horizon design (see README):
  * network / BACnet / physical features  -> per short window (W, stride)
  * timing features                       -> over a trailing K poll-rounds of the
                                             chiller stream, PERIOD-RELATIVE (deviation
                                             from the stream's own nominal round period)
                                             so covert detection keys on the +/-1 s
                                             modulation, not the 2 s-vs-180 s base period.

Feature schema follows the project README (network, BACnet, physical HVAC, timing,
temporal) plus the cross-source physical extras the captured objects provide.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from src.config import load_config, ensure_dir

# Physical features that the README treats as "core"; derived ones are computed below.
FLOW_EPS = 1.0       # CFM below which flow is considered ~zero
POWER_EPS = 0.0      # kWh above which the chiller is considered on
ROUND_GAP_S = 0.5    # gap that starts a new poll round within a controller stream
CAPACITY_SCALE = 500.0  # proxy scale for the thermal capacity-consistency residual


def _to_dt(df: pl.DataFrame, col: str = "time") -> pl.DataFrame:
    return df.with_columns(
        (pl.col(col) * 1000).cast(pl.Int64).cast(pl.Datetime("ms")).alias("dt")
    ).sort("dt")


def _object_map_df(cfg: dict, exclude_roles: tuple[str, ...] = ()) -> pl.DataFrame:
    rows = []
    for role, omap in cfg.get("object_map", {}).items():
        if role in exclude_roles:
            continue
        ip = cfg["controllers"][role]["ip"] if role in cfg["controllers"] else None
        if ip is None:
            continue
        for obj_key, feat in omap.items():
            rows.append({"src": ip, "obj_key": obj_key, "feat": feat})
    return pl.DataFrame(rows)


def _is_covert_file(stem: str, cfg: dict) -> bool:
    for f in cfg["files"]:
        if Path(f["name"]).stem == stem:
            return any(seg.get("type") == "covert" for seg in f.get("segments", []))
    return False


def _network_bacnet(pkts: pl.DataFrame, every: str, period: str, window_s: float) -> pl.DataFrame:
    g = pkts.group_by_dynamic("dt", every=every, period=period, closed="left").agg(
        pl.len().alias("packet_count"),
        pl.col("frame_len").sum().alias("byte_sum"),
        pl.col("frame_len").mean().alias("avg_packet_len"),
        pl.col("src").n_unique().alias("unique_src"),
        pl.col("dst").n_unique().alias("unique_dst"),
        (pl.col("ip_proto") == "6").mean().alias("tcp_ratio"),
        (pl.col("ip_proto") == "17").mean().alias("udp_ratio"),
        pl.col("is_bacnet").sum().alias("bacnet_count"),
        # Count read/write on the REQUEST side only (apdu_type 0); the dissector also
        # populates confirmed_service on the Complex-ACK (apdu_type 3), which would
        # double-count and saturate the ratio. Denominator = confirmed requests.
        ((pl.col("confirmed_service").is_in([12, 14])) & (pl.col("apdu_type") == 0)).sum().alias("read_count"),
        ((pl.col("confirmed_service").is_in([15, 16])) & (pl.col("apdu_type") == 0)).sum().alias("write_count"),
        (pl.col("apdu_type") == 0).sum().alias("req_count"),
    )
    return g.with_columns(
        (pl.col("packet_count") / window_s).alias("packet_rate"),
        (pl.col("byte_sum") / window_s).alias("byte_rate"),
        (pl.col("bacnet_count") / window_s).alias("bacnet_pkt_rate"),
        (pl.col("read_count") / pl.col("req_count").clip(lower_bound=1)).alias("bacnet_read_ratio"),
        (pl.col("write_count") / pl.col("req_count").clip(lower_bound=1)).alias("bacnet_write_ratio"),
        pl.col("write_count").alias("bacnet_write_count"),
    )


def _physical(vals: pl.DataFrame, map_df: pl.DataFrame, every: str, period: str) -> pl.DataFrame:
    v = vals.join(map_df, on=["src", "obj_key"], how="inner")
    long = v.group_by_dynamic("dt", every=every, period=period, closed="left", group_by="feat").agg(
        pl.col("value").mean().alias("vmean")
    )
    wide = long.pivot(on="feat", index="dt", values="vmean")
    div = v.group_by_dynamic("dt", every=every, period=period, closed="left").agg(
        pl.struct(["src", "obj_key"]).n_unique().alias("bacnet_obj_diversity")
    )
    return wide.join(div, on="dt", how="left")


def _add_derived(df: pl.DataFrame) -> pl.DataFrame:
    def col(name):
        return pl.col(name) if name in df.columns else pl.lit(None, dtype=pl.Float64)

    df = df.with_columns(
        (col("chw_return_temp") - col("chw_supply_temp")).alias("delta_t"),
        col("chw_supply_temp").alias("supply_temp"),
        col("chw_return_temp").alias("return_temp"),
    )
    df = df.with_columns(
        (pl.col("delta_t") < 0).cast(pl.Int8).alias("delta_t_negative"),
        col("chw_flow").is_null().cast(pl.Int8).alias("flow_is_missing"),
        (col("power") > POWER_EPS).cast(pl.Int8).alias("chiller_on_derived"),
    )
    # pump<->flow inconsistency: pump reported off but flow present, or pump on but no flow
    pump = col("pump_status")
    flow = col("chw_flow")
    df = df.with_columns(
        (((pump < 0.5) & (flow > FLOW_EPS)) | ((pump >= 0.5) & (flow <= FLOW_EPS)))
        .cast(pl.Int8).alias("pump_flow_violation"),
        (col("cooling_tons") - (flow * pl.col("delta_t").clip(lower_bound=0)) / CAPACITY_SCALE)
        .alias("capacity_check"),
    )
    return df


def _timing(pkts: pl.DataFrame, chiller_ip: str, value_apdu: int,
            window_starts: np.ndarray, window_s: float, k_rounds: int) -> pl.DataFrame:
    """Period-relative timing features over a trailing K chiller poll-rounds."""
    ch = (pkts.filter((pl.col("src") == chiller_ip) & (pl.col("apdu_type") == value_apdu))
          .select("time").sort("time").to_series().to_numpy())
    cols = ["timing_iat_mean", "timing_iat_std", "timing_iat_err_abs", "timing_frac_ge_0p8",
            "timing_p_minus1", "timing_p_plus1", "timing_peak_score", "timing_packet_count"]
    if ch.size < 3:
        out = {c: np.zeros(len(window_starts)) for c in cols}
        out["_ws"] = window_starts
        return pl.DataFrame(out)

    # Collapse packet bursts into round-start times. The chiller's base (median) on-wire
    # round period is ~1.016 s in all covert captures, so a covert "-1 s" symbol implies a
    # ~0.016 s round gap that merges into the previous burst and is NOT observable as a
    # short round period (its catch-up appears as a ~+1 s period); hence timing_p_minus1 is
    # structurally ~0 everywhere and is excluded from the covert direct ground truth, and
    # the resolvable evidence is the +1 s / dispersion features. NOTE: the per-window
    # timing_iat_mean feature is the MEAN of trailing-K round periods and is gap-inflated
    # (~1.2 s in CCA-plaintext); it is not the base period (median, ~1.016 s). Within-capture
    # covert detectability (phase6b) varies strongly by capture because the covert segment's
    # timing features differ from the SAME capture's benign segment by very different
    # amounts (near-identical in plaintext, sharply different in hash), not because of any
    # base-period difference.
    gaps = np.diff(ch)
    round_starts = np.concatenate([[ch[0]], ch[1:][gaps > ROUND_GAP_S]])
    round_periods = np.diff(round_starts)  # aligned to round_starts[1:]

    rows = []
    for ws in window_starts:
        we = ws + window_s
        # trailing K round-periods whose round ends at or before window end
        idx = np.searchsorted(round_starts[1:], we, side="right")
        periods = round_periods[max(0, idx - k_rounds):idx]
        pkt_count = int(np.sum((ch >= ws) & (ch < we)))
        if periods.size < 2:
            rows.append([0, 0, 0, 0, 0, 0, 0, pkt_count])
            continue
        nominal = float(np.median(periods))
        err = np.abs(periods - nominal)
        p_minus1 = float(np.mean(np.abs(periods - (nominal - 1.0)) < 0.5))
        p_plus1 = float(np.mean(np.abs(periods - (nominal + 1.0)) < 0.5))
        rows.append([
            float(np.mean(periods)), float(np.std(periods)), float(np.mean(err)),
            float(np.mean(err >= 0.8)), p_minus1, p_plus1, p_minus1 + p_plus1, pkt_count,
        ])
    out = pl.DataFrame(np.array(rows), schema=cols)
    return out.with_columns(pl.Series("_ws", window_starts))


def _temporal(df: pl.DataFrame) -> pl.DataFrame:
    hour = pl.col("dt").dt.hour() + pl.col("dt").dt.minute() / 60.0
    dow = pl.col("dt").dt.weekday()  # 1..7
    two_pi = 2 * np.pi
    return df.with_columns(
        (two_pi * hour / 24).sin().alias("hour_sin"),
        (two_pi * hour / 24).cos().alias("hour_cos"),
        (two_pi * (dow - 1) / 7).sin().alias("dow_sin"),
        (two_pi * (dow - 1) / 7).cos().alias("dow_cos"),
    )


def build_features(stem: str, cfg: dict) -> pl.DataFrame:
    interim = Path(cfg["paths"]["interim_dir"])
    pkts = _to_dt(pl.read_parquet(interim / f"{stem}.packets.parquet").drop_nulls("time"))
    vals = _to_dt(pl.read_parquet(interim / f"{stem}.values.parquet").drop_nulls("time"))

    w = cfg["windowing"]["window_s"]
    s = cfg["windowing"]["stride_s"]
    every, period = f"{s}s", f"{w}s"

    # In covert files the chiller stream carries dummy/static placeholder values
    # (sim artifact); exclude its physical features and rely on its TIMING channel.
    exclude = ("chiller",) if _is_covert_file(stem, cfg) else ()
    net = _network_bacnet(pkts, every, period, w)
    phys = _physical(vals, _object_map_df(cfg, exclude), every, period)
    feat = net.join(phys, on="dt", how="left")
    feat = _add_derived(feat)
    feat = _temporal(feat).sort("dt")

    # timing over trailing K chiller rounds, joined on window start epoch
    ws_epoch = (feat.select(pl.col("dt").dt.epoch("s")).to_series().to_numpy().astype(float))
    timing = _timing(pkts, cfg["controllers"]["chiller"]["ip"], cfg["bacnet"]["value_apdu_type"],
                     ws_epoch, float(w), cfg["windowing"].get("k_rounds", 20))
    feat = feat.with_columns(pl.col("dt").dt.epoch("s").cast(pl.Float64).alias("_ws"))
    feat = feat.join(timing, on="_ws", how="left")

    feat = feat.with_columns(
        pl.col("_ws").alias("_window_start"),
        (pl.col("_ws") + w).alias("_window_end"),
    )
    drop = [c for c in ["packet_count", "byte_sum", "bacnet_count", "read_count",
                        "write_count", "req_count", "dt", "_ws"] if c in feat.columns]
    return feat.drop(drop)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="rebuild even if the parquet is up-to-date")
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    out_dir = ensure_dir(cfg["paths"]["processed_dir"])
    stem = Path(args.file).stem
    out = out_dir / f"{stem}.features.parquet"
    interim = Path(cfg["paths"]["interim_dir"])
    srcs = [interim / f"{stem}.packets.parquet", interim / f"{stem}.values.parquet"]
    # idempotent: don't rewrite (and thus invalidate the error cache) if already current
    if out.exists() and not args.force and all(s.exists() for s in srcs) and \
            out.stat().st_mtime >= max(s.stat().st_mtime for s in srcs):
        print(f"{stem}: {out.name} up-to-date - skip (use --force to rebuild)")
        return
    feat = build_features(stem, cfg)
    feat.write_parquet(out)
    print(f"{stem}: {feat.height} windows x {feat.width} cols -> {out.name}")
    print("cols:", ", ".join(feat.columns))


if __name__ == "__main__":
    main()
