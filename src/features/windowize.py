"""Phase 2: build the windowed feature table from per-packet and per-value parquet.

Dual-horizon design (see README):
  * network / BACnet / physical features  -> per short window (W, stride)
  * timing features                       -> over the trailing K value-UPDATE intervals of
                                             the chiller controller, PERIOD-RELATIVE
                                             (deviation from the stream's own nominal update
                                             period), so covert detection keys on the
                                             +/-1 s modulation of the update instants, not
                                             on the 180 s / 10 s base period. (The 1.016 s
                                             polling cadence of the client carries no
                                             covert signal: it is identical in covert and
                                             benign segments.)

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
UPDATE_MERGE_S = 2.0     # value changes closer than this belong to one controller update
MAX_UPDATE_GAP_S = 600.0  # an inter-update interval longer than this is an outage, not a period
LOOKBACK_MAX_S = 3600.0   # timing look-back horizon (20 updates at the 180 s chiller period)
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


TIMING_FEATURES = ["timing_iat_mean", "timing_iat_std", "timing_iat_err_abs",
                   "timing_frac_ge_0p8", "timing_p_minus1", "timing_p_plus1",
                   "timing_peak_score", "timing_packet_count"]


def update_events(chiller_vals: pl.DataFrame, merge_s: float = UPDATE_MERGE_S) -> np.ndarray:
    """Instants at which the chiller controller published new present-values.

    The dataset's controller simulator writes all of its present-values once per update
    period (180 s for the chiller; 10 s in the covert segment of CCA-encryption), and the
    covert channel shifts each update instant by -1 s or +1 s per message bit (Moosavi et
    al., Data in Brief 57, 2024). The polling client reads every object about once per
    1.016 s, so an update is observed as the first poll that returns a changed value. The
    event time is the EARLIEST observed change of any chiller object, clustered within
    `merge_s`; with ~12 objects polled per 1.016 s round this resolves an update instant to
    roughly 0.1 s. Unchanged values (NaN == NaN included) are not changes.
    """
    if chiller_vals.height < 2:
        return np.zeros(0)
    v = (chiller_vals.select("time", "obj_key", "value").sort(["obj_key", "time"])
         .with_columns(pl.col("value").shift(1).over("obj_key").alias("_prev"),
                       pl.col("obj_key").shift(1).alias("_pk")))
    changed = v.filter(
        (pl.col("_pk") == pl.col("obj_key")) & pl.col("_prev").is_not_null() &
        ~((pl.col("value") == pl.col("_prev")) |
          (pl.col("value").is_nan() & pl.col("_prev").is_nan())))
    t = np.sort(changed["time"].to_numpy())
    if t.size == 0:
        return t
    return t[np.r_[True, np.diff(t) > merge_s]]


def _timing(pkts: pl.DataFrame, chiller_vals: pl.DataFrame, chiller_ip: str,
            value_apdu: int, window_starts: np.ndarray, window_s: float,
            k_rounds: int) -> pl.DataFrame:
    """Period-relative timing of the chiller's value-update instants, over the trailing
    `k_rounds` update intervals that end inside the window's look-back horizon.

    For each window ending at `we`, the look-back holds the last K inter-update intervals
    that (i) end at or before `we`, (ii) end after `we - LOOKBACK_MAX_S`, and (iii) are not
    outages (an interval longer than MAX_UPDATE_GAP_S is a capture gap, not a period);
    intervals outside 0.5-1.5 times their look-back median (restarts, missed updates) are
    dropped as well. The nominal period is the median of those intervals, so every feature is relative to
    the stream's own base period (180 s or 10 s), and a covert +/-1 s symbol appears as an
    interval about one second off the nominal. With fewer than two intervals in the
    look-back (no updates, e.g. a stream whose values never change), the timing features
    are 0 and `_timing_ctx_start` is NaN. `_timing_ctx_start` (metadata, not a feature) is
    the start time of the earliest interval used, so analyses can drop windows whose
    look-back reaches into another labelled segment. `timing_packet_count` is the number of
    chiller value responses on the wire inside the window itself.
    """
    ch_pk = (pkts.filter((pl.col("src") == chiller_ip) & (pl.col("apdu_type") == value_apdu))
             .select("time").sort("time").to_series().to_numpy())
    ev = update_events(chiller_vals)
    iv = np.diff(ev)                       # interval i spans ev[i] -> ev[i+1]
    ok = iv <= MAX_UPDATE_GAP_S
    iv_end, iv_start, iv = ev[1:][ok], ev[:-1][ok], iv[ok]

    rows, ctx = [], []
    lo_pk = np.searchsorted(ch_pk, window_starts, side="left")
    hi_pk = np.searchsorted(ch_pk, window_starts + window_s, side="left")
    hi_iv = np.searchsorted(iv_end, window_starts + window_s, side="right")
    lo_iv = np.searchsorted(iv_end, window_starts + window_s - LOOKBACK_MAX_S, side="right")
    for j in range(len(window_starts)):
        a = max(lo_iv[j], hi_iv[j] - k_rounds)
        periods = iv[a:hi_iv[j]]
        if periods.size:
            # an interval far from the local median is a restart or a missed update (e.g.
            # the first update after a capture gap), not a period: drop it
            med = float(np.median(periods))
            periods = periods[(periods > 0.5 * med) & (periods < 1.5 * med)]
        pkt_count = int(hi_pk[j] - lo_pk[j])
        if periods.size < 2:
            rows.append([0, 0, 0, 0, 0, 0, 0, pkt_count])
            ctx.append(np.nan)
            continue
        nominal = float(np.median(periods))
        err = np.abs(periods - nominal)
        p_minus1 = float(np.mean(np.abs(periods - (nominal - 1.0)) < 0.5))
        p_plus1 = float(np.mean(np.abs(periods - (nominal + 1.0)) < 0.5))
        rows.append([
            float(np.mean(periods)), float(np.std(periods)), float(np.mean(err)),
            float(np.mean(err >= 0.8)), p_minus1, p_plus1, p_minus1 + p_plus1, pkt_count,
        ])
        ctx.append(float(iv_start[a]))
    out = pl.DataFrame(np.array(rows, dtype=float).reshape(-1, len(TIMING_FEATURES)),
                       schema=TIMING_FEATURES)
    return out.with_columns(pl.Series("_timing_ctx_start", np.array(ctx, dtype=float)),
                            pl.Series("_ws", window_starts))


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
    chiller_ip = cfg["controllers"]["chiller"]["ip"]
    timing = _timing(pkts, vals.filter(pl.col("src") == chiller_ip), chiller_ip,
                     cfg["bacnet"]["value_apdu_type"], ws_epoch, float(w),
                     cfg["windowing"].get("k_rounds", 20))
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
