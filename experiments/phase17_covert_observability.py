"""Phase 17: is the documented covert channel observable in each covert capture?

The dataset paper (Moosavi et al., Data in Brief 57, 2024) describes the covert channel as
"timing discrepancies in data transmission": each update of the chiller controller's
present-values (simulator period 180 s) is moved earlier or later by one second according
to the bits of the hidden message. The client polls every object about once per 1.016 s,
so an update becomes visible as the first poll that returns a changed value.

For every capture, and for the covert and benign segments of the three covert captures
separately, this script reports what that implies on the wire:

  * value updates   - number of chiller update instants (earliest observed change of any
                      chiller object, clustered within 2 s), number of value changes, the
                      update period, and the deviation of each inter-update interval from
                      the segment's median period (share with |dev| >= 0.5 s, share near
                      -1 s and +1 s, robust spread). Intervals longer than 600 s (outages)
                      or outside 0.5-1.5 times the median (restarts) are excluded.
  * poll cadence    - per-object inter-poll interval of the chiller's responses (median,
                      1st/99th percentile, share > 1.05 s); this is the cadence the original
                      round-gap extractor measured, and it carries no covert signal.
  * response latency- chiller response time minus the preceding request to the chiller.
  * window features - share of windows whose timing look-back holds no update interval
                      (placeholder rows), and, for covert captures, the univariate AUC of
                      timing_iat_err_abs and timing_frac_ge_0p8 for covert vs benign
                      windows after dropping windows whose look-back crosses the boundary.

Read with the within-capture results (phase6b): the channel can only be detected where it
is observable as a modulation of update instants.

Run: python -m experiments.phase17_covert_observability
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from src.config import ensure_dir, load_config
from src.eval.stats import auc
from src.features.windowize import MAX_UPDATE_GAP_S, update_events
from src.models.dataset import load_labeled
from src.provenance import provenance

FILES = ["Normal-traffic", "Falsifying-in-chiller", "Modifying-in-chiller",
         "CCA-plaintext", "CCA-hash", "CCA-encryption"]
COVERT = ["CCA-plaintext", "CCA-hash", "CCA-encryption"]
WINDOW_FEATURES = ["timing_iat_err_abs", "timing_frac_ge_0p8"]


def _epoch(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def segments(cfg: dict, stem: str, t0: float, t1: float) -> list[tuple[str, float, float]]:
    for f in cfg["files"]:
        if Path(f["name"]).stem == stem and f.get("segments"):
            out = []
            for s in f["segments"]:
                lab = "covert" if s["type"] == "covert" else "benign"
                out.append((lab, max(t0, _epoch(s["start"])), min(t1 + 1, _epoch(s["end"]))))
            return out
    return [("all", t0, t1 + 1)]


def _q(x: np.ndarray, qs) -> list | None:
    return [round(float(v), 4) for v in np.quantile(x, qs)] if x.size else None


def update_stats(ev: np.ndarray, n_changes: int) -> dict:
    iv = np.diff(ev)
    iv = iv[iv <= MAX_UPDATE_GAP_S]
    out = {"n_update_events": int(ev.size), "n_value_changes": int(n_changes)}
    if iv.size < 2:
        out.update({"observable": False, "n_intervals": int(iv.size)})
        return out
    med = float(np.median(iv))
    iv = iv[(iv > 0.5 * med) & (iv < 1.5 * med)]
    dev = iv - float(np.median(iv))
    mad = float(np.median(np.abs(dev - np.median(dev))))
    out.update({
        "observable": True, "n_intervals": int(iv.size),
        "period_median_s": round(float(np.median(iv)), 4),
        "dev_quantiles_s": dict(zip(["q05", "q25", "q50", "q75", "q95"],
                                    _q(dev, [.05, .25, .5, .75, .95]))),
        "share_abs_dev_ge_0p5": round(float(np.mean(np.abs(dev) >= 0.5)), 4),
        "share_near_minus1": round(float(np.mean(np.abs(dev + 1.0) < 0.5)), 4),
        "share_near_plus1": round(float(np.mean(np.abs(dev - 1.0) < 0.5)), 4),
        "dev_sd_s": round(float(dev.std(ddof=1)), 4),
        "dev_mad_s": round(mad, 4),
    })
    return out


def poll_stats(vals: pl.DataFrame) -> dict:
    g = (vals.sort(["obj_key", "time"])
         .with_columns(pl.col("time").diff().over("obj_key").alias("g"))["g"]
         .drop_nulls().to_numpy())
    g = g[g <= MAX_UPDATE_GAP_S]
    if g.size == 0:
        return {}
    return {"poll_interval_median_s": round(float(np.median(g)), 4),
            "poll_interval_q01_q99_s": _q(g, [.01, .99]),
            "share_poll_interval_gt_1p05": round(float(np.mean(g > 1.05)), 5)}


def latency_stats(req: np.ndarray, ack: np.ndarray) -> dict:
    if req.size == 0 or ack.size == 0:
        return {}
    i = np.searchsorted(req, ack, side="right") - 1
    ok = i >= 0
    lat = (ack[ok] - req[i[ok]]) * 1e3
    lat = lat[lat < 1e3]
    return {"latency_ms_q50_q90_q99": _q(lat, [.5, .9, .99])}


def window_stats(df: pl.DataFrame, lo: float, hi: float) -> dict:
    ws = df["_window_start"].to_numpy()
    m = (ws >= lo) & (ws < hi)
    ctx = df["_timing_ctx_start"].to_numpy()[m]
    return {"n_windows": int(m.sum()),
            "share_placeholder_timing": round(float(np.mean(np.isnan(ctx))), 4) if m.any() else None}


def within_capture_auc(df: pl.DataFrame) -> dict:
    at = df["attack_type"].to_numpy().astype(str)
    ws = df["_window_start"].to_numpy()
    ctx = df["_timing_ctx_start"].to_numpy()
    ok = ~np.isnan(ctx)
    k = np.clip(np.searchsorted(ws, np.where(ok, ctx, 0.0), side="right") - 1, 0, len(at) - 1)
    cross = ok & (at[k] != at)
    m = np.isin(at, ["covert", "normal"]) & ~cross
    y = (at[m] == "covert").astype(np.int8)
    out = {"n_lookback_cross_dropped": int(cross.sum()), "n_covert": int(y.sum()),
           "n_benign": int((1 - y).sum())}
    for c in WINDOW_FEATURES:
        out[f"auc_{c}"] = round(float(auc(y, df[c].to_numpy()[m])), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--captures", nargs="*", default=FILES)
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    interim = Path(cfg["paths"]["interim_dir"])
    proc = cfg["paths"]["processed_dir"]
    ch_ip = cfg["controllers"]["chiller"]["ip"]
    poller = cfg["hosts"]["server_browser"]
    apdu = cfg["bacnet"]["value_apdu_type"]

    out = {"phase": "phase17_covert_observability",
           "definition": ("update instant = earliest observed change of any chiller "
                          "present-value, clustered within 2 s (src/features/windowize.py:"
                          "update_events); deviation = inter-update interval minus the "
                          "segment's median interval"),
           "captures": {}}
    for stem in args.captures:
        pk_path = interim / f"{stem}.packets.parquet"
        if not pk_path.exists():
            continue
        pk = pl.read_parquet(pk_path, columns=["time", "src", "dst", "apdu_type"]).drop_nulls("time")
        va = (pl.read_parquet(interim / f"{stem}.values.parquet",
                              columns=["time", "src", "obj_key", "value"])
              .drop_nulls("time").filter(pl.col("src") == ch_ip))
        req_all = pk.filter((pl.col("src") == poller) & (pl.col("dst") == ch_ip)
                            & (pl.col("apdu_type") == 0))["time"].sort().to_numpy()
        ack_all = pk.filter((pl.col("src") == ch_ip) & (pl.col("apdu_type") == apdu)
                            )["time"].sort().to_numpy()
        t0, t1 = float(pk["time"].min()), float(pk["time"].max())
        df = load_labeled(stem, proc)
        cap = {"segments": {}}
        for lab, lo, hi in segments(cfg, stem, t0, t1):
            vs = va.filter((pl.col("time") >= lo) & (pl.col("time") < hi))
            ev = update_events(vs)
            v = vs.sort(["obj_key", "time"]).with_columns(
                pl.col("value").shift(1).over("obj_key").alias("_p"))
            n_chg = int(v.filter(pl.col("_p").is_not_null() & (pl.col("value") != pl.col("_p"))).height)
            n_obj_chg = int(v.filter(pl.col("_p").is_not_null() & (pl.col("value") != pl.col("_p")))
                            ["obj_key"].n_unique())
            seg = {"start_utc": dt.datetime.fromtimestamp(lo, dt.timezone.utc).isoformat(),
                   "hours": round((hi - lo) / 3600, 3),
                   "n_chiller_objects": int(vs["obj_key"].n_unique()),
                   "n_objects_with_value_changes": n_obj_chg}
            seg.update(update_stats(ev, n_chg))
            seg.update(poll_stats(vs))
            seg.update(latency_stats(req_all[(req_all >= lo) & (req_all < hi)],
                                     ack_all[(ack_all >= lo) & (ack_all < hi)]))
            seg.update(window_stats(df, lo, hi))
            cap["segments"][lab] = seg
        if stem in COVERT:
            cap["within_capture_univariate"] = within_capture_auc(df)
            c, b = cap["segments"].get("covert", {}), cap["segments"].get("benign", {})
            if not c.get("observable") and not b.get("observable"):
                verdict = "unobservable: chiller values never change, no update instant is visible"
            elif c.get("observable") and not b.get("observable"):
                verdict = ("updates occur only in the covert segment: separable by the presence "
                           "of updates, not only by their modulation")
            elif c.get("observable") and b.get("observable"):
                verdict = ("observable modulation: update-interval deviations differ between "
                           "segments")
            else:
                verdict = "updates only in the benign segment"
            cap["verdict"] = verdict
        out["captures"][stem] = cap
        print(f"== {stem}: {cap.get('verdict', '')}")
        for lab, s in cap["segments"].items():
            print(f"   {lab:7s} {s['hours']:6.2f} h  updates {s['n_update_events']:5d} "
                  f"period {s.get('period_median_s', float('nan'))!s:>8}  "
                  f"|dev|>=0.5 {s.get('share_abs_dev_ge_0p5', '-')!s:>6}  "
                  f"poll {s.get('poll_interval_median_s', '-')}  "
                  f"lat {s.get('latency_ms_q50_q90_q99', '-')}  "
                  f"placeholder {s.get('share_placeholder_timing')}")
        if "within_capture_univariate" in cap:
            print("   univariate within-capture AUC:", cap["within_capture_univariate"])

    out["provenance"] = provenance(cfg)
    dst = Path(ensure_dir(cfg["paths"]["results_dir"])) / "phase17_covert_observability.json"
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {dst}")


if __name__ == "__main__":
    main()
