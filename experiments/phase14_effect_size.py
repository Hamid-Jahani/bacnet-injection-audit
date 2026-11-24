"""Phase 14: how large is each injection at the source? (R2.2)

A saturated benchmark (every detector at ROC-AUC 1.000) is either a protocol problem or
simply a large-effect attack. This script measures the size of every injected
perturbation in units fixed by the benign TRAIN block of the Normal capture, so the two
readings can be told apart:

  * the shift of each tampered feature in benign sigma units: the benign-train SD used
    by the scaler (raw and post-clip), the SD on benign chiller-on windows, and the
    conditional SD 1/sqrt(P_jj) (what the rest of the window predicts for the feature);
  * the Mahalanobis displacement D_i = sqrt(d_i' P d_i) of each injected window from its
    own benign original (P = Ledoit-Wolf precision of the standardized benign train),
    with the Gaussian-oracle AUC Phi(D/sqrt 2) as a reference scale;

for every attack x severity of the phase-8 grid x seed, on exactly the windows phase 8
scores (within-block test windows; chiller-on only for the physical attacks; the same
injection draws, since `inject` is called with the same rng sequence).

Benign reference scales (what "large" means here): D between benign test windows and
their lag-k neighbours, D of benign windows from the train mean, and the same tool applied
to genuine covert vs benign windows within each covert capture and to the cross-capture
benign shift (each covert capture's benign segment vs the Normal train block).

AUC is related to D per detector: PCA / IsolationForest / OC-SVM / Dense-AE (refit per
seed on the benign train block) and the published TCN-AE are scored on the same
injected windows, and each detector's s@0.9 (from these curves, and from
results/phase8_doseresponse.json and phase8_doseresponse_fixedmodel.json when present)
is converted into D units. Run it after phase 8 if those conversions are wanted.

Run: python -m experiments.phase14_effect_size [--seeds 42 1] [--grid ...]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from src.config import ensure_dir, get_device, load_config
from src.eval import effect_size as es
from src.eval.heldout import (ATTACKS, COVERT_CAPTURES, TIMING_COLS, covert_timing_pool,
                              inject, normal_raw)
from src.eval.runner import load_model, load_split, partition_errors
from src.eval.scores import ScoreLog
from src.eval.stats import auc, seed_tci
from src.features.groups import DERIVED, calendar, placeholder
from src.models.baselines import all_detectors
from src.models.dataset import block_sequences_indexed, load_labeled, to_matrix
from src.models.train import fit_tcn, seed_everything
from src.provenance import provenance

try:   # the phase-8 severity grid, read from phase 8 itself so the two never drift apart
    from experiments.phase8_doseresponse import DEFAULT_GRID as _P8_GRID
    PHASE8_GRID = [float(s) for s in _P8_GRID]
except Exception:  # noqa: BLE001  (phase 8 not importable: its grid as of the revision)
    PHASE8_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
TARGET_AUC = 0.9
NORMAL = "Normal-traffic"   # every scored window (window_idx) is a window of this capture
LAGS = [1, 2, 4, 8, 16, 32]
DETECTORS = ["PCA", "IsolationForest", "OCSVM", "DenseAE", "TCN-AE"]
PHYSICAL = ("falsifying", "modifying")


# =============================================================================== context
def chiller_on(X_raw: np.ndarray, ix: dict) -> np.ndarray:
    """Chiller running = power present and > 0 (the phase-8 rule)."""
    p = X_raw[:, ix["power"]]
    return (~np.isnan(p)) & (p > 0)


@dataclass
class Context:
    cfg: dict
    columns: list
    ix: dict
    scaler: object
    model: object
    L: int
    train_idx: np.ndarray
    calib_idx: np.ndarray
    test_idx: np.ndarray
    X_raw: np.ndarray          # Normal capture, raw features (NaN = missing)
    Z: np.ndarray              # standardized + clipped, as every detector sees it
    t: np.ndarray              # window start (epoch s)
    on_all: np.ndarray         # chiller running, per Normal window
    widx: np.ndarray           # the scored windows: within-block test windows (phase-8 set)
    on: np.ndarray             # chiller running, per scored window
    P: np.ndarray              # LW precision of Z[train]
    lw: dict
    mu: np.ndarray             # mean of Z[train]
    cond_sigma: np.ndarray
    P_on: np.ndarray           # LW precision of Z[train & chiller on]
    lw_on: dict
    nd_idx: np.ndarray         # columns that are NOT derived from other columns
    P_nd: np.ndarray           # LW precision of Z[train][:, nd_idx]
    cond_sigma_nd: np.ndarray  # 1/sqrt(P_nd_jj) mapped to full width (NaN for derived)
    sigma_on: np.ndarray       # raw SD on benign-train chiller-on windows
    extra: dict = field(default_factory=dict)

    def rows(self, attack: str) -> np.ndarray:
        """Scored windows for an attack family (physical attacks need a running chiller)."""
        return self.widx[self.on] if attack in PHYSICAL else self.widx

    def mask(self, attack: str) -> np.ndarray:
        return self.on if attack in PHYSICAL else np.ones(len(self.widx), bool)


def load_context(cfg: dict) -> Context:
    model, scaler, columns = load_model(cfg)
    ix = {c: i for i, c in enumerate(columns)}
    split = load_split(cfg)
    train_idx = np.array(split["train"]); test_idx = np.array(split["test"])
    calib_idx = np.array(split.get("calib", split.get("calibrate", [])))
    L = cfg["model"]["seq_len"]
    X_raw = normal_raw(cfg, columns)
    Z = scaler.transform(X_raw)
    df = load_labeled("Normal-traffic", cfg["paths"]["processed_dir"])
    t = df["_window_start"].cast(pl.Float64).to_numpy()
    on_all = chiller_on(X_raw, ix)
    _, widx = block_sequences_indexed(Z, test_idx, L)
    P, lw = es.lw_precision(Z[train_idx])
    lw["zero_var_features"] = [columns[j] for j in lw.pop("zero_var_idx")]
    tr_on = train_idx[on_all[train_idx]]
    P_on, lw_on = es.lw_precision(Z[tr_on])
    lw_on["zero_var_features"] = [columns[j] for j in lw_on.pop("zero_var_idx")]
    # The derived columns include exact copies (supply_temp = chw_supply_temp) and exact
    # functions (delta_t) of the physical channels, so the conditional SD of a physical
    # channel given ALL columns is set by the shrinkage alone. The non-derived metric
    # conditions only on the measured channels.
    # timing_peak_score = p_minus1 + p_plus1 (windowize._timing) is derived in the same sense
    derived = set(DERIVED) | {"timing_peak_score"}
    nd_idx = np.array([j for j, c in enumerate(columns) if c not in derived])
    P_nd, _ = es.lw_precision(Z[train_idx][:, nd_idx])
    cs_nd = np.full(len(columns), np.nan)
    cs_nd[nd_idx] = es.conditional_sigma(P_nd)
    return Context(cfg=cfg, columns=columns, ix=ix, scaler=scaler, model=model, L=L,
                   train_idx=train_idx, calib_idx=calib_idx, test_idx=test_idx,
                   X_raw=X_raw, Z=Z, t=t, on_all=on_all, widx=widx, on=on_all[widx],
                   P=P, lw=lw, mu=Z[train_idx].mean(0), cond_sigma=es.conditional_sigma(P),
                   P_on=P_on, lw_on=lw_on, nd_idx=nd_idx, P_nd=P_nd, cond_sigma_nd=cs_nd,
                   sigma_on=es.reference_sigma(scaler, X_raw[tr_on]))


class Scorer:
    """The five detectors fitted on the benign train block for one seed. `score(Zm)`
    returns each detector's score on ctx.widx of a (perturbed) standardized Normal
    matrix; the TCN-AE context stays within the test blocks (partition_errors), as in
    phase 8. Baselines are refit per seed (PCA and OC-SVM are deterministic; IF and the
    Dense-AE vary); the TCN-AE is the published model unless retrain=True."""

    def __init__(self, ctx: Context, seed: int, retrain: bool = False):
        self.ctx, self.seed = ctx, seed
        seed_everything(seed)
        self.dets = all_detectors(seed)
        for d in self.dets.values():
            d.fit(ctx.Z[ctx.train_idx])
        if retrain:
            if len(ctx.calib_idx) == 0:
                raise ValueError("split.json has no calibration block; cannot retrain")
            self.tcn = fit_tcn(ctx.Z, ctx.train_idx, ctx.calib_idx, ctx.cfg["model"], seed,
                               device=get_device(ctx.cfg))
        else:
            self.tcn = ctx.model
        self.neg = self.score(ctx.Z)

    def score(self, Zm: np.ndarray) -> dict:
        w = self.ctx.widx
        out = {n: np.asarray(d.score(Zm[w]), float) for n, d in self.dets.items()}
        E, last = partition_errors(Zm, self.tcn, self.ctx.test_idx, self.ctx.L)
        if not np.array_equal(last, w):
            raise RuntimeError("TCN-AE scored windows differ from the baseline windows")
        out["TCN-AE"] = E.sum(1)
        return out


def paired_auc(neg: np.ndarray, pos: np.ndarray, mask: np.ndarray) -> float:
    n, p = neg[mask], pos[mask]
    return auc(np.r_[np.zeros(len(n)), np.ones(len(p))], np.r_[n, p])


def log_pair(log: ScoreLog, scorer: Scorer, pos: dict, mask: np.ndarray,
             capture: str = NORMAL, **keys) -> None:
    """`capture` is the capture the scored windows belong to (always the Normal capture
    here, as in phase 8); the source of transplanted rows goes in `protocol`."""
    w = scorer.ctx.widx[mask]
    for d in pos:
        n, p = scorer.neg[d][mask], pos[d][mask]
        log.add(detector=d, y=np.r_[np.zeros(len(n)), np.ones(len(p))], score=np.r_[n, p],
                window_idx=np.r_[w, w], seed=scorer.seed, capture=capture, **keys)


def tampered_features(cfg: dict, attack: str, columns: list) -> tuple[list, list]:
    """(direct, all modified) feature names of an attack, as the injector writes them."""
    gt = cfg.get("attack_ground_truth", {}).get(attack, {})
    if attack == "covert":
        direct = [c for c in TIMING_COLS if c in columns]
        return direct, direct
    direct = [c for c in gt.get("direct", []) if c in columns]
    alls = direct + [c for c in gt.get("indirect", []) if c in columns and c not in direct]
    return direct, alls


def r4(x):
    """Round for JSON; None for missing or non-finite values (JSON has no NaN)."""
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def seed_mean(v) -> float | None:
    v = [x for x in v if x is not None and not np.isnan(x)]
    return round(float(np.mean(v)), 4) if v else None


# ======================================================================== sub-analyses
def shift_units(ctx: Context, X_orig: np.ndarray, X_inj: np.ndarray, fidx: list) -> dict:
    sh = es.standardized_shift(X_orig, X_inj, ctx.scaler, fidx, ctx.sigma_on)
    cs, cs_nd = ctx.cond_sigma[fidx], ctx.cond_sigma_nd[fidx]
    return {"sigma_train_raw": sh["raw"], "sigma_train_clipped": sh["clipped"],
            "sigma_chiller_on": sh["ref"], "conditional": sh["clipped"] / cs,
            "conditional_raw": sh["raw"] / cs,
            "conditional_nonderived": sh["clipped"] / cs_nd}


def benign_support(ctx: Context, feats: list) -> dict:
    """How much benign variation each tampered feature has (zero support = constant)."""
    out = {}
    tr, X = ctx.train_idx, es.impute(ctx.scaler, ctx.X_raw)
    tr_on = tr[ctx.on_all[tr]]
    for f in feats:
        j = ctx.ix[f]
        col_tr, col_on = X[tr, j], X[tr_on, j]
        vals, cnt = np.unique(col_tr, return_counts=True)
        out[f] = {"train_sd": r4(col_tr.std()), "scaler_sd": r4(ctx.scaler.std[j]),
                  "scaler_sd_floored": bool(abs(ctx.scaler.std[j] - 1.0) < 1e-12 and col_tr.std() < 1e-8),
                  "chiller_on_sd": r4(col_on.std()), "n_distinct_train": int(len(vals)),
                  "frac_nonmodal_train": r4(1 - cnt.max() / cnt.sum()),
                  "conditional_sigma": r4(ctx.cond_sigma[j]),
                  "conditional_sigma_nonderived": r4(ctx.cond_sigma_nd[j])
                  if not np.isnan(ctx.cond_sigma_nd[j]) else None,
                  "min_train": r4(col_tr.min()), "max_train": r4(col_tr.max()),
                  "min_chiller_on": r4(col_on.min()) if len(col_on) else None,
                  "max_chiller_on": r4(col_on.max()) if len(col_on) else None}
    # the modifying signature in benign data: pump off while the chiller runs, and the
    # derived pump/flow violation, counted over EVERY Normal window (all partitions)
    raw = ctx.X_raw
    extra = {"n_windows": int(len(raw)), "n_chiller_on": int(ctx.on_all.sum())}
    for p in ("pump_status", "condenser_pump_status"):
        if p in ctx.ix:
            v = raw[:, ctx.ix[p]]
            extra[f"{p}_off_while_chiller_on"] = int(np.sum(ctx.on_all & (v < 0.5)))
            extra[f"{p}_partial_while_chiller_on"] = int(np.sum(ctx.on_all & (v > 0) & (v < 1)))
    if "pump_flow_violation" in ctx.ix:
        v = raw[:, ctx.ix["pump_flow_violation"]]
        extra["pump_flow_violation_nonzero"] = int(np.nansum(v > 0))
        extra["pump_flow_violation_nonzero_chiller_on"] = int(np.nansum((v > 0) & ctx.on_all))
    if "delta_t_negative" in ctx.ix:
        v = raw[:, ctx.ix["delta_t_negative"]]
        extra["delta_t_negative_nonzero_chiller_on"] = int(np.nansum((v > 0) & ctx.on_all))
    return {"features": out, "counts": extra}


def lag_reference(ctx: Context, lags: list[int]) -> dict:
    """D between each scored benign test window and the window k positions earlier,
    kept only when the two are exactly k strides apart in time (capture gaps excluded)."""
    stride = float(ctx.cfg["windowing"]["stride_s"])
    out = {}
    for k in lags:
        i = ctx.widx[ctx.widx - k >= 0]
        j = i - k
        ok = np.abs((ctx.t[i] - ctx.t[j]) - k * stride) < 0.5
        D = es.mahalanobis_displacement(ctx.Z[j[ok]], ctx.Z[i[ok]], ctx.P)
        on = ctx.on_all[i[ok]] & ctx.on_all[j[ok]]
        out[str(k)] = {"n_pairs": int(len(i)), "n_time_consistent": int(ok.sum()),
                       "all": es.summarize(D), "chiller_on": es.summarize(D[on])}
    return out


def from_mean_reference(ctx: Context) -> dict:
    D = lambda idx: es.mahalanobis_from(ctx.Z[idx], ctx.mu, ctx.P)  # noqa: E731
    w_on = ctx.widx[ctx.on]
    return {"train_in_sample": es.summarize(D(ctx.train_idx)),
            "calib": es.summarize(D(ctx.calib_idx)) if len(ctx.calib_idx) else None,
            "test_scored": es.summarize(D(ctx.widx)),
            "test_scored_chiller_on": es.summarize(D(w_on))}


def covert_capture_analysis(ctx: Context, seeds: list[int]) -> dict:
    """Mahalanobis view of (i) genuine covert vs benign windows within each covert capture
    and (ii) each covert capture's benign segment vs the Normal train block."""
    cols = ctx.columns
    T = [ctx.ix[c] for c in TIMING_COLS if c in ctx.ix]
    groups = {"timing5": T, "calendar": [ctx.ix[c] for c in calendar(cols)],
              "placeholder": [ctx.ix[c] for c in placeholder(cols)]}
    used = set(sum(groups.values(), []))
    groups["rest"] = [j for j in range(len(cols)) if j not in used]
    out = {}
    for stem in COVERT_CAPTURES:
        p = Path(ctx.cfg["paths"]["processed_dir"]) / f"{stem}.labeled.parquet"
        if not p.exists():
            continue
        df = load_labeled(stem, ctx.cfg["paths"]["processed_dir"])
        cov = ctx.scaler.transform(to_matrix(df.filter(pl.col("attack_type") == "covert"), cols))
        ben = ctx.scaler.transform(to_matrix(df.filter(pl.col("attack_type") == "normal"), cols))
        if len(cov) < 2 or len(ben) < 2:
            continue
        PT = ctx.P[np.ix_(T, T)]
        P_own, lw_own = es.lw_precision(ben[:, T])
        rp_cov, rp_ben = [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            a = rng.integers(0, len(ben), size=len(cov))
            rp_cov.append(es.summarize(es.quad_form(cov[:, T] - ben[a][:, T], PT))["median"])
            b1 = rng.integers(0, len(ben), size=len(ben))
            b2 = (b1 + rng.integers(1, len(ben), size=len(ben))) % len(ben)   # distinct partner
            rp_ben.append(es.summarize(es.quad_form(ben[b1][:, T] - ben[b2][:, T], PT))["median"])
        Ztr = ctx.Z[ctx.train_idx]
        out[stem] = {
            "n_covert": int(len(cov)), "n_benign": int(len(ben)),
            "within_capture_timing": {
                "class_mean_D_normal_metric": r4(es.class_mean_D(ben, cov, ctx.P, T)),
                "class_mean_D_own_benign_metric": r4(es.class_mean_D(ben[:, T], cov[:, T], P_own)),
                "own_benign_lw_shrinkage": r4(lw_own["shrinkage"]),
                "oracle_auc_class_mean_normal_metric":
                    r4(es.gaussian_oracle_auc(es.class_mean_D(ben, cov, ctx.P, T))),
                "random_pair_D_median": {"covert_vs_benign": rp_cov, "benign_vs_benign": rp_ben,
                                         "seeds": seeds}},
            "within_capture_full_space": {
                "class_mean_D": r4(es.class_mean_D(ben, cov, ctx.P))},
            "cross_capture_benign_vs_normal_train": {
                "class_mean_D": {"all": r4(es.class_mean_D(Ztr, ben, ctx.P)),
                                 **{g: r4(es.class_mean_D(Ztr, ben, ctx.P, idx)) if idx else None
                                    for g, idx in groups.items()}},
                "group_sizes": {g: len(v) for g, v in groups.items()},
                "D_from_train_mean": {
                    "capture_benign": es.summarize(es.mahalanobis_from(ben, ctx.mu, ctx.P)),
                    "capture_benign_timing": es.summarize(es.mahalanobis_from(ben, ctx.mu, ctx.P, T)),
                    "normal_test": es.summarize(es.mahalanobis_from(ctx.Z[ctx.widx], ctx.mu, ctx.P)),
                    "normal_test_timing": es.summarize(
                        es.mahalanobis_from(ctx.Z[ctx.widx], ctx.mu, ctx.P, T))},
                "clip_fraction_capture_benign": r4(np.mean(np.abs(ben) >= ctx.scaler.clip - 1e-9))},
        }
    return out


def transplant_D(ctx: Context, seeds: list[int]) -> dict:
    """D of the covert transplant at s=1 on the scored Normal windows, for the covert and
    the benign segment of every covert capture (the benign one is pure capture-of-origin)."""
    out = {}
    w = ctx.widx
    for stem in COVERT_CAPTURES:
        if not (Path(ctx.cfg["paths"]["processed_dir"]) / f"{stem}.labeled.parquet").exists():
            continue
        out[stem] = {}
        for seg in ("covert", "normal"):
            pool = covert_timing_pool(ctx.cfg, stem, seg)
            if len(pool) == 0:   # no observable update interval in this segment
                out[stem]["benign" if seg == "normal" else "covert"] = {
                    "pool_size": 0, "note": "no window with an observable update interval; "
                                            "transplant undefined"}
                continue
            med, mean = [], []
            for seed in seeds:
                Xi = inject("covert", ctx.X_raw.copy(), ctx.columns,
                            np.random.default_rng(seed), pool, severity=1.0)
                sm = es.summarize(es.mahalanobis_displacement(
                    ctx.Z[w], ctx.scaler.transform(Xi)[w], ctx.P))
                med.append(sm["median"]); mean.append(sm["mean"])
            out[stem]["benign" if seg == "normal" else "covert"] = {
                "pool_size": int(len(pool)), "D_median_per_seed": med, "D_median": seed_mean(med),
                "D_mean_per_seed": mean, "D_mean": seed_mean(mean)}
    return out


def read_phase8(results_dir: str, name: str = "phase8_doseresponse") -> dict | None:
    """phase8_doseresponse.json (retrain mode, the paper default) or, with name=...,
    phase8_doseresponse_fixedmodel.json (published TCN-AE, the mode scored here)."""
    p = Path(results_dir) / f"{name}.json"
    if not p.exists():
        return None
    try:
        with open(p) as f:
            d = json.load(f)
        # phase 8 retrains the TCN-AE per seed by default; its TCN-AE thresholds are then
        # those of retrained models, not of the published model scored here
        return {"path": str(p), "grid": d["grid"], "mode": d.get("mode"),
                "retrain": d.get("retrain"), "seeds": d.get("seeds"), "attacks": {
            a: {"auc_by_severity": v.get("auc_by_severity", {}),
                "detection_threshold": v.get("detection_threshold", {})}
            for a, v in d.get("attacks", {}).items()}}
    except Exception as e:  # unreadable or schema drift: report and fall back
        return {"path": str(p), "error": repr(e)}


def D_at(ctx: Context, attack: str, s: float, seeds: list[int], pool: np.ndarray) -> dict:
    """Exact displacement of an attack at severity s (seed means of the per-seed median
    and mean D), without scoring. Used to convert thresholds into D units without
    interpolating across the modifying attack's jump at s = 0.5."""
    rows = ctx.rows(attack)
    med, mean = [], []
    for seed in seeds:
        Xi = inject(attack, ctx.X_raw.copy(), ctx.columns, np.random.default_rng(seed), pool,
                    severity=s)
        D = es.mahalanobis_displacement(ctx.Z[rows], ctx.scaler.transform(Xi)[rows], ctx.P)
        med.append(float(np.median(D))); mean.append(float(D.mean()))
    return {"median": r4(np.mean(med)), "mean": r4(np.mean(mean))}


# ================================================================================ sweep
def attack_sweep(ctx: Context, grid: list[float], seeds: list[int], scorers: dict | None,
                 log: ScoreLog, dlog: ScoreLog) -> dict:
    cov = covert_timing_pool(ctx.cfg)
    out = {}
    for a in ATTACKS:
        direct, feats = tampered_features(ctx.cfg, a, ctx.columns)
        fidx = [ctx.ix[f] for f in feats]
        mask = ctx.mask(a)
        rows = ctx.rows(a)
        if len(rows) < 5:
            continue
        res = {"n_windows": int(len(rows)), "direct": direct, "features": feats,
               "severity": list(grid),
               "D": {"median": [], "q25": [], "q75": [], "mean": []},
               "D_chiller_on_metric_median": [],
               "D_nonderived_median": [],
               "oracle_auc_at_median_D": [],
               "shift_direct_median": {f: {u: [] for u in
                                           ("sigma_train_raw", "sigma_train_clipped",
                                            "sigma_chiller_on", "conditional",
                                            "conditional_nonderived")} for f in direct},
               "shift_pooled": [],
               "clip_fraction_direct": [],
               "auc": {d: [] for d in DETECTORS} if scorers else None}
        s0 = {"max_D": 0.0}
        for s in grid:
            Dm, Dq25, Dq75, Dmean, Don, Dnd = [], [], [], [], [], []
            sh_seed = {f: {u: [] for u in res["shift_direct_median"][f]} for f in direct}
            pooled, clipf = [], []
            aucs = {d: [] for d in DETECTORS}
            for seed in seeds:
                Xi = inject(a, ctx.X_raw.copy(), ctx.columns, np.random.default_rng(seed),
                            cov, severity=s)
                Zi = ctx.scaler.transform(Xi)
                D = es.mahalanobis_displacement(ctx.Z[rows], Zi[rows], ctx.P)
                sm = es.summarize(D)
                Dm.append(sm["median"]); Dq25.append(sm["q25"]); Dq75.append(sm["q75"])
                Dmean.append(sm["mean"])
                Don.append(es.summarize(es.mahalanobis_displacement(
                    ctx.Z[rows], Zi[rows], ctx.P_on))["median"])
                Dnd.append(es.summarize(es.mahalanobis_displacement(
                    ctx.Z[rows][:, ctx.nd_idx], Zi[rows][:, ctx.nd_idx], ctx.P_nd))["median"])
                dlog.add(detector="mahalanobis_D", y=np.ones(len(rows)), score=D,
                         window_idx=rows, seed=seed, attack=a, severity=s,
                         protocol="injection", feature_set="all", capture=NORMAL)
                if s == 0.0:
                    s0["max_D"] = max(s0["max_D"], float(D.max()) if len(D) else 0.0)
                su = shift_units(ctx, ctx.X_raw[rows], Xi[rows], fidx)
                pooled.append(su)
                for f in direct:
                    j = feats.index(f)
                    for u in sh_seed[f]:
                        col = su[u][:, j]; col = col[~np.isnan(col)]
                        sh_seed[f][u].append(r4(np.median(col)) if len(col) else None)
                clipf.append(r4(np.mean(np.abs(Zi[rows][:, [ctx.ix[f] for f in direct]])
                                        >= ctx.scaler.clip - 1e-9)))
                if scorers:
                    sc = scorers[seed]
                    pos = sc.score(Zi)
                    for d in DETECTORS:
                        aucs[d].append(round(paired_auc(sc.neg[d], pos[d], mask), 6))
                    log_pair(log, sc, pos, mask, attack=a, severity=s, protocol="injection",
                             feature_set="all")
            res["D"]["median"].append(Dm); res["D"]["q25"].append(Dq25)
            res["D"]["q75"].append(Dq75); res["D"]["mean"].append(Dmean)
            res["D_chiller_on_metric_median"].append(Don)
            res["D_nonderived_median"].append(Dnd)
            res["oracle_auc_at_median_D"].append(r4(es.gaussian_oracle_auc(np.mean(Dm))))
            for f in direct:
                for u in sh_seed[f]:
                    res["shift_direct_median"][f][u].append(sh_seed[f][u])
            cat = {u: np.concatenate([p[u] for p in pooled]) for u in pooled[0]}
            res["shift_pooled"].append(es.summarize_shift(cat, feats))
            res["clip_fraction_direct"].append(seed_mean(clipf))
            if scorers:
                for d in DETECTORS:
                    res["auc"][d].append(aucs[d])
        res["D_median_mean"] = [seed_mean(v) for v in res["D"]["median"]]
        res["D_mean_mean"] = [seed_mean(v) for v in res["D"]["mean"]]
        if 0.0 in grid:   # harness identity check (as phase 8): s = 0 must leave every window unchanged
            i0 = grid.index(0.0)
            res["s0_identity"] = {
                "max_D": r4(s0["max_D"]),
                "all_auc_exactly_0.5": (all(v == 0.5 for d in DETECTORS for v in res["auc"][d][i0])
                                        if scorers else None)}
            if s0["max_D"] > 0 or res["s0_identity"]["all_auc_exactly_0.5"] is False:
                print(f"  WARNING {a}: s=0 is not the identity {res['s0_identity']}")
        if scorers:
            res["auc_mean"] = {d: [seed_mean(v) for v in res["auc"][d]] for d in DETECTORS}
            res["s_at_target"] = {d: es.first_crossing(grid, res["auc_mean"][d], TARGET_AUC)
                                  for d in DETECTORS}
            res["D_at_target"] = {d: es.interp_at(grid, res["D_median_mean"], res["s_at_target"][d])
                                  for d in DETECTORS}
            res["D_mean_at_target"] = {d: es.interp_at(grid, res["D_mean_mean"], res["s_at_target"][d])
                                       for d in DETECTORS}
            # exact D at each threshold (no interpolation): {median, mean}
            res["D_at_target_exact"] = {
                d: (D_at(ctx, a, res["s_at_target"][d], seeds, cov)
                    if res["s_at_target"][d] is not None else None) for d in DETECTORS}
            # per-seed thresholds, so the D-unit threshold has a seed spread
            res["s_at_target_per_seed"] = {
                d: [es.first_crossing(grid, [res["auc"][d][i][k] for i in range(len(grid))],
                                      TARGET_AUC) for k in range(len(seeds))] for d in DETECTORS}
            res["auc_vs_D"] = {d: {"D": res["D_median_mean"], "auc": res["auc_mean"][d]}
                               for d in DETECTORS}
        out[a] = res
        print(f"  {a:10s} n={len(rows):3d}  median D by s: "
              + " ".join(f"{s:g}:{v:.2f}" for s, v in zip(grid, res["D_median_mean"])))
    return out


def paper_summary(sweep: dict, support: dict, ref: dict, covert: dict, transplant: dict,
                  phase8_in_D: dict | None, grid: list[float]) -> dict:
    """The numbers the manuscript quotes, at s = 1."""
    if 1.0 not in grid:
        return {"note": "s=1 not in grid"}
    i1 = grid.index(1.0)
    out: dict = {}
    for a, r in sweep.items():
        e = {"n_windows": r["n_windows"],
             "D_median": r["D_median_mean"][i1],
             "D_iqr": [seed_mean(r["D"]["q25"][i1]), seed_mean(r["D"]["q75"][i1])],
             "D_mean": r["D_mean_mean"][i1],
             "D_median_chiller_on_metric": seed_mean(r["D_chiller_on_metric_median"][i1]),
             "D_median_nonderived_metric": seed_mean(r["D_nonderived_median"][i1]),
             "oracle_auc": r["oracle_auc_at_median_D"][i1],
             "shift": {f: {u: seed_mean(v[i1]) for u, v in units.items()}
                       for f, units in r["shift_direct_median"].items()},
             "shift_all_modified": r["shift_pooled"][i1]}
        if r.get("auc_mean"):
            e["auc_mean"] = {d: v[i1] for d, v in r["auc_mean"].items()}
            e["s_at_target"] = r["s_at_target"]; e["D_at_target"] = r["D_at_target"]
            e["D_mean_at_target"] = r["D_mean_at_target"]
            e["D_at_target_exact"] = r["D_at_target_exact"]
        out[a] = e
    if "modifying" in out:
        c = support["counts"]
        zero_on = (c.get("pump_flow_violation_nonzero_chiller_on", 1) == 0
                   and c.get("pump_status_off_while_chiller_on", 1) == 0)
        out["modifying"]["note"] = (
            (f"zero benign support on chiller-on windows: no benign chiller-on window has a "
             f"pump off or pump_flow_violation = 1 (pump_flow_violation is 1 on "
             f"{c.get('pump_flow_violation_nonzero')} of {c.get('n_windows')} benign windows "
             f"overall, none with the chiller on). Shifts in chiller-on sigma units are "
             f"undefined, and the D contribution of these columns rests on the benign-train "
             f"variance of a handful of chiller-off/transition windows.")
            if zero_on else "the modifying signature has benign support on chiller-on windows")
    out["benign_reference"] = {
        "D_test_from_train_mean_median": ref["from_train_mean"]["test_scored"]["median"],
        "D_test_chiller_on_from_train_mean_median":
            ref["from_train_mean"]["test_scored_chiller_on"]["median"],
        "lag_D_median": {k: v["all"]["median"] for k, v in ref["lag"].items()},
        "lag_D_median_chiller_on": {k: v["chiller_on"]["median"] for k, v in ref["lag"].items()},
        "gaussian_sqrt_d": ref["gaussian_reference"]["sqrt_d"]}
    out["covert_capture_of_origin"] = {
        s: {"transplant_D_covert_pool": v.get("covert", {}).get("D_median"),
            "transplant_D_benign_pool": v.get("benign", {}).get("D_median"),
            "transplant_D_mean_covert_pool": v.get("covert", {}).get("D_mean"),
            "transplant_D_mean_benign_pool": v.get("benign", {}).get("D_mean"),
            "within_capture_class_mean_D_timing":
                covert.get(s, {}).get("within_capture_timing", {}).get("class_mean_D_normal_metric"),
            "cross_capture_benign_class_mean_D":
                covert.get(s, {}).get("cross_capture_benign_vs_normal_train", {}).get("class_mean_D")}
        for s, v in transplant.items()}
    if phase8_in_D:
        out["phase8_s_at_target_in_D"] = phase8_in_D
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="injection-draw / detector seeds (default: cfg seeds)")
    ap.add_argument("--grid", type=float, nargs="*", default=PHASE8_GRID)
    ap.add_argument("--lags", type=int, nargs="*", default=LAGS)
    ap.add_argument("--no-auc", action="store_true",
                    help="skip detector scoring (effect sizes only)")
    ap.add_argument("--retrain-tcn", action="store_true",
                    help="retrain the TCN-AE per seed instead of using the published model")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    seeds = args.seeds if args.seeds else list(cfg["seeds"])
    grid = sorted(float(s) for s in args.grid)
    if any(b <= a for a, b in zip(grid, grid[1:])):
        raise SystemExit("--grid must not contain duplicates")
    t0 = time.time()
    ctx = load_context(cfg)
    print(f"scored test windows: {len(ctx.widx)} (chiller on: {int(ctx.on.sum())}); "
          f"LW shrinkage {ctx.lw['shrinkage']:.4f}; zero-variance train features: "
          f"{ctx.lw['zero_var_features']}")

    scorers = None
    if not args.no_auc:
        scorers = {}
        for seed in seeds:
            ts = time.time()
            scorers[seed] = Scorer(ctx, seed, retrain=args.retrain_tcn)
            print(f"  fitted detectors for seed {seed} in {time.time() - ts:.1f}s")

    log = ScoreLog("phase14_effect_size")
    dlog = ScoreLog("phase14_effect_size_D")
    tampered = sorted({f for a in ATTACKS for f in tampered_features(cfg, a, ctx.columns)[1]},
                      key=ctx.columns.index)
    support = benign_support(ctx, tampered)
    ref = {"gaussian_reference": {"d": len(ctx.columns),
                                  "sqrt_d": r4(np.sqrt(len(ctx.columns))),
                                  "sqrt_2d": r4(np.sqrt(2 * len(ctx.columns)))},
           "from_train_mean": from_mean_reference(ctx),
           "lag": lag_reference(ctx, args.lags)}
    print("attack sweep:")
    sweep = attack_sweep(ctx, grid, seeds, scorers, log, dlog)
    covert = covert_capture_analysis(ctx, seeds)
    transplant = transplant_D(ctx, seeds)

    cov = covert_timing_pool(cfg)

    def phase8_in_D(p8: dict | None) -> dict | None:
        if not p8 or "error" in p8:
            return None
        conv = {}
        for a, v in p8["attacks"].items():
            if a not in sweep:
                continue
            Dcurve = sweep[a]["D_median_mean"]
            # D_at_target interpolates the grid D curve (wrong across the modifying jump
            # at s = 0.5); D_at_target_exact recomputes D at the threshold itself
            conv[a] = {d: {"s_at_target": t,
                           "D_at_target": es.interp_at(grid, Dcurve, t) if t is not None else None,
                           "D_at_target_exact": (D_at(ctx, a, t, seeds, cov)
                                                 if t is not None else None)}
                       for d, t in v["detection_threshold"].items()}
            if list(map(float, p8["grid"])) == list(map(float, grid)):
                conv[a]["auc_vs_D"] = {d: {"D": Dcurve, "auc": c}
                                       for d, c in v["auc_by_severity"].items()}
        return conv

    # retrain mode (the paper's phase 8) and, when present, the fixed-model run whose
    # TCN-AE is the published model scored here (the like-for-like cross-check)
    p8 = read_phase8(cfg["paths"]["results_dir"])
    p8_fixed = read_phase8(cfg["paths"]["results_dir"], "phase8_doseresponse_fixedmodel")
    p8_in_D = phase8_in_D(p8)
    p8_fixed_in_D = phase8_in_D(p8_fixed)

    out = {
        "grid": grid, "seeds": seeds, "lags": args.lags, "target_auc": TARGET_AUC,
        "detectors": DETECTORS if scorers else [],
        "tcn": "retrained per seed" if args.retrain_tcn else "published model",
        "units": {
            "sigma_train_raw": "(x_inj - x) / benign-train SD (scaler), no clip",
            "sigma_train_clipped": "z(x_inj) - z(x), post-clip (what detectors see)",
            "sigma_chiller_on": "(x_inj - x) / SD over benign-train chiller-on windows",
            "conditional": "post-clip shift / (1/sqrt(P_jj)), P = LW precision of benign train",
            "conditional_nonderived": "post-clip shift / conditional SD given the non-derived "
                                      "columns only (derived copies such as supply_temp excluded)",
            "D_nonderived": "D restricted to non-derived columns with their own LW precision",
            "D_chiller_on_metric": "D with the LW precision of benign-train chiller-on windows",
            "D": "sqrt(d' P d), d = z(x_inj) - z(x) post-clip, P = LW precision of benign train"},
        "metric": {"lw": ctx.lw, "lw_chiller_on": ctx.lw_on,
                   "n_train": int(len(ctx.train_idx)),
                   "n_train_chiller_on": int(ctx.on_all[ctx.train_idx].sum()),
                   "n_scored": int(len(ctx.widx)), "n_scored_chiller_on": int(ctx.on.sum())},
        "benign_support": support,
        "benign_reference": ref,
        "attacks": sweep,
        "covert_captures": covert,
        "covert_transplant_D_s1": transplant,
        "phase8": p8,
        "phase8_s_at_target_in_D": p8_in_D,
        "phase8_fixedmodel": p8_fixed,
        "phase8_fixedmodel_s_at_target_in_D": p8_fixed_in_D,
    }
    out["paper"] = paper_summary(sweep, support, ref, covert, transplant, p8_in_D, grid)
    out["runtime_s"] = round(time.time() - t0, 1)
    out["provenance"] = provenance(cfg)

    res = ensure_dir(cfg["paths"]["results_dir"])
    dst = Path(args.out) if args.out else Path(res) / "phase14_effect_size.json"
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {dst}")
    if scorers:
        print(f"wrote {log.save(res)}")
    print(f"wrote {dlog.save(res)}")
    pp = out["paper"]
    for a in ATTACKS:
        if a in pp:
            print(f"s=1 {a:10s} median D {pp[a]['D_median']}  shift {json.dumps(pp[a]['shift'])}")
    print(f"benign: test-from-train-mean median D {pp['benign_reference']['D_test_from_train_mean_median']}, "
          f"lag D medians {pp['benign_reference']['lag_D_median']}")
    print(f"runtime {out['runtime_s']} s")


if __name__ == "__main__":
    main()
