"""Unit tests for feature math, period-relative timing, and label time-ranges."""
import numpy as np
import polars as pl

from src.features.windowize import _add_derived, _timing
from src.labels.label import _iso_epoch, ATTACK_CODE


def test_derived_features():
    df = pl.DataFrame({
        "chw_supply_temp": [7.0, 7.0, 7.0],
        "chw_return_temp": [12.0, 6.0, 12.0],   # row1 delta=5, row2 delta=-1 (negative)
        "chw_flow": [800.0, 0.0, 800.0],
        "pump_status": [1.0, 1.0, 0.0],         # row3: pump off but flow present -> violation
        "power": [10.0, 0.0, 10.0],
        "cooling_tons": [8.0, 0.0, 8.0],
    })
    out = _add_derived(df)
    assert out["delta_t"].to_list() == [5.0, -1.0, 5.0]
    assert out["delta_t_negative"].to_list() == [0, 1, 0]
    assert out["chiller_on_derived"].to_list() == [1, 0, 1]
    # row2: pump on but flow ~0 -> violation; row3: pump off but flow present -> violation
    assert out["pump_flow_violation"].to_list() == [0, 1, 1]


def test_timing_clean_vs_covert():
    """Timing features follow the chiller's value-UPDATE instants (the covert channel shifts
    each 180 s update by -1 s or +1 s), not the client's ~1 s polling cadence."""
    cfg_apdu, ip = 3, "10.0.0.1"

    def make(periods, objects=("0,1", "0,2")):
        # polls every 1.0 s per object; every object's value changes at each update instant
        ups = 1000.0 + np.concatenate([[0.0], np.cumsum(periods)])
        t_end = ups[-1] + 30.0
        rows = []
        for j, ok in enumerate(objects):
            for t in np.arange(1000.0 + 0.05 * j, t_end, 1.0):
                rows.append((float(t), ok, float(np.searchsorted(ups, t, side="right"))))
        vals = pl.DataFrame(rows, schema=["time", "obj_key", "value"], orient="row")
        pkts = pl.DataFrame({"src": [ip] * vals.height, "apdu_type": [cfg_apdu] * vals.height,
                             "time": vals["time"]})
        return pkts, vals

    # clean: 30 updates exactly 180 s apart -> no +/-1 s mass
    pk, va = make([180.0] * 30)
    ws = np.array([va["time"].max() - 60])
    tc = _timing(pk, va, ip, cfg_apdu, ws, 60.0, 20)
    assert tc["timing_p_minus1"][0] == 0.0 and tc["timing_p_plus1"][0] == 0.0
    assert tc["timing_frac_ge_0p8"][0] == 0.0
    assert abs(tc["timing_iat_mean"][0] - 180.0) < 1e-6
    assert not np.isnan(tc["_timing_ctx_start"][0])

    # covert: each update shifted by +/-1 s (bits) -> large +/-1 mass around the median
    pkv, vav = make([180.0 + (1.0 if i % 2 else -1.0) for i in range(30)])
    wsc = np.array([vav["time"].max() - 60])
    tv = _timing(pkv, vav, ip, cfg_apdu, wsc, 60.0, 20)
    assert tv["timing_p_minus1"][0] + tv["timing_p_plus1"][0] > 0.8
    assert tv["timing_peak_score"][0] > tc["timing_peak_score"][0]

    # constant values -> no update instants -> placeholder row, NaN look-back start
    pk0, va0 = make([180.0] * 30)
    va0 = va0.with_columns(pl.lit(1.0).alias("value"))
    t0 = _timing(pk0, va0, ip, cfg_apdu, ws, 60.0, 20)
    assert t0["timing_peak_score"][0] == 0.0 and np.isnan(t0["_timing_ctx_start"][0])
    assert t0["timing_packet_count"][0] > 0


def test_iso_epoch_and_codes():
    # Data-in-Brief Table 3 normal start
    assert _iso_epoch("2012-03-10T00:00:00Z") == 1331337600.0
    assert ATTACK_CODE == {"normal": 0, "falsifying": 1, "modifying": 2, "covert": 3}


def test_time_blocks_disjoint_and_complete():
    from src.models.dataset import time_blocks
    tr, ca, te = time_blocks(1000, (0.7, 0.15, 0.15), embargo=0, n_blocks=20)
    allidx = np.concatenate([tr, ca, te])
    assert len(set(allidx.tolist())) == len(allidx)          # disjoint
    assert set(allidx.tolist()) == set(range(1000))           # complete (embargo 0)
    # interleaved => test blocks are spread (not a single contiguous tail)
    assert te.min() < 900 and (np.diff(te) > 1).any()
    # roughly the requested proportions
    assert 0.6 < len(tr) / 1000 < 0.8


def test_build_sequences_no_cross_chunk():
    from src.models.dataset import build_sequences_in_blocks
    X = np.arange(40).reshape(40, 1).astype(float)
    block = np.r_[np.arange(0, 10), np.arange(20, 30)]   # two chunks with a gap
    seqs = build_sequences_in_blocks(X, block, seq_len=4)
    # every sequence must be 4 consecutive integers (no jump across the 10->20 gap)
    for s in seqs:
        vals = s[:, 0]
        assert np.all(np.diff(vals) == 1)


def test_build_sequences_short_segment_clamps():
    from src.models.dataset import build_sequences
    X = np.arange(3 * 2).reshape(3, 2).astype(float)      # n=3 < seq_len
    seqs, last = build_sequences(X, seq_len=8)
    assert seqs.shape == (1, 8, 2)
    assert last.tolist() == [2]                            # maps to original last window, not OOB


def test_mcusum_resets_after_alarm():
    from src.monitor.mcusum import MCUSUM
    rng = np.random.default_rng(0)
    E = rng.normal(size=(200, 3))
    chart = MCUSUM(k=0.5).fit(E)
    # a single huge spike then back to normal: with reset, the chart must not stay latched
    stream = np.vstack([np.zeros((5, 3)), np.full((1, 3), 50.0), np.zeros((20, 3))]) + E.mean(0)
    run = chart.run(stream, H=5.0, reset=True)
    assert run["alarm"][5]            # alarms on the spike
    assert not run["alarm"][-1]       # but has reset by the end (not latched)


def test_realized_split_fractions_match_paper():
    # 20 interleaved blocks realise ~0.70/0.15/0.15 (documented in the paper + config note)
    from src.models.dataset import time_blocks
    tr, ca, te = time_blocks(769, (0.7, 0.15, 0.15), embargo=0, n_blocks=20)
    n = len(tr) + len(ca) + len(te)
    assert abs(len(tr) / n - 0.70) < 0.02
    assert abs(len(ca) / n - 0.15) < 0.02
    assert abs(len(te) / n - 0.15) < 0.02


def test_all_phase_modules_import():
    # guards against stale APIs/callers surviving a refactor (e.g. a dropped argument)
    import importlib
    for m in ["experiments.phase3_train_tcnae", "experiments.phase4_mcusum",
              "experiments.phase5b_inject_explain", "experiments.phase6_baselines",
              "experiments.phase6b_covert_within", "experiments.phase7_multiseed",
              "experiments.phase5c_explanation_stats", "experiments.phase5d_integrated_shap_audit",
              "experiments.phase5e_msweep_report", "experiments.phase8_doseresponse",
              "experiments.phase9_feature_ablation", "experiments.phase10_protocol_leakage",
              "experiments.phase11_equivalence", "experiments.phase12_drift_adaptation",
              "experiments.phase6d_covert_within_sweep", "experiments.phase10b_leakage_stats",
              "experiments.phase12b_feature_factorial", "experiments.phase13_benign_controls",
              "experiments.phase14_effect_size", "experiments.phase15_shape_location",
              "experiments.phase16_signature_fidelity", "experiments.phase17_covert_observability",
              "experiments.verify_paper_numbers",
              "experiments.make_figures", "experiments.run_all"]:
        importlib.import_module(m)


def test_injection_severity_one_is_the_published_transform():
    """severity=1.0 must reproduce the documented attack exactly, including the rng draw.

    The severity parameter was added to sweep attack strength; if it perturbs the s=1 case
    at all, every published number silently stops reproducing.
    """
    from src.attacks.inject import inject_falsifying, inject_modifying, inject_covert
    cols = ["chw_supply_temp", "chw_return_temp", "delta_t", "delta_t_negative",
            "capacity_check", "cooling_tons", "chw_flow", "supply_temp",
            "pump_status", "condenser_pump_status", "pump_flow_violation", "t1", "t2"]
    X = np.random.default_rng(0).uniform(1, 20, size=(40, len(cols)))
    for fn, kw in [(inject_falsifying, {}), (inject_modifying, {}),
                   (inject_covert, {"covert_timing": np.random.default_rng(1).random((30, 2)),
                                    "timing_cols": ["t1", "t2"]})]:
        a = fn(X.copy(), cols, np.random.default_rng(7), **kw)[0]
        b = fn(X.copy(), cols, np.random.default_rng(7), severity=1.0, **kw)[0]
        assert np.allclose(a, b, equal_nan=True), fn.__name__
    # and severity=0 must leave the primary (non-derived) channels untouched
    z = inject_falsifying(X.copy(), cols, np.random.default_rng(7), severity=0.0)[0]
    assert np.allclose(z[:, cols.index("chw_supply_temp")], X[:, cols.index("chw_supply_temp")])


def test_integrated_ranking_seed_depth_prefix_identity():
    """Assembling the depth-M ranking from cached seed vectors must equal computing it directly.

    The M-sweep reuses one set of per-feature SHAP vectors across all depths. An earlier
    version assumed the depth-M ranking was a prefix of the depth-K one, which is false
    because the contributor score is a sum over the seed set and each seed self-zeroes.
    """
    from src.explain.shap_ae import rank_from_seed_vectors
    rng = np.random.default_rng(3)
    d, K = 11, 5
    for _ in range(200):
        E = rng.random(d)
        cols = [f"f{i}" for i in range(d)]
        sv = {int(j): rng.random(d) for j in np.argsort(-E)[:K]}
        for m in range(1, K + 1):
            top = [int(j) for j in np.argsort(-E)[:m]]
            contrib = np.zeros(d)
            for j in top:
                s = sv[j].copy(); s[j] = 0.0; contrib += s
            expect = list(top) + [int(i) for i in np.argsort(-contrib) if i not in top]
            got = rank_from_seed_vectors(E, {j: sv[j] for j in top}, cols, m)
            assert got == [cols[i] for i in expect]


def test_mcusum_without_reset_is_order_dominated_under_drift():
    """Pin why the drift study must chart with the reset enabled.

    Under a persistent mean offset -- which is exactly the cross-day condition, the source
    reference no longer matching the target capture -- an unreset chart accumulates without
    bound. Position in the stream then dominates content, so comparing an early segment
    with a late one silently becomes a test of segment order. On data that does match the
    reference the statistic instead stays level, which is why the effect is easy to miss.
    """
    from src.monitor.mcusum import MCUSUM
    rng = np.random.default_rng(0)
    E = rng.normal(size=(400, 4))
    chart = MCUSUM(k=0.5).fit(E)

    in_control = rng.normal(size=(400, 4)) + E.mean(0)
    Y_ic = chart.run(in_control, H=None, reset=False)["Y"]
    assert Y_ic[-100:].mean() < 3 * Y_ic[:100].mean(), "no drift expected when centred on mu0"

    drifted = in_control + 0.5                      # persistent offset == cross-day drift
    Y = chart.run(drifted, H=None, reset=False)["Y"]
    assert Y[-100:].mean() > 5 * Y[:100].mean(), "unreset chart must accumulate under drift"

    Y_reset = chart.run(drifted, H=float(np.quantile(Y, 0.25)), reset=True)["Y"]
    assert Y_reset[-100:].mean() < Y[-100:].mean(), "reset must bound the accumulation"
