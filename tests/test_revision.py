"""Unit tests for the components changed or added in the IJCIP revision."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from src.config import PROJECT_ROOT, load_config
from src.eval import stats
from src.models.tcn_ae import TCNAutoencoder, receptive_field
from src.models.train import latent_for
from src.monitor.mcusum import MCUSUM


def _chart(seed=0, n_fit=300, n_cal=71, d=5):
    rng = np.random.default_rng(seed)
    E_fit = rng.normal(size=(n_fit, d))
    E_cal = rng.normal(size=(n_cal, d)) + np.linspace(0, 0.3, n_cal)[:, None]
    return MCUSUM(k=0.5).fit(E_fit), E_cal


def test_calibrate_h_zero_alarm_rule_is_max_statistic():
    ch, E_cal = _chart()
    H = ch.calibrate_h(E_cal, target_arl0=1000)
    Y = ch.run(E_cal, H=None, reset=False)["Y"]
    assert H == Y.max()
    assert ch.run(E_cal, H)["n_alarms"] == 0                  # no calibration alarm at H
    assert ch.run(E_cal, H - 1e-9)["n_alarms"] >= 1           # any smaller H alarms
    assert ch.calibration_info["rule"].startswith("zero-alarm")


def test_calibrate_h_bisection_respects_allowance():
    ch, _ = _chart()
    E_cal = np.random.default_rng(3).normal(size=(2000, 5)) * 1.5
    H = ch.calibrate_h(E_cal, target_arl0=200)                # allowance floor(2000/200) = 10
    assert ch.run(E_cal, H)["n_alarms"] <= 10


def test_receptive_field_and_gradient_reach():
    assert receptive_field(3, (1, 2, 4), include_decoder=False) == 29
    assert receptive_field(3, (1, 2, 4)) == 57
    torch.manual_seed(0)
    m = TCNAutoencoder(4, 8, 2, 3, (1, 2, 4), 0.0).eval()
    x = torch.randn(1, 4, 16, requires_grad=True)
    m(x)[..., -1].sum().backward()
    reach = (x.grad.abs().sum(dim=1)[0] > 0)
    assert bool(reach.all())                                  # last step sees all 16 inputs


def test_bottleneck_rule():
    assert latent_for(71) == 16 and latent_for(24) == 16
    assert latent_for(5) == 2 and latent_for(16) == 8


def test_config_has_no_machine_paths():
    text = (PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    assert not re.search(r'"[A-Za-z]:[/\\]', text), "drive-letter path in default.yaml"
    cfg = load_config()
    assert Path(cfg["paths"]["processed_dir"]).is_absolute()
    assert len(cfg["seeds"]) == 10 and cfg["device"] in ("cpu", "cuda")


def test_auc_and_delong_agree_with_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(40), np.zeros(60)]
    s = rng.normal(size=100) + y
    s[:5] = s[50:55]                                          # ties
    assert abs(stats.auc(y, s) - roc_auc_score(y, s)) < 1e-12
    a, lo, hi = stats.delong_ci(y, s)
    assert lo < a < hi
    r = stats.paired_delong(y, s, s)
    assert r["diff"] == 0


def test_holm_and_intervals():
    adj = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    lo, hi = stats.clopper_pearson_ci(0, 69)
    assert lo == 0 and 0.051 < hi < 0.053                     # two-sided 95%: 1 - 0.025**(1/69)
    lo1, hi1 = stats.clopper_pearson_ci(0, 69, level=0.90)    # = one-sided 95% upper bound
    assert 0.042 < hi1 < 0.043
    lo, hi = stats.jeffreys_ci(19, 19)
    assert hi == 1.0 and lo > 0.85


def test_feature_groups_partition():
    from src.features import groups
    cols = ["hour_sin", "dow_cos", "chw_flow", "delta_t", "flow_is_missing",
            "timing_p_plus1", "ahu_co2", "bacnet_obj_diversity"]
    assert groups.calendar(cols) == ["hour_sin", "dow_cos"]
    ph = groups.placeholder(cols)
    assert {"chw_flow", "delta_t", "flow_is_missing", "bacnet_obj_diversity"} <= set(ph)
    neither = groups.FEATURE_SETS["neither"](cols)
    assert set(neither) == {"timing_p_plus1", "ahu_co2"}
