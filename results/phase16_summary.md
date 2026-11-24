# Phase 16 - injected vs real attack signatures (R2.15)

Seeds (injection draws): [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]; MBB block 16 windows, B=2000, block permutations=2000. All signature measures use chiller-on windows (power > 0.0).

## Time coverage

| capture | windows | first start (UTC) | last end (UTC) | span h | covered h | gaps > 5 min | chiller-on windows |
|---|---:|---|---|---:|---:|---|---:|
| Normal-traffic | 769 | 2012-03-09T23:58:30Z | 2012-03-10T16:09:30Z | 16.18 | 6.43 | 84.5 min after 00:35; 502.5 min after 02:30 | 392 |
| Falsifying-in-chiller | 2240 | 2012-03-17T06:39:30Z | 2012-03-18T01:20:00Z | 18.68 | 18.68 | none | 1032 |
| Modifying-in-chiller | 2943 | 2012-03-18T01:30:00Z | 2012-03-19T02:02:00Z | 24.53 | 24.53 | none | 1310 |
| CCA-plaintext | 2764 | 2012-03-12T02:06:00Z | 2012-03-13T01:08:30Z | 23.04 | 23.04 | none | -- |
| CCA-hash | 6544 | 2012-03-13T01:47:30Z | 2012-03-15T08:20:00Z | 54.54 | 54.54 | none | -- |
| CCA-encryption | 5476 | 2012-03-15T08:48:30Z | 2012-03-17T06:27:00Z | 45.64 | 45.64 | none | -- |

## Signature rates (chiller-on windows; MBB 95% CI)

| population | n | delta_t<0 | pump-flow violation | CHW pump on | condenser pump on | supply >= benign median + 4 C |
|---|---:|---|---|---|---|---|
| benign_all | 392 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.018 [0.000, 0.026] |
| benign_test | 76 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| injected_falsifying | 76 | 0.946 [0.909, 1.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.872 [0.792, 0.932] |
| injected_modifying | 76 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| real_falsifying | 1032 | 0.001 [0.000, 0.003] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.004 [0.000, 0.009] | 0.062 [0.021, 0.106] |
| real_modifying | 1310 | 0.001 [0.000, 0.002] | 0.001 [0.000, 0.002] | 0.999 [0.998, 1.000] | 0.996 [0.994, 0.999] | 0.071 [0.034, 0.105] |

## Distributions (median [IQR]; MBB 95% CI of the median)

| population | supply temp degC | median CI | delta_t degC | median CI |
|---|---|---|---|---|
| benign_all | 7.143 [6.982, 8.656] | [7.000, 8.002] | 4.215 [3.546, 4.720] | [3.622, 4.673] |
| benign_test | 7.030 [6.972, 7.088] | [6.964, 7.088] | 3.560 [3.454, 3.609] | [3.376, 3.602] |
| injected_falsifying | 11.562 [11.298, 11.800] | [11.490, 11.630] | -0.920 [-1.220, -0.586] | [-1.118, -0.781] |
| injected_modifying | 7.030 [6.972, 7.088] | [6.961, 7.088] | 3.560 [3.454, 3.609] | [3.381, 3.602] |
| real_falsifying | 6.980 [6.893, 8.326] | [6.938, 7.174] | 3.765 [3.157, 5.290] | [3.462, 4.371] |
| real_modifying | 7.006 [6.897, 8.077] | [6.968, 7.154] | 3.689 [3.181, 5.169] | [3.531, 4.246] |

## Two-sample comparisons

| comparison | feature | HL shift (x - y) | HL MBB CI | KS | W1 | block-perm p (KS / W1) |
|---|---|---:|---|---:|---:|---|
| real_falsifying_vs_benign_all | chw_supply_temp | -0.100 | [-0.281, -0.004] | 0.300 | 0.372 | 0.0145 / 0.3773 |
| real_falsifying_vs_benign_all | delta_t | -0.196 | [-0.578, 0.224] | 0.278 | 0.472 | 0.0385 / 0.0770 |
| real_modifying_vs_benign_all | chw_supply_temp | -0.096 | [-0.268, 0.009] | 0.253 | 0.440 | 0.0410 / 0.2509 |
| real_modifying_vs_benign_all | delta_t | -0.198 | [-0.522, 0.131] | 0.277 | 0.544 | 0.0235 / 0.0450 |
| real_falsifying_vs_injected_falsifying | chw_supply_temp | -4.345 | [-4.476, -4.154] | 0.937 | 3.806 | max 0.0005 / 0.0005 |
| real_falsifying_vs_injected_falsifying | delta_t | 4.758 | [4.528, 5.388] | 0.991 | 4.899 | max 0.0005 / 0.0005 |
| real_modifying_vs_injected_falsifying | chw_supply_temp | -4.344 | [-4.472, -4.179] | 0.921 | 3.808 | max 0.0005 / 0.0005 |
| real_modifying_vs_injected_falsifying | delta_t | 4.729 | [4.550, 5.211] | 0.984 | 4.901 | max 0.0005 / 0.0005 |
| injected_falsifying_vs_benign_test | chw_supply_temp | 4.515 | [4.418, 4.615] | 1.000 | 4.504 | n/a (paired) |
| injected_falsifying_vs_benign_test | delta_t | -4.509 | [-4.700, -4.286] | 1.000 | 4.504 | n/a (paired) |
| injected_modifying_vs_benign_test | chw_supply_temp | 0.000 | [-0.103, 0.095] | 0.000 | 0.000 | n/a (paired) |
| injected_modifying_vs_benign_test | delta_t | 0.000 | [-0.145, 0.142] | 0.000 | 0.000 | n/a (paired) |

Documented falsifying shift: +4.5 degC (U(4.0, 5.0)).

- real_falsifying: HL supply shift -0.100 degC, MBB CI [-0.281, -0.004], -0.022 of documented; CI overlaps [4, 5]: False
- real_modifying: HL supply shift -0.096 degC, MBB CI [-0.268, 0.009], -0.021 of documented; CI overlaps [4, 5]: False
- injected_falsifying: HL supply shift 4.515 degC, MBB CI [4.418, 4.615], 1.003 of documented; CI overlaps [4, 5]: True

## Segment scan: worst 16-window chiller-on stretch (time-contiguous runs)

| population | stretches | max rolling median supply shift degC (start) | shift >= 4 C: all / max run offset / after startup | joint (shift >= 4 C and median delta_t < 0) | min rolling median delta_t | max delta_t<0 rate | max CHW pump off | max condenser pump off | max violation |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| benign_all | 377 | 3.217 (2012-03-10T12:15:30Z) | 0 / -- / 0 | 0 | 3.314 | 0.000 | 0.000 | 0.000 | 0.000 |
| real_falsifying | 942 | 5.045 (2012-03-17T21:03:30Z) | 18 / 4 / 0 | 0 | 2.229 | 0.062 | 1.000 | 1.000 | 1.000 |
| real_modifying | 1160 | 5.389 (2012-03-18T09:36:00Z) | 21 / 6 / 0 | 0 | 2.512 | 0.062 | 0.062 | 0.062 | 0.062 |

offset = windows since the start of the chiller-on run; 'after startup' = offset >= stretch length; joint = median supply shift >= 4 degC AND median delta_t < 0 (the documented falsifying pattern: supply raised, return unchanged).

## Signature match matrix (1 = documented/injected effect, 0 = benign-like)

| row | F1_supply_plus_4to5C | F2_delta_t_negative | M1_pump_statuses_inverted | M2_pump_flow_violation | falsifying sig. | modifying sig. | observed |
|---|---|---|---|---|---|---|---|
| real_falsifying | -0.02 [-0.06, -0.00] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | -0.01 | 1.00 | modifying |
| real_modifying | -0.02 [-0.07, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.01 | 0.00 | none |
| injected_falsifying (reference) | 1.00 [0.98, 1.03] | 1.00 [0.96, 1.06] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.00 | 0.00 | falsifying |
| injected_modifying (reference) | 0.00 [-0.02, 0.02] | 0.00 [0.00, 0.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.00 | 1.00 | modifying |
| benign_test (reference) | -0.03 [-0.21, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.02 | 0.00 | none |

F1 = HL shift(row - ref) of chw_supply_temp / 4.5 degC; F2, M2 = rate difference / injected-minus-benign_test rate difference; M1 = mean over the two pumps of the normalised drop in the chiller-on pump-on rate. 1 = documented (injected) effect, 0 = benign-like. Signature score = mean of its two columns; observed signature = the higher signature score if >= 0.5, else 'none'.

## Pump status vs chiller state, all windows (agreement = pump on <=> chiller on)

| population | n | CHW pump agreement | P(on given chiller on/off) | condenser pump agreement | P(on given chiller on/off) |
|---|---:|---:|---|---:|---|
| benign_all | 763 | 0.607 | 1.000 / 0.809 | 0.987 | 1.000 / 0.027 |
| benign_test | 114 | 0.667 | 1.000 / 1.000 | 1.000 | 1.000 / 0.000 |
| injected_modifying | 114 | 0.333 | 0.000 / 0.000 | 0.000 | 0.000 / 1.000 |
| real_falsifying | 2240 | 0.539 | 0.000 / 0.000 | 0.020 | 0.004 / 0.967 |
| real_modifying | 2943 | 0.467 | 0.999 / 0.960 | 0.973 | 0.996 / 0.046 |

## Raw-capture attribution re-score (published model, top-5)

| capture | method | scope | n | GT | role | direct hit (MBB CI) | indirect hit | top features (share of windows) |
|---|---|---|---:|---|---|---|---:|---|
| Falsifying-in-chiller | error_topK | all | 2225 | falsifying_gt | documented | 0.000 [0.000, 0.000] | 0.031 | ahu_offcoil_temp 1.00, ahu_static_press 1.00, ahu_supply_temp 1.00, pump_flow_violation 1.00 |
| Falsifying-in-chiller | error_topK | all | 2225 | modifying_gt | observed | 0.012 [0.001, 0.028] | 1.000 |  |
| Falsifying-in-chiller | error_topK | chiller_on | 1032 | falsifying_gt | documented | 0.000 [0.000, 0.000] | 0.000 | ahu_offcoil_temp 1.00, ahu_static_press 1.00, ahu_supply_temp 1.00, pump_flow_violation 1.00 |
| Falsifying-in-chiller | error_topK | chiller_on | 1032 | modifying_gt | observed | 0.026 [0.002, 0.063] | 1.000 |  |
| Falsifying-in-chiller | corrmax | all | 2225 | falsifying_gt | documented | 0.000 [0.000, 0.000] | 0.028 | ahu_offcoil_temp 1.00, ahu_static_press 1.00, ahu_supply_temp 1.00, pump_flow_violation 1.00 |
| Falsifying-in-chiller | corrmax | all | 2225 | modifying_gt | observed | 0.009 [0.000, 0.022] | 1.000 |  |
| Falsifying-in-chiller | corrmax | chiller_on | 1032 | falsifying_gt | documented | 0.000 [0.000, 0.000] | 0.000 | ahu_offcoil_temp 1.00, ahu_static_press 1.00, ahu_supply_temp 1.00, pump_flow_violation 1.00 |
| Falsifying-in-chiller | corrmax | chiller_on | 1032 | modifying_gt | observed | 0.018 [0.000, 0.047] | 1.000 |  |
| Modifying-in-chiller | error_topK | all | 2928 | falsifying_gt | - | 0.000 [0.000, 0.000] | 0.000 | ahu_supply_temp 0.76, ahu_offcoil_temp 0.69, ahu_static_press 0.60, dow_cos 0.58 |
| Modifying-in-chiller | error_topK | all | 2928 | modifying_gt | documented | 0.000 [0.000, 0.000] | 0.000 |  |
| Modifying-in-chiller | error_topK | chiller_on | 1310 | falsifying_gt | - | 0.000 [0.000, 0.000] | 0.000 | ahu_supply_temp 0.80, ahu_offcoil_temp 0.65, vav_zone6_airflow 0.58, vav_zone3_airflow 0.47 |
| Modifying-in-chiller | error_topK | chiller_on | 1310 | modifying_gt | documented | 0.000 [0.000, 0.000] | 0.000 |  |
| Modifying-in-chiller | corrmax | all | 2928 | falsifying_gt | - | 0.000 [0.000, 0.000] | 0.000 | ahu_supply_temp 0.76, ahu_offcoil_temp 0.69, ahu_static_press 0.60, dow_cos 0.58 |
| Modifying-in-chiller | corrmax | all | 2928 | modifying_gt | documented | 0.000 [0.000, 0.000] | 0.000 |  |
| Modifying-in-chiller | corrmax | chiller_on | 1310 | falsifying_gt | - | 0.000 [0.000, 0.000] | 0.000 | ahu_supply_temp 0.80, ahu_offcoil_temp 0.65, vav_zone6_airflow 0.58, vav_zone3_airflow 0.47 |
| Modifying-in-chiller | corrmax | chiller_on | 1310 | modifying_gt | documented | 0.000 [0.000, 0.000] | 0.000 |  |

## Verdicts (auto-generated)

- real_falsifying: falsifying-signature score -0.01, modifying-signature score 1.00; observed signature = modifying (documented attack: falsifying).
- real_modifying: falsifying-signature score -0.01, modifying-signature score 0.00; observed signature = none (documented attack: modifying).
- real_falsifying: supply-temperature HL shift -0.100 degC (CI [-0.281, -0.004]) vs documented +4.5; documented range NOT reached.
- real_modifying: supply-temperature HL shift -0.096 degC (CI [-0.268, 0.009]) vs documented +4.5; documented range NOT reached.
- real_falsifying: worst 16-window stretch has median supply shift +5.045 degC; 18 of 942 stretches reach +4 degC, all within 4 windows of a chiller start (0 after start-up); 0 stretches show the joint pattern (shift >= 4 degC with median delta_t < 0); min stretch median delta_t +2.229 degC.
- real_modifying: worst 16-window stretch has median supply shift +5.389 degC; 21 of 1160 stretches reach +4 degC, all within 6 windows of a chiller start (0 after start-up); 0 stretches show the joint pattern (shift >= 4 degC with median delta_t < 0); min stretch median delta_t +2.512 degC.
- raw Falsifying windows, error_topK: direct/indirect hit vs documented GT 0.000/0.031, vs observed-signature (modifying) GT 0.012/1.000.
- raw Falsifying windows, corrmax: direct/indirect hit vs documented GT 0.000/0.028, vs observed-signature (modifying) GT 0.009/1.000.
