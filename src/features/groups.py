"""Named feature groups, defined once and shared by every ablation.

Groups are matched against the master feature list at run time (`resolve`), so a
column that is absent in a given build is simply skipped.
"""
from __future__ import annotations

CALENDAR = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]

# Columns that are placeholders in the covert captures: the chiller physical stream is
# replaced by a dummy generator there (src/features/windowize.py excludes it), so these
# are null and imputed, plus the indicators that encode that absence.
CHILLER_PHYSICAL = [
    "chw_supply_temp", "chw_return_temp", "chw_flow", "condenser_flow",
    "condenser_return_temp", "condenser_supply_temp", "cooling_tons", "efficiency",
    "power", "cooling_tower7_temp", "cooling_tower8_temp", "cooling_tower9_temp",
    "pump_status", "condenser_pump_status", "chiller_on",
]
# Hand-built consistency features computed from the chiller stream
# (src/features/windowize.py:_add_derived); the "no_derived" ablation removes them.
DERIVED = ["delta_t", "delta_t_negative", "capacity_check", "pump_flow_violation",
           "chiller_on_derived", "flow_is_missing", "supply_temp", "return_temp"]
# Columns kept by the "no_physical" ablation (network, BACnet, timing, calendar).
NETWORKISH_PREFIX = ("timing_", "bacnet_")
NETWORKISH_EXACT = {"avg_packet_len", "unique_src", "unique_dst", "tcp_ratio", "udp_ratio",
                    "packet_rate", "byte_rate", "hour_sin", "hour_cos", "dow_sin", "dow_cos"}
PLACEHOLDER_INDICATORS = ["flow_is_missing", "bacnet_obj_diversity"]

TIMING_PREFIX = "timing_"
BACNET_PREFIX = "bacnet_"


def resolve(columns: list[str], names: list[str]) -> list[str]:
    s = set(names)
    return [c for c in columns if c in s]


def calendar(columns: list[str]) -> list[str]:
    return resolve(columns, CALENDAR)


def placeholder(columns: list[str]) -> list[str]:
    """Chiller physical columns, every derived column computed from them, and the
    placeholder indicators."""
    chiller_derived = [c for c in columns if c in DERIVED]
    return resolve(columns, CHILLER_PHYSICAL + chiller_derived + PLACEHOLDER_INDICATORS)


def timing(columns: list[str]) -> list[str]:
    return [c for c in columns if c.startswith(TIMING_PREFIX)]


def without(columns: list[str], drop: list[str]) -> list[str]:
    d = set(drop)
    return [c for c in columns if c not in d]


FEATURE_SETS = {
    "all": lambda cols: list(cols),
    "no_calendar": lambda cols: without(cols, calendar(cols)),
    "no_placeholder": lambda cols: without(cols, placeholder(cols)),
    "neither": lambda cols: without(cols, calendar(cols) + placeholder(cols)),
}
