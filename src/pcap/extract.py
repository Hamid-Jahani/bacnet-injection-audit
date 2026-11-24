"""Phase 1: extract per-packet and per-value records from a BACnet pcap via tshark.

BACnet/IP runs over UDP 47808 and dissects as bvlc -> bacnet -> bacapp. Sensor
present-values travel in Complex-ACK (APDU type 3) responses to the server's
readProperty / readPropertyMultiple polls. Analog present-values are reals
(`bacapp.present_value.real`); binary on/off present-values are enumerated
(`bacapp.present_value.enum_index`).

Two outputs per pcap:
  * packets parquet  - one row per packet (network + BACnet-rate + timing features)
  * values  parquet  - one row per object present-value (physical HVAC features)

Note: tshark `-c N` limits packets READ (not matched), which is exactly the
subset semantics we want for fast iteration.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import polars as pl

from src.config import load_config, resolve_pcap, ensure_dir

# Packet-level fields: first occurrence only, one row per packet.
PACKET_FIELDS = [
    "frame.time_epoch", "ip.src", "ip.dst", "ip.proto",
    "udp.srcport", "udp.dstport", "frame.len",
    "bacapp.type", "bacapp.confirmed_service", "bacapp.unconfirmed_service",
]
PACKET_COLS = [
    "time", "src", "dst", "ip_proto", "src_port", "dst_port", "frame_len",
    "apdu_type", "confirmed_service", "unconfirmed_service",
]

# Value-level fields: packets carrying a present-value (analog real or binary enum).
VALUE_FIELDS = [
    "frame.time_epoch", "ip.src", "ip.dst",
    "bacapp.objectType", "bacapp.instance_number", "bacapp.property_identifier",
    "bacapp.present_value.real", "bacapp.present_value.enum_index",
]
VALUE_COLS = [
    "time", "src", "dst", "object_type", "instance", "property_id",
    "value_real", "value_enum",
]
VALUE_FILTER = "bacapp.present_value.real || bacapp.present_value.enum_index"


def _run_tshark(tshark: str, pcap: Path, fields: list[str], out_tsv: Path,
                display_filter: str | None, max_packets: int | None,
                occurrence: str) -> None:
    cmd = [tshark, "-r", str(pcap), "-T", "fields",
           "-E", "separator=\t", "-E", f"occurrence={occurrence}"]
    if display_filter:
        cmd += ["-Y", display_filter]
    if max_packets:
        cmd += ["-c", str(max_packets)]
    for f in fields:
        cmd += ["-e", f]
    with open(out_tsv, "w", encoding="utf-8", newline="") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"tshark failed ({proc.returncode}): {proc.stderr[:500]}")


def _first_token(col: pl.Expr) -> pl.Expr:
    """RPM-ACK packets can comma-join occurrences; keep the first token."""
    return col.str.split(",").list.first()


def extract_packets(pcap: Path, out_parquet: Path, tshark: str,
                    max_packets: int | None = None) -> pl.DataFrame:
    tsv = out_parquet.with_suffix(".packets.tsv")
    _run_tshark(tshark, pcap, PACKET_FIELDS, tsv, None, max_packets, "f")
    df = pl.read_csv(tsv, separator="\t", has_header=False, new_columns=PACKET_COLS,
                     infer_schema_length=0)
    df = df.with_columns(
        pl.col("time").cast(pl.Float64, strict=False),
        pl.col("frame_len").cast(pl.Int64, strict=False),
        pl.col("apdu_type").cast(pl.Int64, strict=False),
        pl.col("confirmed_service").cast(pl.Int64, strict=False),
        pl.col("unconfirmed_service").cast(pl.Int64, strict=False),
    ).with_columns(
        pl.col("apdu_type").is_not_null().alias("is_bacnet"),
    )
    df.write_parquet(out_parquet)
    tsv.unlink(missing_ok=True)
    return df


def extract_values(pcap: Path, out_parquet: Path, tshark: str,
                   max_packets: int | None = None) -> pl.DataFrame:
    tsv = out_parquet.with_suffix(".values.tsv")
    _run_tshark(tshark, pcap, VALUE_FIELDS, tsv, VALUE_FILTER, max_packets, "a")
    df = pl.read_csv(tsv, separator="\t", has_header=False, new_columns=VALUE_COLS,
                     infer_schema_length=0)
    df = df.with_columns(
        pl.col("time").cast(pl.Float64, strict=False),
        _first_token(pl.col("object_type")).cast(pl.Int64, strict=False).alias("object_type"),
        _first_token(pl.col("instance")).cast(pl.Int64, strict=False).alias("instance"),
        _first_token(pl.col("value_real")).cast(pl.Float64, strict=False).alias("value_real"),
        _first_token(pl.col("value_enum")).cast(pl.Int64, strict=False).alias("value_enum"),
    )
    # unified numeric value: analog real, else binary enum
    df = df.with_columns(
        pl.coalesce([pl.col("value_real"), pl.col("value_enum").cast(pl.Float64)]).alias("value"),
        pl.format("{},{}", pl.col("object_type"), pl.col("instance")).alias("obj_key"),
    )
    df.write_parquet(out_parquet)
    tsv.unlink(missing_ok=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract per-packet and per-value records from a BACnet pcap.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--file", required=True, help="pcap file name, e.g. Normal-traffic.pcap")
    ap.add_argument("--max-packets", type=int, default=None, help="limit packets read (subset)")
    ap.add_argument("--force", action="store_true", help="re-extract even if parquet exists")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    tshark = cfg["paths"]["tshark"]
    interim = ensure_dir(cfg["paths"]["interim_dir"])
    stem = Path(args.file).stem
    pkt_out = interim / f"{stem}.packets.parquet"
    val_out = interim / f"{stem}.values.parquet"

    # The cache key includes the packet cap: a subset extraction can never satisfy a
    # full (uncapped) request. A cache without the sidecar has unknown provenance.
    meta_out = interim / f"{stem}.extract_meta.json"
    cached_cap = json.load(open(meta_out)).get("max_packets", "unknown") if meta_out.exists() else "unknown"
    if (pkt_out.exists() and val_out.exists() and not args.force and cached_cap != "unknown"
            and (cached_cap is None or cached_cap == args.max_packets)):
        print(f"{stem}: cached (max_packets={cached_cap}) - skip extraction (use --force to redo)")
        return
    pcap = resolve_pcap(args.file, cfg["paths"]["raw_dir"])
    pdf = extract_packets(pcap, pkt_out, tshark, args.max_packets)
    vdf = extract_values(pcap, val_out, tshark, args.max_packets)
    json.dump({"max_packets": args.max_packets, "pcap": pcap.name,
               "pcap_bytes": pcap.stat().st_size, "packets": pdf.height, "values": vdf.height},
              open(meta_out, "w"))
    print(f"{stem}: packets={pdf.height:,} -> {pkt_out.name} | values={vdf.height:,} -> {val_out.name}")


if __name__ == "__main__":
    main()
