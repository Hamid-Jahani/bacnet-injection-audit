"""Schematic figures (no data needed): BACnet network topology, threat model,
TCN-autoencoder architecture, residual block, and dilated causal-convolution
receptive field. Saved into results/figures and paper/figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

FIG_DIRS = [Path(__file__).resolve().parents[1] / "paper" / "figures"]
for d in FIG_DIRS:
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9})


def _box(ax, x, y, w, h, text, fc="#dbe9f6", ec="#33485e", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, p, q, color="#33485e", style="-|>", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=lw, linestyle=ls))


def _save(fig, name):
    for d in FIG_DIRS:
        fig.savefig(d / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig); print("saved", name)


def fig_network():
    fig, ax = plt.subplots(figsize=(10, 5.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6.8)
    ax.text(5.0, 6.5, "BACnet/IP over UDP 47808  —  server polls controllers (ReadPropertyMultiple)",
            ha="center", fontsize=9, style="italic")
    ax.text(1.75, 5.85, "Controllers (HVAC equipment)", ha="center", fontsize=9, weight="bold")
    ctrls = [("Air-Handling Unit\nID 1110  ·  172.120.236.61", 4.5),
             ("Chiller + towers + pumps\nID 1160  ·  172.120.236.60", 3.1),
             ("VAV boxes (8 zones)\nID 1162  ·  172.120.236.62", 1.7),
             ("Weather station\nID 2330  ·  172.120.236.63", 0.3)]
    for t, y in ctrls:
        fc = "#fde2c8" if "Chiller" in t else "#dbe9f6"
        _box(ax, 0.2, y, 3.1, 1.0, t, fc=fc)
        _arrow(ax, (3.3, y + 0.5), (4.6, 2.95), color="#5a7d2a")
    _box(ax, 4.6, 2.4, 1.7, 1.1, "Management\nswitch / NTP\n172.120.236.254", fc="#e7e7e7")
    _arrow(ax, (6.3, 2.95), (7.4, 3.9))
    _arrow(ax, (6.3, 2.95), (7.4, 1.7))
    _box(ax, 7.4, 3.5, 2.4, 1.0, "Server (Yabe browser\n+ Wireshark capture)\n172.120.236.70", fc="#d8f0d8")
    _box(ax, 7.4, 1.2, 2.4, 1.0, "Remote desktop\n172.120.236.50", fc="#dbe9f6")
    _save(fig, "fig_network")


def fig_threat():
    fig, ax = plt.subplots(figsize=(10, 5.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    ax.text(5.0, 5.7, "Threat model: an on-path adversary tampers with the chiller's BACnet traffic",
            ha="center", fontsize=9, style="italic")
    _box(ax, 0.3, 1.7, 2.2, 1.4, "Chiller controller\n(genuine HVAC data)", fc="#dbe9f6")
    ax.add_patch(Circle((4.6, 2.4), 0.55, fc="#f3c0c0", ec="#a33"))
    ax.text(4.6, 2.4, "Attacker", ha="center", va="center", fontsize=8, color="#a33")
    _arrow(ax, (2.5, 2.4), (4.05, 2.4), color="#a33", lw=1.4)
    atks = [("Falsifying\n+4..5 C on supply temp\n(integrity)", 3.5),
            ("Modifying\nflip pump on/off\n(control integrity)", 2.0),
            ("Covert channel\n+/-1 s packet timing\n(confidentiality)", 0.5)]
    for t, y in atks:
        _box(ax, 5.6, y, 2.4, 1.2, t, fc="#f7d9c4")
        _arrow(ax, (5.15, 2.4), (5.6, y + 0.6), color="#a33", ls="--")
    _box(ax, 8.3, 1.8, 1.5, 1.2, "Network tap\n+ IDS\n(this work)", fc="#d8f0d8")
    _arrow(ax, (8.0, 2.4), (8.3, 2.4), color="#5a7d2a")
    _save(fig, "fig_threat")


def fig_tcn_arch():
    blocks = [("Input\n$X\\in\\mathbb{R}^{N\\times d}$", "#eee"),
              ("ResBlock\n$\\theta{=}1$", "#dbe9f6"), ("ResBlock\n$\\theta{=}2$", "#dbe9f6"),
              ("ResBlock\n$\\theta{=}4$", "#dbe9f6"), ("1$\\times$1\nconv", "#cfe0ef"),
              ("Latent\n$Z$", "#fff2cc"), ("1$\\times$1\nconv", "#f0dcc4"),
              ("ResBlock\n$\\theta{=}4$", "#fde2c8"), ("ResBlock\n$\\theta{=}2$", "#fde2c8"),
              ("ResBlock\n$\\theta{=}1$", "#fde2c8"), ("1$\\times$1\nconv", "#f0dcc4"),
              ("Output\n$\\hat{X}$", "#eee")]
    n = len(blocks); w, gap = 0.92, 0.12; step = w + gap
    width = 0.2 + n * step
    fig, ax = plt.subplots(figsize=(13, 3.0)); ax.axis("off"); ax.set_xlim(0, width); ax.set_ylim(0, 3)
    x = 0.1; prev = None
    centers = []
    for t, fc in blocks:
        _box(ax, x, 1.0, w, 1.0, t, fc=fc, fs=7)
        centers.append(x + w / 2)
        if prev is not None:
            _arrow(ax, (prev, 1.5), (x, 1.5))
        prev = x + w; x = prev + gap
    ax.text((centers[1] + centers[3]) / 2, 2.45, "Encoder", ha="center", fontsize=10, weight="bold", color="#33485e")
    ax.text((centers[7] + centers[9]) / 2, 2.45, "Decoder", ha="center", fontsize=10, weight="bold", color="#8a4b1e")
    ax.text(width / 2, 0.45, "dilations $(1,2,4)$ encode; reversed $(4,2,1)$ decode  ·  MSE reconstruction loss",
            ha="center", fontsize=8, style="italic")
    _save(fig, "fig_tcn_arch")


def fig_residual():
    seq = ["Dilated\nconv", "BN", "ReLU", "Dropout", "Dilated\nconv", "LN"]
    yb, hb, ymid = 0.95, 0.9, 1.40
    x = 1.0
    _x_in = 0.0
    fig, ax = plt.subplots(figsize=(11, 2.8)); ax.axis("off")
    _box(ax, _x_in, yb, 0.8, hb, "$X^{(l)}$", fc="#eee")
    _arrow(ax, (0.8, ymid), (x, ymid)); prev = x
    for s in seq:
        _box(ax, x, yb, 1.1, hb, s, fc="#dbe9f6", fs=7)
        if prev != x:
            _arrow(ax, (prev, ymid), (x, ymid))
        prev = x + 1.1; x = prev + 0.2
    cx = x + 0.25
    ax.add_patch(Circle((cx, ymid), 0.22, fc="#fff2cc", ec="#33485e"))
    ax.text(cx, ymid, "+", ha="center", va="center")
    _arrow(ax, (prev, ymid), (cx - 0.22, ymid))
    _box(ax, cx + 0.55, yb, 1.1, hb, "ReLU\n$X^{(l+1)}$", fc="#d8f0d8", fs=7)
    _arrow(ax, (cx + 0.22, ymid), (cx + 0.55, ymid))
    # clean skip connection routed below the main path
    ax.plot([0.4, 0.4, cx, cx], [yb, 0.55, 0.55, ymid - 0.22], color="#a33", lw=1.2, ls="--")
    ax.add_patch(FancyArrowPatch((cx, 0.62), (cx, ymid - 0.22), arrowstyle="-|>", mutation_scale=10, color="#a33"))
    ax.text((0.4 + cx) / 2, 0.30, "skip connection (1$\\times$1 conv if channels differ)",
            ha="center", fontsize=7.5, color="#a33")
    ax.set_xlim(-0.3, cx + 2.0); ax.set_ylim(0, 2.4)
    _save(fig, "fig_residual")


def fig_dilated():
    fig, ax = plt.subplots(figsize=(8, 3.4)); ax.axis("off"); ax.set_xlim(-0.5, 16); ax.set_ylim(-0.5, 3.6)
    T = 16
    dil = [1, 2, 4]
    ys = [0, 1.2, 2.4, 3.4]
    for lvl, y in enumerate(ys):
        for t in range(T):
            ax.add_patch(Circle((t, y), 0.12, fc="#33485e" if (lvl == 0 or t == T - 1) else "#9bb4cc", ec="none"))
        if lvl < 3:
            ax.text(-0.4, (ys[lvl] + ys[lvl + 1]) / 2, f"$\\theta{{=}}{dil[lvl]}$", fontsize=8, ha="right")
    # causal dilated edges into the last node of each upper level
    for lvl, d in enumerate(dil):
        for k in range(3):
            src = (T - 1) - k * d
            if src >= 0:
                ax.plot([src, T - 1], [ys[lvl], ys[lvl + 1]], color="#a33", lw=0.8)
    ax.text(8, -0.45, "time $\\rightarrow$ (causal: output depends only on current and past inputs)",
            ha="center", fontsize=8, style="italic")
    ax.text(8, 3.55, "Stacked dilated causal convolutions: receptive field grows as $1+(\\psi-1)\\sum_l\\theta_l$",
            ha="center", fontsize=8)
    _save(fig, "fig_dilated")


if __name__ == "__main__":
    fig_network(); fig_threat(); fig_tcn_arch(); fig_residual(); fig_dilated()
    print("schematics done")
