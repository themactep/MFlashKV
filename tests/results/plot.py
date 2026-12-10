#!/usr/bin/env python3
"""Render the V100 local-NVMe comparison charts from v100-pm9c1a.json.

Pass --png to also write PNG copies (useful for a quick look); the repository
tracks the SVGs.
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

BLUE, GREY, LIGHT = "#2b6cb0", "#718096", "#cbd5e0"
ROOT = pathlib.Path(__file__).resolve().parent
DATA = json.loads((ROOT / "v100-pm9c1a.json").read_text())
SAVE_PNG = "--png" in sys.argv

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e0",
        "axes.labelcolor": "#2d3748",
        "text.color": "#2d3748",
        "xtick.color": "#2d3748",
        "ytick.color": "#2d3748",
    }
)


def save(fig, name):
    fig.savefig(ROOT / f"{name}.svg", format="svg", bbox_inches="tight")
    if SAVE_PNG:
        fig.savefig(ROOT / f"{name}.png", format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def label_bars(ax, bars, values, fmt="{:.1f}"):
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=7,
            color="#2d3748",
        )


# --- Cold 1 GB reads -------------------------------------------------------
mk = DATA["read_1g"]["mflashkv"]
fi = DATA["read_1g"]["fio"]
positions = [0, 1, 2, 4, 5, 6, 7]
labels = [e["label"] for e in mk + fi]
colors = [BLUE] * len(mk) + [GREY] * len(fi)
iops = [e["kIOPS"] for e in mk + fi]
gibs = [e["GiB_s"] for e in mk + fi]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), dpi=140)
for ax, values, title, fmt in [
    (axes[0], iops, "Throughput (kIOPS)", "{:.0f}"),
    (axes[1], gibs, "Throughput (GiB/s)", "{:.2f}"),
]:
    bars = ax.bar(positions, values, color=colors, width=0.82)
    label_bars(ax, bars, values, fmt)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", color="#edf2f7")
    ax.set_axisbelow(True)
    ax.axvline(3, color="#e2e8f0", linewidth=1, linestyle="--")
axes[0].legend(
    handles=[Patch(color=BLUE, label="mflashkv local"), Patch(color=GREY, label="fio, stock nvme")],
    frameon=False,
    loc="upper right",
)
fig.suptitle(
    "Cold 4 KiB reads, 1 GB working set, QD256 (V100 + PM9C1a, PCIe 3.0 x4)",
    x=0.01,
    ha="left",
    fontsize=11,
    fontweight="bold",
)
save(fig, "read-throughput")

# --- Durable writes and single-request latency ----------------------------
wmk = DATA["writes_64m"]["mflashkv"]
wfs = DATA["writes_64m"]["fio_fsync_4jobs"]
wwb = DATA["writes_64m"]["fio_writeback_4jobs"]
wpos = [0, 1, 2, 4, 5]
wvals = [e["kIOPS"] for e in wmk] + [wfs["kIOPS"], wwb["kIOPS"]]
wlabels = [e["label"] for e in wmk] + [wfs["label"], wwb["label"]]
wcolors = [BLUE] * len(wmk) + [GREY, LIGHT]

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), dpi=140)
bars = left.bar(wpos, wvals, color=wcolors, width=0.82)
label_bars(left, bars, wvals, "{:.0f}")
left.set_xticks(wpos)
left.set_xticklabels(wlabels, rotation=30, ha="right")
left.set_title("Durable 4 KiB writes (kIOPS)", loc="left", fontsize=10, fontweight="bold")
left.set_ylim(0, max(wvals) * 1.18)
left.grid(axis="y", color="#edf2f7")
left.set_axisbelow(True)
left.legend(
    handles=[
        Patch(color=BLUE, label="mflashkv (FUA)"),
        Patch(color=GREY, label="fio fsync"),
        Patch(color=LIGHT, label="fio write-back (not durable)"),
    ],
    frameon=False,
    loc="upper left",
    fontsize=7,
)

lat = DATA["latency_us"]
lpos = [0, 1, 3, 4]
lvals = [lat["read"]["mflashkv"], lat["read"]["fio"], lat["durable_write"]["mflashkv"], lat["durable_write"]["fio"]]
llabels = ["read\nmflashkv", "read\nfio", "FUA write\nmflashkv", "fsync write\nfio"]
lbars = right.bar(lpos, lvals, color=[BLUE, GREY, BLUE, GREY], width=0.82)
right.set_yscale("log")
right.set_ylim(10, 2000)
right.set_xticks(lpos)
right.set_xticklabels(llabels, fontsize=7)
right.set_title("Single-request latency (us)", loc="left", fontsize=10, fontweight="bold")
right.grid(axis="y", color="#edf2f7")
right.set_axisbelow(True)
label_bars(right, lbars, lvals, "{:.0f}")
fig.suptitle(
    "Durable writes and single-request latency (V100, host doorbell relay)",
    x=0.01,
    ha="left",
    fontsize=11,
    fontweight="bold",
)
save(fig, "write-latency")
