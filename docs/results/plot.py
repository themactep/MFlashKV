#!/usr/bin/env python3
"""Render the large-model feasibility charts from stream.json."""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

BLUE, GREY, ORANGE, RED = "#2b6cb0", "#718096", "#dd6b20", "#c53030"
ROOT = pathlib.Path(__file__).resolve().parent
DATA = json.loads((ROOT / "stream.json").read_text())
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


# Streaming tier
chunks = DATA["chunks_mb"]
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=140)
x = np.arange(len(chunks))
for values, color, label, marker in [
    (DATA["ssd_gibs"], BLUE, "MFlashKV SSD", "o"),
    (DATA["host_gibs"], GREY, "pinned host \u2192 HBM", "s"),
]:
    ax.plot(x, values, color=color, marker=marker, linewidth=2, markersize=5, label=label)
    for xi, value in zip(x, values):
        ax.annotate(f"{value:.2f}", (xi, value), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7, color=color)
ax.set_xticks(x)
ax.set_xticklabels([f"{c} MB" for c in chunks])
ax.set_ylabel("GiB/s")
ax.set_ylim(0, 6.4)
ax.grid(axis="y", color="#edf2f7")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower center", ncol=2)
ax.set_title("Layer-sized streaming, 8 GiB region, one queue, 3 passes", loc="left",
             fontsize=10, fontweight="bold")
save(fig, "stream-tier")

# Model fit
models = DATA["models"]
fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=140)
colors = {"vram": BLUE, "host": GREY, "ssd": ORANGE, "none": RED}
xs = np.arange(len(models))
values = [m["gib"] for m in models]
bars = ax.bar(xs, values, color=[colors[m["fit"]] for m in models], width=0.72)
ax.set_yscale("log")
ax.set_ylim(8, 600)
for bar, value in zip(bars, values):
    ax.annotate(f"{value:.0f}", (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7)
caps = DATA["capacities_gib"]
for value, color, label in [
    (caps["vram"], BLUE, "4\u00d7V100 HBM 64 GiB"),
    (caps["host"], GREY, "host DRAM 112.6 GiB"),
    (caps["ssd"], ORANGE, "SSD 222 GiB"),
]:
    ax.axhline(value, color=color, linestyle="--", linewidth=1)
    ax.annotate(label, (-0.55, value), xytext=(0, 3), textcoords="offset points",
                ha="left", fontsize=7, color=color)
ax.set_xticks(xs)
ax.set_xticklabels([m["label"] for m in models], rotation=25, ha="right")
ax.set_ylabel("model size (GiB, log)")
ax.grid(axis="y", color="#edf2f7")
ax.set_axisbelow(True)
ax.legend(
    handles=[
        Patch(color=BLUE, label="fits VRAM"),
        Patch(color=GREY, label="host-offload"),
        Patch(color=ORANGE, label="SSD-backed"),
        Patch(color=RED, label="no tier"),
    ],
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.30),
    ncol=4,
    fontsize=7,
)
ax.set_title("Model size vs. storage tier (FP16 unless noted)", loc="left", fontsize=10,
             fontweight="bold")
save(fig, "model-fit")
