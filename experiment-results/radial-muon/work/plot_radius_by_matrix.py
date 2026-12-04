import json
import math
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

runs = Path("outputs/muon-radial/runs")
seed = int(os.environ.get("SEED", "1"))
out = Path(f"outputs/muon-radial/radius-replication-by-matrix-seed{seed}.png")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LEARNED, FIXED = "#008c99", "#a44b24"
depth = LinearSegmentedColormap.from_list("depth", ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
types = [("attn.q", "Query"), ("attn.k", "Key"), ("attn.v", "Value"), ("attn.proj", "Attention output"),
         ("mlp.fc", "MLP up-projection"), ("mlp.proj", "MLP down-projection")]
metrics = [("weight", "Weight norm", None, False),
           ("update", "Weight update norm", None, True),
           ("ratio", "Update / starting weight norm", lambda v, _: f"{100 * v:g}%", True),
           ("angle", "Angle turned per update", lambda v, _: f"{v:g}°", True)]

def read(folder):
    logs = sorted((json.loads(l) for l in (runs / folder / "norms.jsonl").read_text().splitlines()), key=lambda r: r["step"])
    val = {int(s): float(v) for s, v in re.findall(r"^step:(\d+)/3250 val_loss:([\d.]+)", (runs / folder / "console.log").read_text(), re.M)}
    steps = [r["step"] for r in logs]
    series = {}
    for t, _ in types:
        for b in range(12):
            m = [r["matrices"][f"blocks.{b}.{t}.weight"] for r in logs]
            series[t, b] = dict(weight=[x["weight_post"] for x in m], update=[x["update_norm"] for x in m],
                                ratio=[x["update_norm"] / x["weight_pre"] for x in m], angle=[math.degrees(x["angle_radians"]) for x in m])
    return dict(steps=steps, series=series, train=[r.get("train_loss") for r in logs], val=sorted(val.items()))

folders = {0: ("s0-lr0.0275-hyperradius-runpod", "s0-lr0.0275-postnorm"), 1: ("s1-lr0.0275-hyperradius-runpod", "s1-lr0.0275-postnorm-runpod")}[seed]
data = {"learned": read(folders[0]), "fixed": read(folders[1])}

def clean(ax):
    ax.set_xlim(940, 3280)
    ax.set_xticks([1000, 1750, 2500, 3250])
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)

fig = plt.figure(figsize=(20, 17))
grid = fig.add_gridspec(5, 6, left=.05, right=.94, top=.9, bottom=.04, hspace=.5, wspace=.28, height_ratios=[1, 1, 1, 1, 1])
fig.text(.05, .965, f"Learning the radius on seed {seed}, every matrix", size=24, weight="bold", color=INK)
fig.text(.05, .945, "Both runs resumed at update 975  ·  peak Muon LR 0.0275  ·  one line per transformer block, light = early, dark = late", size=12.5, color=MUTED)
fig.legend(handles=[Line2D([0], [0], color=INK, lw=1.6, label="Learned radius"), Line2D([0], [0], color=INK, lw=1.2, ls="--", label="Fixed radius")],
           loc="upper left", bbox_to_anchor=(.045, .938), frameon=False, ncol=2, fontsize=11.5, labelcolor=INK)

for col, (key, title) in enumerate([("val", "Validation loss"), ("train", "Training batch loss")]):
    ax = fig.add_subplot(grid[0, 3 * col:3 * col + 3])
    for run, color, ls in (("learned", LEARNED, "-"), ("fixed", FIXED, "--")):
        d = data[run]
        x, y = zip(*d["val"]) if key == "val" else (d["steps"], d["train"])
        if None in y:
            ax.text(.5, .5, "Not logged for this seed", transform=ax.transAxes, ha="center", va="center", fontsize=12, color=MUTED)
            continue
        ax.plot(x, y, color=color, ls=ls, lw=1.8, label="Learned radius" if run == "learned" else "Fixed radius")
    ax.set_title(title, loc="left", fontsize=12.5, weight="bold", color=INK)
    if col == 0:
        ax.legend(frameon=False, fontsize=10, labelcolor=INK)
    clean(ax)

for row, (metric, title, fmt, log) in enumerate(metrics, start=1):
    for col, (t, name) in enumerate(types):
        ax = fig.add_subplot(grid[row, col])
        for b in range(12):
            color = depth(b / 11)
            ax.plot(data["fixed"]["steps"], data["fixed"]["series"][t, b][metric], color=color, ls="--", lw=.9, alpha=.85)
            ax.plot(data["learned"]["steps"], data["learned"]["series"][t, b][metric], color=color, lw=1.2)
        ax.set_title(f"{name}\n{title}" if row == 1 else title, loc="left", fontsize=10.5 if row > 1 else 11.5, weight="bold", color=INK)
        if log:
            ax.set_yscale("log")
        if fmt:
            ax.yaxis.set_major_formatter(FuncFormatter(fmt))
        if row == len(metrics):
            ax.set_xlabel("Training update", color=INK, fontsize=10)
        clean(ax)

bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=BoundaryNorm([i - .5 for i in range(13)], depth.N), cmap=depth),
                   cax=fig.add_axes([.955, .04, .008, .66]), ticks=range(12))
bar.set_label("Transformer block", color=INK, fontsize=11)
bar.ax.tick_params(colors=MUTED, labelsize=9, length=0)
bar.outline.set_visible(False)
fig.savefig(out, dpi=130, bbox_inches="tight", pad_inches=.2)
print("saved", out)
