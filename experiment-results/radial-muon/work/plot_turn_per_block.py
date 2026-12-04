import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.lines import Line2D

root = Path("outputs/muon-radial")
mats = ["attn.q.weight", "attn.k.weight", "attn.v.weight", "attn.proj.weight", "mlp.fc.weight", "mlp.proj.weight"]
keys = [[f"blocks.{b}.{m}" for m in mats] for b in range(12)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LEARNED, FIXED = "#008c99", "#a44b24"
depth = LinearSegmentedColormap.from_list("depth", ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
block_color = [depth(b / 11) for b in range(12)]

# Per run: step, LR, and [step, block, matrix] arrays of radius, sideways move and turn.
runs = {}
for label, folder in (("fixed", "s0-lr0.0275-postnorm"), ("learned", "s0-lr0.0275-hyperradius-runpod")):
    logs = [json.loads(l) for l in (root / "runs" / folder / "norms.jsonl").open()]
    logs = [r for r in logs if r["step"] != 977]  # only the learned run logged 977
    field = lambda f: np.array([[[r["matrices"][k][f] for k in group] for group in keys] for r in logs])
    turn = field("angle_radians")
    runs[label] = dict(step=np.array([r["step"] for r in logs]), lr=np.array([r["lr"] for r in logs]),
                       radius=field("weight_pre"), turn=turn, side=field("weight_post") * np.sin(turn))
F, L = runs["fixed"], runs["learned"]
assert np.array_equal(F["step"], L["step"]) and np.array_equal(F["lr"], L["lr"])
steps, lr = F["step"], F["lr"]

# Block-level turn / LR: the block's six matrices treated as one long vector.
block_ratio = {k: np.linalg.norm(r["side"], axis=2) / np.linalg.norm(r["radius"], axis=2) / lr[:, None] for k, r in runs.items()}
block_radius = {k: np.linalg.norm(r["radius"], axis=2) for k, r in runs.items()}

def clean(ax):
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)

# Figure 1: one panel per block.
fig, axes = plt.subplots(3, 4, figsize=(12, 7.6), sharex=True, sharey=True)
fig.subplots_adjust(left=.075, right=.985, top=.77, bottom=.10, hspace=.62, wspace=.16)
fig.text(.075, .945, "Turn per step ÷ learning rate, by transformer block", size=20, weight="bold", color=INK)
fig.text(.075, .895, "Seed 0  ·  peak Muon LR 0.0275  ·  each block's six matrices combined  ·  labels: learned vs fixed at the last update", size=11, color=MUTED)
fig.legend(handles=[Line2D([0], [0], color=LEARNED, lw=2.2, label="Learned radius"), Line2D([0], [0], color=FIXED, lw=2.2, ls="--", label="Fixed radius")],
           loc="upper left", bbox_to_anchor=(.066, .88), frameon=False, ncol=2, labelcolor=INK)
for b, ax in enumerate(axes.flat):
    ax.plot(steps, block_ratio["fixed"][:, b], "--", color=FIXED, lw=2)
    ax.plot(steps, block_ratio["learned"][:, b], color=LEARNED, lw=2)
    turn_pct = 100 * (block_ratio["learned"][-1, b] / block_ratio["fixed"][-1, b] - 1)
    radius_pct = 100 * (block_radius["learned"][-1, b] / block_radius["fixed"][-1, b] - 1)
    ax.set_title(f"Block {b}", loc="left", fontsize=10.5, weight="bold", color=INK, pad=20)
    ax.text(0, 1.04, f"turn {turn_pct:+.0f}%  ·  radius {radius_pct:+.0f}%", transform=ax.transAxes, fontsize=9, color=MUTED)
    ax.set_xticks([1000, 2000, 3250])
    clean(ax)
fig.text(.018, .43, "Turn ÷ learning rate (radians)", rotation=90, va="center", fontsize=11, color=INK)
fig.text(.53, .03, "Training update", ha="center", fontsize=11, color=INK)
fig.savefig(root / "turn-per-lr-by-block-seed0.png", dpi=160, bbox_inches="tight", pad_inches=.16)

# Figure 2: why the median looked constant, and the exact link to radius.
fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.6))
fig.subplots_adjust(left=.07, right=.9, top=.74, bottom=.13, wspace=.24)
fig.text(.07, .935, "The turn follows the radius exactly", size=20, weight="bold", color=INK)
fig.text(.07, .875, "Seed 0  ·  learned-radius run compared with the fixed-radius run at the same training update", size=11, color=MUTED)

for b in range(12):
    left.plot(steps, block_ratio["learned"][:, b], color=block_color[b], lw=1.6)
median = lambda r: np.median((r["turn"] / lr[:, None, None]).reshape(len(steps), -1), axis=1)
left.plot(steps, median(L), color=INK, lw=2.6)
left.plot(steps, median(F), "--", color=FIXED, lw=2)
left.set_title("The median stays near 0.4 while the blocks fan out", loc="left", fontsize=11.5, weight="bold", color=INK)
left.set_xlabel("Training update", color=INK)
left.set_ylabel("Turn ÷ learning rate (radians)", color=INK)
left.set_xticks([1000, 1500, 2000, 2500, 3250])
left.legend(handles=[Line2D([0], [0], color=INK, lw=2.6, label="Learned radius, median of 72 matrices"),
                     Line2D([0], [0], color=FIXED, lw=2, ls="--", label="Fixed radius, median of 72 matrices"),
                     Line2D([0], [0], color=block_color[6], lw=1.6, label="Learned radius, one line per block")],
            frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
left.set_ylim(top=left.get_ylim()[1] * 1.12)
clean(left)

radius_ratio = L["radius"] / F["radius"]
turn_ratio = L["turn"] / F["turn"]
x = np.linspace(radius_ratio.min() * .98, radius_ratio.max() * 1.02, 200)
right.plot(x, 1 / x, color=MUTED, lw=1.2, zorder=1)
for b in range(12):
    right.scatter(radius_ratio[:, b], turn_ratio[:, b], s=9, color=block_color[b], linewidths=0, zorder=2)
right.scatter([1], [1], s=70, color=FIXED, edgecolors="white", linewidths=1.5, zorder=3)
right.annotate("Fixed radius:\nevery matrix, every update", (1, 1), (1.09, 1.13), fontsize=9.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
right.annotate("gray curve: turn = 1 ÷ radius", (1.35, 1 / 1.35), (1.2, .92), fontsize=9.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
right.set_title(f"All {radius_ratio.size:,} points sit on one curve", loc="left", fontsize=11.5, weight="bold", color=INK)
right.set_xlabel("Radius, learned ÷ fixed", color=INK)
right.set_ylabel("Turn per step, learned ÷ fixed", color=INK)
clean(right)
right.grid(axis="x", color=GRID, lw=.8)

bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=BoundaryNorm(np.arange(-.5, 12), depth.N), cmap=depth),
                   cax=fig.add_axes([.92, .13, .012, .61]), ticks=range(12))
bar.set_label("Block", color=INK)
bar.ax.tick_params(colors=MUTED, labelsize=9, length=0)
bar.outline.set_visible(False)
fig.savefig(root / "turn-vs-radius-seed0.png", dpi=160, bbox_inches="tight", pad_inches=.16)

print("worst gap from the 1/radius curve: %.4f%%" % (100 * np.abs(turn_ratio * radius_ratio - 1)[:-1].max()))
print("learned turn/LR across matrices at the end: %.3f to %.3f" % ((L["turn"][-2] / lr[-2]).min(), (L["turn"][-2] / lr[-2]).max()))
