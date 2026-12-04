import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

runs = Path(os.environ.get("RUNS", "outputs/muon-radial/runs"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
depth = LinearSegmentedColormap.from_list("depth", ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
matrices = [("attn.q", "Query"), ("attn.k", "Key"), ("attn.v", "Value"),
            ("attn.proj", "Attention output"), ("mlp.fc", "MLP up-projection"), ("mlp.proj", "MLP down-projection")]

read = lambda folder: {r["step"]: r for r in map(json.loads, (runs / folder / "norms.jsonl").open())}
F, L = read("s1-lr0.0275-postnorm-runpod"), read("s1-lr0.0275-hyperradius-runpod")
steps = sorted(s for s in F.keys() & L.keys() if s < 3250)  # at the last update the LR is ~1e-5 and rounding dominates the angle
angle = lambda R, name: np.array([R[s]["matrices"][name]["angle_radians"] for s in steps])

fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.2), sharex=True, sharey=True)
fig.subplots_adjust(left=.07, right=.9, top=.84, bottom=.09, wspace=.12, hspace=.3)
fig.text(.07, .965, "Angle turned per update, learned radius ÷ fixed radius", size=19, weight="bold", color=INK)
fig.text(.07, .925, "Seed 1  ·  both runs resumed at update 975  ·  peak Muon LR 0.0275  ·  one line per transformer block  ·  1 = same rotation; below 1 = the learned run turns slower",
         size=10.5, color=MUTED)
for ax, (key, title) in zip(axes.flat, matrices):
    ax.axhline(1, color=MUTED, lw=1, zorder=1)
    for b in range(12):
        name = f"blocks.{b}.{key}.weight"
        ax.plot(steps, angle(L, name) / angle(F, name), color=depth(b / 11), lw=1.5, zorder=2)
    ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK)
    ax.set_xticks([1000, 1750, 2500, 3250])
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9.5)
for ax in axes[1]:
    ax.set_xlabel("Training update", color=INK)
for ax in axes[:, 0]:
    ax.set_ylabel("Angle, learned ÷ fixed", color=INK)
bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=BoundaryNorm(np.arange(-.5, 12), depth.N), cmap=depth),
                   cax=fig.add_axes([.92, .09, .012, .75]), ticks=range(12))
bar.set_label("Transformer block", color=INK)
bar.ax.tick_params(colors=MUTED, labelsize=9, length=0)
bar.outline.set_visible(False)
fig.savefig("outputs/muon-radial/angle-ratio-by-matrix-seed1.png", dpi=160, bbox_inches="tight", pad_inches=.16)

for key, title in matrices:
    end = [angle(L, f"blocks.{b}.{key}.weight")[-1] / angle(F, f"blocks.{b}.{key}.weight")[-1] for b in range(12)]
    print(f"{title:20s} at update {steps[-1]}:", " ".join(f"{x:.2f}" for x in end))
