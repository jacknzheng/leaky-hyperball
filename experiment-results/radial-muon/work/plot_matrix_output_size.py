import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

real = json.loads(Path("outputs/muon-radial/block-outputs-real-text-seed1.json").read_text())  # from measure_block_outputs.py
out = Path("outputs/muon-radial/matrix-output-size-seed1.png")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
runs = [("fixed", "Fixed radius", "#a44b24", "--", "white"), ("learned", "Learned radius", "#008c99", "-", None)]
panels = [("q", "Query", "rescaled right after, so its size has no effect"),
          ("k", "Key", "rescaled right after, so its size has no effect"),
          ("v", "Value", "before attention mixes positions"),
          ("attn", "Attention output projection", "what attention adds to the stream"),
          ("fc", "MLP up-projection", "before ReLU²"),
          ("mlp", "MLP down-projection", "what the MLP adds to the stream")]
blocks = range(12)
r = real["rms"]

fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4), sharex=True)
fig.subplots_adjust(left=.06, right=.985, top=.78, bottom=.12, wspace=.2, hspace=.52)
fig.text(.06, .96, "Output size of every matrix, by block", size=19, weight="bold", color=INK)
fig.text(.06, .922, f"Seed 1  ·  final checkpoints at update 3250  ·  {real['tokens']:,} FineWeb validation tokens  ·  size = root-mean-square of the matrix output, bias included",
         size=11, color=MUTED)
fig.legend(handles=[Line2D([0], [0], color=c, ls=ls, lw=2, marker="o", ms=6, mfc=mfc or c, mec=c, mew=1.6, label=label) for _, label, c, ls, mfc in runs],
           loc="upper left", bbox_to_anchor=(.051, .905), frameon=False, ncol=2, labelcolor=INK)
for ax, (key, name, note) in zip(axes.flat, panels):
    for run, label, c, ls, mfc in runs:
        ax.plot(blocks, r[run][key], color=c, ls=ls, lw=2, marker="o", ms=6, mfc=mfc or c, mec=c, mew=1.6)
    ratio = [l / f for l, f in zip(r["learned"][key], r["fixed"][key])]
    ax.set_title(f"{name}\n\n", loc="left", fontsize=11.5, weight="bold", color=INK)
    ax.text(0, 1.1, note, transform=ax.transAxes, fontsize=9, color=MUTED)
    ax.text(0, 1.03, f"learned ÷ fixed: {min(ratio):.2f}–{max(ratio):.2f}×", transform=ax.transAxes, fontsize=9, color=MUTED)
    ax.set_xticks(list(blocks))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9.5)
for ax in axes[1]:
    ax.set_xlabel("Transformer block", color=INK)
for ax in axes[:, 0]:
    ax.set_ylabel("Output size", color=INK)
fig.text(.06, .015, "Each matrix sees the output of the step before it: query, key, value and the MLP up-projection read the RMSNorm × gains input; the output projection reads the\nattention-mixed values; the MLP down-projection reads the ReLU² output.",
         fontsize=9, color=MUTED, va="bottom")
fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=.16)
