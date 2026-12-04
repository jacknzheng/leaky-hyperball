import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

real = json.loads(Path("outputs/muon-radial/block-outputs-real-text-seed1.json").read_text())  # from measure_block_outputs.py
out = Path("outputs/muon-radial/block-output-absolute-seed1.png")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
runs = [("fixed", "Fixed radius", "#a44b24", "--", "white"), ("learned", "Learned radius", "#008c99", "-", None)]
blocks = range(12)
r = real["rms"]

fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), sharex=True)
fig.subplots_adjust(left=.075, right=.985, top=.8, bottom=.14, wspace=.16, hspace=.32)
fig.text(.075, .96, "Block output size: raw vs relative to the residual stream", size=19, weight="bold", color=INK)
fig.text(.075, .922, f"Seed 1  ·  final checkpoints at update 3250  ·  {real['tokens']:,} FineWeb validation tokens  ·  size = root-mean-square of the output",
         size=11, color=MUTED)
fig.legend(handles=[Line2D([0], [0], color=c, ls=ls, lw=2, marker="o", ms=7, mfc=mfc or c, mec=c, mew=1.8, label=label) for _, label, c, ls, mfc in runs],
           loc="upper left", bbox_to_anchor=(.066, .905), frameon=False, ncol=2, labelcolor=INK)
for col, (part, name, stream) in enumerate([("attn", "Attention", "resid_attn"), ("mlp", "MLP", "resid_mlp")]):
    for key, label, c, ls, mfc in runs:
        axes[0, col].plot(blocks, r[key][part], color=c, ls=ls, lw=2, marker="o", ms=7, mfc=mfc or c, mec=c, mew=1.8)
        axes[1, col].plot(blocks, [o / s for o, s in zip(r[key][part], r[key][stream])], color=c, ls=ls, lw=2, marker="o", ms=7, mfc=mfc or c, mec=c, mew=1.8)
    axes[0, col].set_title(f"{name}: raw output size", loc="left", fontsize=11.5, weight="bold", color=INK)
    axes[1, col].set_title(f"{name}: output size ÷ residual stream size", loc="left", fontsize=11.5, weight="bold", color=INK)
    axes[1, col].set_xlabel("Transformer block", color=INK)
for ax in axes.flat:
    ax.set_xticks(list(blocks))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9.5)
axes[0, 0].set_ylabel("Output size", color=INK)
axes[1, 0].set_ylabel("Output ÷ stream", color=INK)
fig.text(.075, .015, "Bottom row: each block's output divided by the size of the residual stream it is added to. Blocks read the stream through RMSNorm,\nso only this relative size changes what later blocks see.",
         fontsize=9, color=MUTED, va="bottom")
fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=.16)

for part, stream in (("attn", "resid_attn"), ("mlp", "resid_mlp")):
    print(part)
    for b in blocks:
        f, l = r["fixed"][part][b], r["learned"][part][b]
        print(f"  block {b:2d}  raw fixed {f:7.3f} learned {l:7.3f} | relative fixed {f / r['fixed'][stream][b]:.3f} learned {l / r['learned'][stream][b]:.3f}")
