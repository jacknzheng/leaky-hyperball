import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

real = json.loads(Path("outputs/muon-radial/block-outputs-real-text-seed1.json").read_text())  # from measure_block_outputs.py
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
runs = [("fixed", "Fixed radius", "#a44b24", "--"), ("learned", "Learned radius", "#008c99", "-")]
blocks = range(12)
# (key in results, title, which stream the block reads)
matrices = [("q", "Query (attn.q)", "resid_attn"), ("k", "Key (attn.k)", "resid_attn"), ("v", "Value (attn.v)", "resid_attn"),
            ("attn", "Attention output (attn.proj)", "resid_attn"), ("fc", "MLP input (mlp.fc)", "resid_mlp"), ("mlp", "MLP output (mlp.proj)", "resid_mlp")]

fig, axes = plt.subplots(2, 3, figsize=(13.6, 8.4))
fig.subplots_adjust(left=.07, right=.985, top=.8, bottom=.1, wspace=.22, hspace=.42)
fig.text(.07, .965, "Matrix output size ÷ residual stream size", size=19, weight="bold", color=INK)
fig.text(.07, .925, f"Seed 1  ·  final checkpoints at update 3250  ·  {real['tokens']:,} FineWeb validation tokens  ·  RMS of each matrix's output (bias included) ÷ RMS of the stream its block reads",
         size=10.5, color=MUTED)
fig.legend(handles=[Line2D([0], [0], color=c, ls=s, lw=2.2, marker="o", ms=6, label=l) for _, l, c, s in runs],
           loc="upper left", bbox_to_anchor=(.061, .915), frameon=False, ncol=2, labelcolor=INK)
for ax, (key, title, stream) in zip(axes.flat, matrices):
    for run, label, color, style in runs:
        r = real["rms"][run]
        ax.plot(blocks, [o / s for o, s in zip(r[key], r[stream])], style, color=color, lw=2.2, marker="o", ms=6, mec="white", mew=1.2)
    ax.set_title(title, loc="left", fontsize=11.5, weight="bold", color=INK)
    ax.set_xticks(list(blocks))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
for ax in axes[1]:
    ax.set_xlabel("Transformer block", color=INK)
for ax in axes[:, 0]:
    ax.set_ylabel("Output size ÷ stream size", color=INK)
fig.text(.07, .015, "Only attn.proj and mlp.proj outputs are added to the stream. Query and key outputs are RMS-normalized right after, so their size has no effect; value and MLP-input outputs feed the next matrix.",
         fontsize=9, color=MUTED)
fig.savefig("outputs/muon-radial/output-share-by-matrix-seed1.png", dpi=160, bbox_inches="tight", pad_inches=.16)

for key, title, stream in matrices:
    print(f"{title:30s}", " | ".join(" ".join(f"{o / s:.2f}" for o, s in zip(real['rms'][run][key], real['rms'][run][stream])) for run in ("fixed", "learned")))
