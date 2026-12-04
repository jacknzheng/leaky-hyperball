import json
import os
from pathlib import Path

import torch

os.environ.setdefault("MPLCONFIGDIR", str(Path("work/mpl-cache").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

runs = Path(os.environ.get("RUNS", "outputs/muon-radial/runs"))
out = Path("outputs/muon-radial/block-output-scale-seed1.png")
real = json.loads(Path("outputs/muon-radial/block-outputs-real-text-seed1.json").read_text())  # from measure_block_outputs.py
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RADIUS, TEAL = "#8a8984", "#008c99"

load = lambda p: {n: v.float() for n, v in torch.load(p, map_location="cpu", weights_only=True)["model"].items()}
F = load(runs / "s1-lr0.0275-postnorm-runpod/step-3250/common.pt")
L = load(runs / "s1-lr0.0275-hyperradius-runpod/step-3250/common.pt")

# Unit-RMS random inputs stand in for the RMS-normalized residual stream. Attention mixing is ignored.
torch.manual_seed(0)
X = torch.randn(4096, 768)
X = X / X.square().mean(-1, keepdim=True).sqrt()
rms = lambda v: v.square().mean().sqrt().item()

def attention(m, b):
    p = lambda n: m[f"blocks.{b}.{n}"]
    return (X * p("norm1.gains") @ p("attn.v.weight").T + p("attn.v.bias")) @ p("attn.proj.weight").T + p("attn.proj.bias")

def mlp(m, b):
    p = lambda n: m[f"blocks.{b}.{n}"]
    return (X * p("norm2.gains") @ p("mlp.fc.weight").T + p("mlp.fc.bias")).relu().square() @ p("mlp.proj.weight").T + p("mlp.proj.bias")

radius = lambda b, n: L[f"blocks.{b}.{n}.weight"].norm().item() / F[f"blocks.{b}.{n}.weight"].norm().item()
blocks = range(12)
ratio = lambda key: [l / f for l, f in zip(real["rms"]["learned"][key], real["rms"]["fixed"][key])]
panels = [
    ("Attention",
     [radius(b, "attn.v") * radius(b, "attn.proj") for b in blocks],
     [rms(attention(L, b)) / rms(attention(F, b)) for b in blocks],
     ratio("attn"), [o / r for o, r in zip(ratio("attn"), ratio("resid_attn"))]),
    ("MLP",
     [radius(b, "mlp.fc") ** 2 * radius(b, "mlp.proj") for b in blocks],
     [rms(mlp(L, b)) / rms(mlp(F, b)) for b in blocks],
     ratio("mlp"), [o / r for o, r in zip(ratio("mlp"), ratio("resid_mlp"))]),
]

def style(ax, ticks):
    ax.axhline(1, color=MUTED, lw=1, zorder=1)
    ax.set_xticks(list(blocks))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}×")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9.5)

fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.4), sharey="row", height_ratios=[1.35, 1])
fig.subplots_adjust(left=.085, right=.985, top=.82, bottom=.13, wspace=.08, hspace=.42)
fig.text(.085, .965, "Block output size with learned radii, on real text", size=19, weight="bold", color=INK)
fig.text(.085, .93, f"Seed 1  ·  final checkpoints at update 3250  ·  learned run ÷ fixed run  ·  {real['tokens']:,} FineWeb validation tokens  ·  1× = same",
         size=11, color=MUTED)
fig.legend(handles=[Line2D([0], [0], marker="o", ls="", ms=8, mfc="white", mec=RADIUS, mew=2, label="Matrix sizes alone"),
                    Line2D([0], [0], marker="o", ls="", ms=8, mfc="white", mec=TEAL, mew=2, label="Gains included, random inputs (earlier estimate)"),
                    Line2D([0], [0], marker="o", ls="", ms=8, color=TEAL, label="Real text")],
           loc="upper left", bbox_to_anchor=(.076, .915), frameon=False, ncol=3, labelcolor=INK)
for col, (name, matrices, estimate, text, relative) in enumerate(panels):
    ax = axes[0, col]
    ax.scatter(blocks, matrices, s=60, facecolors="white", edgecolors=RADIUS, linewidths=2, zorder=3)
    ax.scatter(blocks, estimate, s=60, facecolors="white", edgecolors=TEAL, linewidths=2, zorder=4)
    ax.scatter(blocks, text, s=60, color=TEAL, edgecolors="white", linewidths=1.5, zorder=5)
    ax.set_title(f"{name}: output size", loc="left", fontsize=11.5, weight="bold", color=INK)
    style(ax, [.75, 1, 1.5, 2, 2.5])
    ax = axes[1, col]
    ax.plot(blocks, relative, color=TEAL, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3)
    ax.set_title(f"{name}: output size ÷ residual stream size", loc="left", fontsize=11.5, weight="bold", color=INK)
    ax.set_xlabel("Transformer block", color=INK)
    style(ax, [.8, .9, 1, 1.1, 1.2, 1.3])
axes[0, 0].set_ylabel("Learned ÷ fixed", color=INK)
axes[1, 0].set_ylabel("Learned ÷ fixed", color=INK)
fig.text(.085, .015, "Bottom row: each output's size relative to the residual stream it is added to. Every block reads the stream through RMSNorm, so the stream's overall size cancels\nand only these relative sizes change what later blocks see.",
         fontsize=9, color=MUTED, va="bottom")
fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=.16)

for name, matrices, estimate, text, relative in panels:
    print(name)
    for b in blocks:
        print(f"  block {b:2d}  matrices {matrices[b]:.3f}  random {estimate[b]:.3f}  real {text[b]:.3f}  relative to stream {relative[b]:.3f}")
