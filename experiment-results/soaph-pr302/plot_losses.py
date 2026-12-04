# Plots training and validation loss for the three SOAPH runs in this folder.
# Run from this directory: uv run --with matplotlib python plot_losses.py
import json
import matplotlib.pyplot as plt

RUNS = [  # (folder, label, color): categorical slots 1-3
    ("pr302_baseline", "PR #302 SOAPH baseline", "#257de0"),
    ("pr302_slow_ema_bs090_blr095_vg0", "Slow-EMA, γ = 0", "#f47230"),
    ("pr302_slow_ema_bs090_blr095_vg001", "Slow-EMA, γ = 0.01", "#00b894"),
]
SOURCES = [  # (file, loss key, name, output png)
    ("validation.jsonl", "val_loss", "Validation loss", "validation-loss.png"),
    ("diagnostics.jsonl", "train_loss", "Training loss (one batch)", "training-loss.png"),
]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})

for file, key, name, out in SOURCES:
    curves = {}
    for folder, _, _ in RUNS:
        rows = [json.loads(line) for line in open(f"{folder}/{file}")]
        curves[folder] = {r["step"]: r[key] for r in rows}

    fig, (ax_loss, ax_gap) = plt.subplots(1, 2, figsize=(11, 4))
    base = curves[RUNS[0][0]]
    for folder, label, color in RUNS:
        steps = sorted(s for s in curves[folder] if s >= 250)
        ax_loss.plot(steps, [curves[folder][s] for s in steps], color=color, lw=2, label=label)
        shared = [s for s in steps if s in base]
        ax_gap.plot(shared, [curves[folder][s] - base[s] for s in shared], color=color, lw=2,
                    marker="o", ms=4, label=label)

    ax_loss.set(title=f"{name}, from step 250", xlabel="step", ylabel=name.split(" (")[0].lower())
    ax_gap.set(title="Run minus baseline (above 0 = worse)", xlabel="step",
               ylabel="difference")
    for ax in (ax_loss, ax_gap):
        ax.grid(color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
    ax_loss.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    print("wrote", out)
