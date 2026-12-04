# Radial Muon experiments

These three training entry points are the source snapshots used for the seed-0 comparison on modded-nanogpt Track 3. Run commands from this directory. The trainers check source hashes when loading checkpoints.

| Variant | Trainer in `outputs/muon-radial/` | Mode | Validation loss at 3,250 |
|---|---|---|---|
| MuonC | `train.py` | `adaptive` | 3.27479 |
| Modified MuonH with fixed radius | `train-postnorm.py` | `postnorm` | 3.27473 |
| Modified MuonH with learned radii | `train-hyperradius.py` | `hyperradius` | 3.27475 |

All three use the same seed-0 prefix through update 975, peak Muon learning rate 0.0275 and the original Muon proposal Q after momentum, orthogonalization and matrix-shape scaling. MuonC steps to (1 − γλ)W − γQ, where λ = (γ‖Q‖²/2 − ⟨W,Q⟩)/‖W‖². Modified MuonH rescales W − γQ to the previous matrix norm. The learned variant makes the same update at 976. From 977 it rescales to ‖W‖ exp(−ηᵣ⟨g,W⟩), with the raw mean-per-token training gradient g and ηᵣ = 1.

**What these runs change:** all three runs share the same ordinary Muon prefix (Muon with fixed weight decay 0.05) through update 975. From update 976 on, each run replaces that fixed weight decay with a different rule for controlling the size (Frobenius norm, the "radius") of every hidden weight matrix.

## Update rules

### Shared pieces

For each hidden weight matrix $`W_t \in \mathbb{R}^{m \times n}`$ at step $`t`$ (update number $`t+1`$), with summed-over-tokens gradient $`G_t`$:

```math
\begin{aligned}
B_t &= \mu B_{t-1} + (1-\mu)\, G_t \\
N_t &= (1-\mu)\, G_t + \mu B_t \\
Q_t &= \sqrt{\max(1, m/n)}\; \operatorname{msign}(N_t) \\
g_t &= G_t / 524288 \\
\gamma_t &= \gamma_{\text{peak}} \cdot \min\left(1,\ \frac{1 - t/3250}{0.7}\right)
\end{aligned}
```

Updates 1–975 (all three runs, the shared prefix):

```math
W_{t+1} = (1 - 0.05\,\gamma_t)\, W_t - \gamma_t Q_t
```

Source: `outputs/muon-radial/train.py:L178-L203` (momentum, Nesterov, msign, shape scale), `train.py:L376-L385` (LR schedule), `train.py:L252-L254` and `train.py:L491` (fixed decay before the switch).

| Symbol | Meaning |
|---|---|
| $`W_t`$ | One hidden weight matrix (72 in total: q, k, v, attention output, MLP in, MLP out in each of 12 blocks) |
| $`G_t`$ | Gradient of the loss summed over all 524,288 tokens in the batch |
| $`g_t`$ | The same gradient divided by the token count: the gradient of the average per-token loss |
| $`B_t`$ | Momentum buffer (a running average of past gradients) |
| $`N_t`$ | Nesterov blend: mostly momentum, plus a bit of the fresh gradient |
| $`\operatorname{msign}`$ | "Matrix sign": keeps the directions of a matrix but sets all its singular values to 1. Approximated with 12 bf16 Newton–Schulz iterations, coefficients (2, −1.5, 0.5) |
| $`Q_t`$ | The Muon proposal: the step Muon would take |
| $`\mu`$ | Momentum coefficient, 0.95 |
| $`\gamma_t`$ | Matrix learning rate. Flat at $`\gamma_{\text{peak}} = 0.0275`$ for the first 30% of training, then falls linearly to 0 |
| $`\lVert \cdot \rVert`$ | Frobenius norm: square root of the sum of squared entries. This is the matrix's "radius" |
| $`\langle A, B \rangle`$ | Sum of entrywise products of two matrices |

<a id="muonc-adaptive-radial-weight-decay"></a>

### 1. MuonC with adaptive radial weight decay

Updates 976–3250. The weight-decay strength $`\lambda_t`$ is recomputed every step so that, to first order, the step leaves the squared norm of $`W`$ unchanged:

```math
\begin{aligned}
\lambda_t &= \frac{\tfrac{1}{2}\gamma_t \lVert Q_t \rVert^2 - \langle W_t, Q_t \rangle}{\lVert W_t \rVert^2} \\
W_{t+1} &= (1 - \gamma_t \lambda_t)\, W_t - \gamma_t Q_t
\end{aligned}
```

Source: `outputs/muon-radial/train.py:L231-L254` (mode `adaptive`), switch at `train.py:L491`.

$`\lambda_t`$ is computed in float32 and may be negative, in which case the matrix grows slightly.

<a id="modified-muonh-fixed-radius"></a>

### 2. Modified MuonH with a fixed radius per matrix

Updates 976–3250. Take the ordinary Muon step with no weight decay, then rescale the result back to the norm the matrix had before the step:

```math
\begin{aligned}
V_t &= W_t - \gamma_t Q_t \\
W_{t+1} &= \lVert W_t \rVert \, \frac{V_t}{\lVert V_t \rVert}
\end{aligned}
```

Source: `outputs/muon-radial/train-postnorm.py:L253-L259` (mode `postnorm`), switch at `train-postnorm.py:L504`.

Each matrix keeps the radius it had after update 975 for the rest of training.

<a id="modified-muonh-learned-radius"></a>

### 3. Modified MuonH with a learned radius per matrix

Update 976 is identical to rule 2. From update 977 on, the radius takes one gradient-descent step on its logarithm each update:

```math
\begin{aligned}
V_t &= W_t - \gamma_t Q_t \\
\rho_t &= \langle g_t, W_t \rangle \\
r_{t+1} &= \lVert W_t \rVert \, \exp(-\eta_r \, \rho_t) \\
W_{t+1} &= r_{t+1} \, \frac{V_t}{\lVert V_t \rVert}
\end{aligned}
```

Source: `outputs/muon-radial/train-hyperradius.py:L232-L266` (mode `hyperradius`), switch and `learn_radius` flag at `train-hyperradius.py:L520-L521`. The seed-1 runs used `train-radius-seed1.py:L233-L267`, which has the same update and adds only logging.

| Symbol | Meaning |
|---|---|
| $`\rho_t`$ | $`\langle g_t, W_t \rangle`$ is the derivative of the average loss with respect to $`\log \lVert W \rVert`$. Positive means shrinking this matrix would lower the loss |
| $`\eta_r`$ | Radius learning rate, 1. Constant: it does **not** follow the $`\gamma_t`$ cooldown |
| $`r_{t+1}`$ | The new radius of the matrix |

$`g_t`$ is read from the raw gradient before the momentum code overwrites it, so the radius step uses this batch's gradient, not the momentum.

## Results

Validation loss after update 3,250, peak matrix LR 0.0275.

| Run | Seed 0 | Seed 1 | Files |
|---|---:|---:|---|
| MuonC, adaptive radial weight decay | 3.27479 | 3.27667 | [s0](outputs/muon-radial/runs/s0-lr0.0275-adaptive/result.json) · [s1](outputs/muon-radial/runs/s1-lr0.0275-adaptive/result.json) |
| Modified MuonH, fixed radius | 3.27473 | 3.27664 | [s0](outputs/muon-radial/runs/s0-lr0.0275-postnorm/result.json) · [s1](outputs/muon-radial/runs/s1-lr0.0275-postnorm-runpod/result.json) |
| Modified MuonH, learned radius | 3.27475 | 3.27648 | [s0](outputs/muon-radial/runs/s0-lr0.0275-hyperradius-runpod/result.json) · [s1](outputs/muon-radial/runs/s1-lr0.0275-hyperradius-runpod/result.json) |

All 22 runs, including the MuonC learning-rate sweep and seeds 0–6, are in [all-run-results.csv](outputs/muon-radial/all-run-results.csv). Figures and tables: [outputs/muon-radial/RESULTS.md](outputs/muon-radial/RESULTS.md). More plots: [../muon-radial/](../muon-radial/README.md).


## Reproduce the comparison

The production configuration used eight H100s on a single node, PyTorch 2.11.0 with CUDA 12.8, and W&B offline. Set `DATA` to the directory containing the 19 original FineWeb GPT-2 training shards and the validation shard. The RunPod script pins the dataset revision. Set `CKPT` to a writable checkpoint root with fresh output paths. The first command trains the shared prefix and MuonC branch. The other two resume the saved prefix.

```bash
export WANDB_MODE=offline
trainers=outputs/muon-radial
runs="$trainers/runs"
torchrun --standalone --nproc-per-node=8 "$trainers/train.py" --mode adaptive --data "$DATA" --seed 0 --peak-lr 0.0275 --output "$runs/s0-lr0.0275-adaptive" --checkpoints "$CKPT/adaptive"
torchrun --standalone --nproc-per-node=8 "$trainers/train-postnorm.py" --mode postnorm --data "$DATA" --seed 0 --peak-lr 0.0275 --resume "$CKPT/adaptive/step-975" --output "$runs/s0-lr0.0275-postnorm" --checkpoints "$CKPT/postnorm"
torchrun --standalone --nproc-per-node=8 "$trainers/train-hyperradius.py" --mode hyperradius --radius-lr 1 --data "$DATA" --seed 0 --peak-lr 0.0275 --resume "$CKPT/adaptive/step-975" --output "$runs/s0-lr0.0275-hyperradius-runpod" --checkpoints "$CKPT/hyperradius"
```

The sweep, provider launchers, CPU checks, plots and comparison scripts are in `work/`. Training writes validation and timing under `train.log` and per-matrix measurements under `norms.jsonl`. For the historical comparison scripts, also capture the trainer's console output to `console.log` in its run directory. With both MuonH logs available, run `python work/compare_runpod_hyperradius.py` and `python work/plot_layer_radii.py`. Plotting uses NumPy and Matplotlib.

For the original RunPod transfer workflow, put the host and port in `work/runpod-ssh-endpoint.json` and set `RUNPOD_SSH_KEY` to your local private-key path. `work/stage_runpod.py` retrieves the original Strange Loop prefix and writes the transfer checksum manifest. The historical Strange Loop runners reference the original storage layout. Training data, model checkpoints and credentials are external to this repository.

## CPU checks

```bash
python work/test_radial.py
python work/test_hyperradius.py
```

The trainers derive from Keller Jordan's modded-nanogpt. The upstream license is in `LICENSE.modded-nanogpt`.

## Seed-1 replication

Both radius variants used [the seed-1 trainer](outputs/muon-radial/train-radius-seed1.py). Use the same dataset and eight-GPU configuration above. Create the seed-1 prefix using the first command above with seed 1 and fresh output and checkpoint paths. Resume its step-975 checkpoint for each branch.

```bash
for mode in postnorm hyperradius; do
    out="$runs/s1-lr0.0275-$mode-runpod"
    mkdir -p "$out"
    torchrun --standalone --nproc-per-node=8 "$trainers/train-radius-seed1.py" --mode "$mode" --radius-lr 1 --data "$DATA" --seed 1 --peak-lr 0.0275 --resume "$CKPT/s1-adaptive/step-975" --output "$out" --checkpoints "$CKPT/s1-$mode" > "$out/console.log" 2>&1 || exit 1
done
```

The seed-1 prefix checkpoint root in this example is `$CKPT/s1-adaptive`. Both branches logged 72 matrices at updates 976, 977, and every 25 updates through 3,250. Each sampled training loss is measured on the batch before that update. Validation losses are measured after the indicated update. To rebuild the replication figures and tables from the published logs, run `python work/replicate-s1/report.py` from this directory.
