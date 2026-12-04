# Muon weight-decay rules: tuned-LR sweep (0.0225, 0.025, 0.0275)

**What this run changes:** plain Track 3 Muon, but the weight-decay strength $`\lambda`$ follows one of three rules: fixed (the baseline), proportional to the scheduled learning rate, or proportional plus a radial correction. Each rule is run at three peak learning rates and two seeds (18 runs).

## Update rule

For each hidden weight matrix $`W_t \in \mathbb{R}^{m \times n}`$ (summed-over-tokens gradient $`G_t`$, step $`t`$, update number $`t+1`$):

```math
\begin{aligned}
B_t &= \mu B_{t-1} + (1-\mu)\, G_t \\
N_t &= (1-\mu)\, G_t + \mu B_t \\
Q_t &= \sqrt{\max(1, m/n)}\; \operatorname{msign}(N_t) \\
\gamma_t &= \gamma_{\text{peak}} \cdot \min\left(1,\ \frac{1 - t/3250}{0.7}\right), \qquad k_t = \gamma_t / \gamma_{\text{peak}} \\
b_t &= \frac{\langle W_t, Q_t \rangle}{\lVert W_t \rVert^2} \\
W_{t+1} &= (1 - \gamma_t \lambda_t)\, W_t - \gamma_t Q_t
\end{aligned}
```

with one of three weight-decay rules, used from the first update (no delayed switch):

```math
\begin{aligned}
\text{baseline (fixed):} \quad & \lambda_t = 0.05 \\
\text{scheduled (LR-proportional):} \quad & \lambda_t = 0.05\, k_t \\
\text{radial (corrected):} \quad & \lambda_t = 0.05\, k_t + (k_t - 1)\, b_t
\end{aligned}
```

Source: `train.py:L178-L203` (msign and Muon proposal), `train.py:L232-L255` (decay rules and step), `train.py:L392-L401` (LR schedule).

| Symbol | Meaning |
|---|---|
| $`W_t`$ | One hidden weight matrix (72 in total: q, k, v, attention output, MLP in, MLP out in each of 12 blocks) |
| $`G_t`$ | Gradient of the loss summed over the 524,288 tokens of the batch |
| $`B_t`$, $`N_t`$ | Momentum buffer, and the Nesterov blend of momentum with the fresh gradient |
| $`\mu`$ | Momentum coefficient, 0.95 |
| $`\operatorname{msign}`$ | "Matrix sign": keeps a matrix's directions but sets every singular value to 1. Approximated with 12 bf16 Newton–Schulz iterations, coefficients (2, −1.5, 0.5) |
| $`Q_t`$ | The Muon proposal: the step Muon would take |
| $`\gamma_t`$ | Matrix learning rate: flat at $`\gamma_{\text{peak}}`$ for the first 30% of training, then linear to 0 |
| $`k_t`$ | How far the LR has cooled down: 1 during the flat phase, falling to 0 at the end |
| $`b_t`$ | How much of the Muon step points along $`W`$ itself (the "radial" part), relative to $`W`$'s size |
| $`\lambda_t`$ | Weight-decay strength. Reference decay 0.05; the reference LR is each run's own $`\gamma_{\text{peak}}`$ |
| $`\lVert \cdot \rVert`$, $`\langle \cdot,\cdot \rangle`$ | Frobenius norm (square root of the sum of squared entries) and entrywise inner product |

The three rules coincide during the flat-LR prefix ($`k_t = 1`$). The radial rule may make $`\lambda_t`$ negative; that is allowed and not clipped. If $`\lVert W_t \rVert = 0`$, $`b_t`$ is set to 0. A logged "exact root" diagnostic (`train.py:L256-L265`) is not used for training.

## Settings

- Model: modded-nanogpt Track 3 GPT, 12 blocks, width 768, sequence length 1024.
- 3,250 updates of 524,288 tokens (1,703,936,000 tokens); validation on 10,485,760 held-out tokens.
- Peak matrix LR $`\gamma_{\text{peak}} \in`$ {0.0225, 0.025, 0.0275}; seeds 0 and 1; same data order for every arm.
- Auxiliary AdamW (embedding / head / scalars): LR 0.7 / 0.004 / 0.015, betas (0.8, 0.95), eps 1e-10, weight decay 0.001, same schedule.
- Hardware: 8 × H100 per run, image `sl-probe-torch211`.
- Trainer SHA256 `4114f6bff01334cc8c7f5233ea477be08fe401547bc4681a57938ef1eddee169`.

## Results

Validation loss after update 3,250. Lower is better.

| Peak LR | Seed | Fixed decay | LR-proportional | Radially corrected | Files |
|---:|---:|---:|---:|---:|---|
| 0.0225 | 0 | 3.277668 | 3.275827 | 3.276724 | [base](runs/s0-lr0.0225-baseline/result.json) · [sched](runs/s0-lr0.0225-scheduled/result.json) · [radial](runs/s0-lr0.0225-radial/result.json) |
| 0.0225 | 1 | 3.279226 | 3.276995 | 3.278090 | [base](runs/s1-lr0.0225-baseline/result.json) · [sched](runs/s1-lr0.0225-scheduled/result.json) · [radial](runs/s1-lr0.0225-radial/result.json) |
| 0.025 | 0 | 3.278141 | 3.275482 | 3.276856 | [base](runs/s0-lr0.025-baseline/result.json) · [sched](runs/s0-lr0.025-scheduled/result.json) · [radial](runs/s0-lr0.025-radial/result.json) |
| 0.025 | 1 | 3.279149 | 3.276668 | 3.277917 | [base](runs/s1-lr0.025-baseline/result.json) · [sched](runs/s1-lr0.025-scheduled/result.json) · [radial](runs/s1-lr0.025-radial/result.json) |
| 0.0275 | 0 | 3.277479 | **3.274071** | 3.275748 | [base](runs/s0-lr0.0275-baseline/result.json) · [sched](runs/s0-lr0.0275-scheduled/result.json) · [radial](runs/s0-lr0.0275-radial/result.json) |
| 0.0275 | 1 | 3.279393 | 3.276124 | 3.277819 | [base](runs/s1-lr0.0275-baseline/result.json) · [sched](runs/s1-lr0.0275-scheduled/result.json) · [radial](runs/s1-lr0.0275-radial/result.json) |

Best two-seed mean: LR-proportional decay at 0.0275, 3.275097. The radial correction beat fixed decay in 6/6 matched pairs and beat LR-proportional decay in 0/6. Full discussion, norms and signed-decay statistics: [report.md](report.md).

The seed-0, LR-0.0275 LR-proportional run lost its GPU after update 2347 and was resumed from its update-2000 checkpoint with exact replay; the original attempts are in `runs/s0-lr0.0275-scheduled/attempt-1/` and `attempt-2/`.

## Files

- [experiment.md](experiment.md): design and pre-registered rules.
- [report.md](report.md): results, norm diagnostics, verification and compute.
- [train.py](train.py): the trainer that was run (`--mode baseline|scheduled|radial`).
- [results.csv](results.csv): one row per run (loss, compute, checkpoint path, λ range, norm changes).
- [paired-results.csv](paired-results.csv), [method-means.csv](method-means.csv): matched differences and per-method means.
- [curves.csv](curves.csv), [relative-updates.csv](relative-updates.csv): aggregate curves and relative update sizes.
- [lr-sweep.png](lr-sweep.png), [cooldown-diagnostics.png](cooldown-diagnostics.png), [relative-weight-updates.png](relative-weight-updates.png): figures.
- `runs/<seed>-lr<LR>-<method>/`: `result.json`, `validation.jsonl.gz`, per-matrix `norms.jsonl.gz`, `console.log.gz`. `runs/smoke*` are GPU smoke tests, not results. `*-error.json` files record infrastructure retries.
- [verification.json](verification.json), [source-audit.json](source-audit.json), `cpu-tests.log.gz`, `final-audit.log.gz`: checks.
