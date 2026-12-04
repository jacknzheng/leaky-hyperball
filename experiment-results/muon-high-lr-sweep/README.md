# Muon weight-decay rules at very high LR (0.35, 0.4)

**What this run changes:** the same three weight-decay rules as the [tuned-LR sweep](../muon-reference-sweep/README.md) (fixed, LR-proportional, radially corrected), run with the identical trainer but at literal peak matrix learning rates 0.35 and 0.4 — over 10× the tuned 0.025.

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

```math
\begin{aligned}
\text{baseline (fixed):} \quad & \lambda_t = 0.05 \\
\text{scheduled (LR-proportional):} \quad & \lambda_t = 0.05\, k_t \\
\text{radial (corrected):} \quad & \lambda_t = 0.05\, k_t + (k_t - 1)\, b_t
\end{aligned}
```

Source: `train.py:L178-L203` (msign and Muon proposal), `train.py:L232-L255` (decay rules and step), `train.py:L392-L401` (LR schedule). This `train.py` is byte-identical to [../muon-reference-sweep/train.py](../muon-reference-sweep/train.py) (SHA256 `4114f6bf…dee169`).

| Symbol | Meaning |
|---|---|
| $`W_t`$ | One hidden weight matrix (72 in total) |
| $`G_t`$ | Gradient of the loss summed over the 524,288 tokens of the batch |
| $`B_t`$, $`N_t`$, $`\mu`$ | Momentum buffer, Nesterov blend, momentum coefficient 0.95 |
| $`\operatorname{msign}`$ | "Matrix sign": sets every singular value to 1 (12 bf16 Newton–Schulz iterations) |
| $`Q_t`$ | The Muon proposal |
| $`\gamma_t`$, $`k_t`$ | Matrix LR (flat 30%, then linear to 0) and its fraction of the peak |
| $`b_t`$ | Radial part of the Muon step relative to $`W`$'s size |
| $`\lambda_t`$ | Weight-decay strength; reference decay 0.05 at reference LR = this run's peak |

## Settings

- 3,250 updates of 524,288 tokens; 10,485,760 validation tokens; 12 blocks, width 768.
- Peak matrix LR 0.35 and 0.4; **seed 1 only**.
- Auxiliary AdamW unchanged from the tuned sweep (0.7 / 0.004 / 0.015, betas (0.8, 0.95), decay 0.001).
- Hardware: 8 × H100 per run.

## Results

Validation loss after update 3,250, seed 1.

| Peak LR | Fixed decay | LR-proportional | Radially corrected | Files |
|---:|---:|---:|---:|---|
| 0.35 | 3.457970 | **3.405584** | 3.443382 | [base](runs/s1-lr0.35-baseline/result.json) · [sched](runs/s1-lr0.35-scheduled/result.json) · [radial](runs/s1-lr0.35-radial/result.json) |
| 0.4 | 3.477322 | 3.421340 | 3.462010 | [base](runs/s1-lr0.4-baseline/result.json) · [sched](runs/s1-lr0.4-scheduled/result.json) · [radial](runs/s1-lr0.4-radial/result.json) |

All arms are far worse than at the tuned LR (about 3.275–3.279). Norm changes and negative-decay counts: [report.md](report.md).

## Files

- [experiment.md](experiment.md): design. [report.md](report.md): results and diagnostics.
- [train.py](train.py): trainer that was run.
- [results.csv](results.csv), [paired-results.csv](paired-results.csv), [method-means.csv](method-means.csv), [curves.csv](curves.csv), [relative-updates.csv](relative-updates.csv): tables.
- [validation-curves.png](validation-curves.png), [relative-weight-updates.png](relative-weight-updates.png): figures.
- `runs/s1-lr<LR>-<method>/`: `result.json`, `validation.jsonl.gz`, per-matrix `norms.jsonl.gz`, `console.log.gz`.
- [planned-runs.json](planned-runs.json), [verification.json](verification.json), [algebra-audit.json](algebra-audit.json), [source-audit.json](source-audit.json), `cpu-tests.log.gz`: plan and checks.
