# Tangential Muon: projected vs. constrained direction, with learned radius

**What this run changes:** each hidden matrix is split into a direction and a length. The direction is rotated along a Muon-like step that has no component along $`W`$ (tangential), and the length follows a learned log-radius rule instead of weight decay. Two arms differ only in how the tangential direction is found: **projected** (take the msign direction, remove its radial part) or **constrained** (solve for the best direction that is tangential *and* has spectral norm at most 1). Initialization and auxiliary settings follow tuned MuonH.

## Update rule

For each hidden weight matrix $`W_t \in \mathbb{R}^{m \times n}`$ (mean-token gradient $`g_t`$, step $`t`$, update number $`t+1`$):

```math
\begin{aligned}
B_t &= 0.95\, B_{t-1} + 0.05\, g_t \\
N_t &= 0.05\, g_t + 0.95\, B_t \\
\hat{W}_t &= W_t / \lVert W_t \rVert
\end{aligned}
```

**Projected arm:**

```math
\begin{aligned}
U_t &= \operatorname{msign}(N_t) \\
D_t &= U_t - \langle U_t, \hat{W}_t \rangle\, \hat{W}_t
\end{aligned}
```

**Constrained arm:**

```math
D_t = \underset{\langle D, W_t \rangle = 0,\ \lVert D \rVert_{\mathrm{op}} \le 1}{\arg\max}\ \langle N_t, D \rangle
```

solved through its scalar dual $`\min_\beta \lVert N_t/\lVert N_t \rVert - \beta \hat{W}_t \rVert_{*}`$ (bracketed secant search, tolerance $`10^{-4}`$ on the normalized duality gap), with $`D_t`$ a convex mix of the two msign factors at the bracket ends.

**Common rotation and radius step:**

```math
\begin{aligned}
\gamma_t &= 0.0275\, (1 - t/3250), \qquad c = \sqrt{\min(m, n)} \\
\theta_t &= \gamma_t \lVert D_t \rVert / c \\
\hat{W}_{t+1} &= \cos\theta_t\, \hat{W}_t - \sin\theta_t\, \frac{D_t}{\lVert D_t \rVert} \\
r_{t+1} &= \lVert W_t \rVert \exp\big(-\gamma_t \langle g_t, W_t \rangle / \alpha\big) \\
W_{t+1} &= r_{t+1}\, \hat{W}_{t+1}
\end{aligned}
```

Source: `train.py:L196-L222` (momentum, both direction arms, call to the spherical step), `train.py:L375-L380` (LR schedule); `directions.py:L12-L21` (msign), `directions.py:L30-L122` (constrained solver), `directions.py:L125-L135` (rotation and radius).

Note: `directions.py` is imported by `train.py` but is **not in this folder**. The line numbers above refer to the copy whose SHA256 (`63bbc4ed…aab4c2`) matches `directions_sha256` in `runs/*/full/config.json`.

| Symbol | Meaning |
|---|---|
| $`W_t`$ | One hidden weight matrix (72 in total) |
| $`g_t`$ | Gradient of the average per-token loss (summed gradient divided by 524,288) |
| $`B_t`$, $`N_t`$ | Momentum buffer and Nesterov blend (momentum 0.95) |
| $`\hat{W}_t`$ | Direction of $`W_t`$: the matrix scaled to unit Frobenius norm |
| $`\operatorname{msign}`$ | "Matrix sign": sets every singular value to 1. Here a converged FP32 version, 32 Newton–Schulz iterations with coefficients (15/8, −5/4, 3/8), and **no** $`\sqrt{\max(1, m/n)}`$ shape factor |
| $`D_t`$ | Tangential direction: has no component along $`W_t`$ |
| $`\lVert \cdot \rVert`$, $`\lVert \cdot \rVert_{\mathrm{op}}`$, $`\lVert \cdot \rVert_{*}`$ | Frobenius norm, spectral norm (largest singular value), nuclear norm (sum of singular values) |
| $`\gamma_t`$ | Matrix LR: linear decay from 0.0275 to 0 over the whole run |
| $`c`$ | $`\sqrt{768}`$ for every matrix here; converts $`\lVert D \rVert`$ to a per-direction size |
| $`\theta_t`$ | Rotation angle of the matrix this step, in radians |
| $`r_{t+1}`$ | New radius. $`\langle g_t, W_t \rangle`$ is the loss derivative with respect to $`\log r`$; its step size is the scheduled $`\gamma_t`$ divided by $`\alpha = 1`$ |

There is no separate matrix weight decay; the radius rule replaces it.

## Settings

- 3,250 updates of 524,288 tokens; 10,485,760 validation tokens; 12 blocks, width 768; seed 0 for both arms, same data order.
- Peak matrix LR 0.0275, linear cooldown over the full run; $`\alpha = 1`$.
- Initialization from tuned MuonH: nonzero hidden weights and output head, `attn.proj` ×1.25, `mlp.fc` ×1.5, `mlp.proj` ×3.
- Auxiliary AdamW: LR 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, decay 0.001, cooldown fraction 0.85.
- Hardware: 8 × H100 per arm. Each run is a 10-update startup segment plus a continuation from its own step-10 checkpoint.

## Results

| Run | Validation loss (update 3,250), seed 0 | Files |
|---|---:|---|
| Projected tangential Muon | 3.29013515 | [result](runs/projected/full/result.json) · [loss curve](projected-loss.csv) |
| Constrained tangential Muon | 3.29702926 | [result](runs/constrained/full/result.json) · [loss curve](constrained-loss.csv) |

Both are worse than the historical (unmatched) tuned Muon and MuonH means, 3.278659 and 3.278635. Details: [results.md](results.md).

## Files

- [experiment.md](experiment.md): design and pilot checks. [results.md](results.md): results and geometry checks.
- [measurement-guide.md](measurement-guide.md): definition of every logged field.
- [train.py](train.py): trainer that was run (`--mode projected|constrained`).
- [projected-loss.csv](projected-loss.csv), [constrained-loss.csv](constrained-loss.csv): validation curves and timing.
- `projected-geometry.csv.gz`, `constrained-geometry.csv.gz`: per-matrix measurements every 25 updates.
- [training-and-geometry.png](training-and-geometry.png), [loss-difference.png](loss-difference.png): figures.
- [summary.json](summary.json), [verification.json](verification.json), `*-progress.json`, `*-completion.json`: machine-readable results and checks.
- `runs/<arm>/full/`: continuation logs, [config](runs/projected/full/config.json), result. `runs/<arm>/pilot2/`: the 10-update startup segment. `runs/<arm>/failed-startup/`: failed launches (not results).
