# Adaptive Hyperball: radius and angular learning rate

Implemented and tested on November 26–27, 2026. Three adaptive FineWeb runs were authorized on Strange Loop, each using eight H100 GPUs. No baseline was rerun. See `GPU_RESULTS.md` for the final run results, verification, and reproducible commands.

This is an isolated experiment copied from the user's existing modded-nanogpt MuonH implementation. The source repository and its unrelated work were not edited. `model.py` contains the original architecture unchanged; `optimizer.py` contains the three adaptive variants; `train.py` supports a small CPU check and the original full-size training setup. `provenance.json` identifies the source file and its SHA-256 hash.

**What this run changes:** a Hyperball-style optimizer (each hidden matrix's direction is rotated by the Muon step, its length is set separately) where the per-matrix radius, the per-matrix learning rate, or both are learned online by gradient descent on their logarithms instead of being fixed or scheduled. Three arms: `radius`, `lr`, `both`. All start from the same paper-style initialization; no matched baseline was run.

## Update rule

For each hidden weight matrix $`W_t`$ (summed-over-tokens gradient $`G_t`$, mean-token gradient $`g_t = G_t / 524288`$, step $`t`$):

```math
\begin{aligned}
B_t &= \mu B_{t-1} + (1-\mu)\, G_t \\
Q_t &= \sqrt{\max(1, m/n)}\; \operatorname{msign}\big((1-\mu)\, G_t + \mu B_t\big) \\
d_t &= Q_t / \lVert Q_t \rVert, \qquad u_t = W_t / \lVert W_t \rVert
\end{aligned}
```

**Radius controller** (arms `radius`, `both`; in arm `lr` the radius stays at its initial value $`R_0 = \lVert W_0 \rVert`$):

```math
\begin{aligned}
h^{R}_t &= \langle g_t, W_t \rangle \\
\log R_t &= \operatorname{clip}_{[\log 0.1 R_0,\ \log 10 R_0]}\Big( \log R_{t-1} + \operatorname{clip}_{[-0.02,\ 0.02]}\big(-\alpha_R\, h^{R}_t\big) \Big)
\end{aligned}
```

**Learning-rate controller** (arms `lr`, `both`; lag-one hypergradient, $`J_{-1} = 0`$ so step 1 does not adapt):

```math
\begin{aligned}
h^{\eta}_t &= \langle g_t, J_{t-1} \rangle \\
\log \eta_t &= \operatorname{clip}_{[\log 10^{-5},\ \log 0.1]}\Big( \log \eta_{t-1} + \operatorname{clip}_{[-0.02,\ 0.02]}\big(-\alpha_\eta\, h^{\eta}_t\big) \Big)
\end{aligned}
```

In arm `radius` the LR is instead scheduled: $`\eta_t = 0.018\,(1 - t/3325)`$.

**Weight step** (all arms):

```math
\begin{aligned}
v_t &= u_t - \eta_t\, d_t, \qquad q_t = v_t / \lVert v_t \rVert \\
W_{t+1} &= R_t\, q_t \\
J_t &= -\frac{R_t\, \eta_t}{\lVert v_t \rVert} \big( d_t - q_t \langle q_t, d_t \rangle \big)
\end{aligned}
```

Source: `optimizer.py:L12-L43` (Muon direction, normalized step and $`J`$), `optimizer.py:L108-L143` (controllers and step), `train.py:L290-L295` (radius-arm LR schedule and auxiliary schedule). `optimizer.py` and `train.py` match the SHA256 hashes recorded in each GPU run's `config.json`.

| Symbol | Meaning |
|---|---|
| $`W_t`$ | One hidden weight matrix (72 in total) |
| $`G_t`$, $`g_t`$ | Gradient summed over the batch's tokens, and the same divided by the token count |
| $`B_t`$, $`\mu`$ | Momentum buffer and momentum coefficient 0.95 |
| $`\operatorname{msign}`$ | "Matrix sign": sets every singular value to 1 (12 bf16 Newton–Schulz iterations) |
| $`d_t`$ | Unit-length Muon direction |
| $`u_t`$ | Unit-length current weight (direction only) |
| $`R_t`$ | Radius (Frobenius norm) the new weight is given; $`R_0`$ is the realized initial norm |
| $`\eta_t`$ | Matrix learning rate, which here is roughly the rotation angle per step. Starts at 0.018 |
| $`J_t`$ | Exact derivative of $`W_{t+1}`$ with respect to $`\log \eta_t`$, stored for the next step |
| $`h^{R}_t`$ | Derivative of the average loss with respect to $`\log R`$ |
| $`h^{\eta}_t`$ | Next-batch derivative of the loss with respect to the previous step's $`\log \eta`$ |
| $`\alpha_R`$, $`\alpha_\eta`$ | Controller rates: 0.1 (radius), 1.0 (LR) |
| $`\operatorname{clip}`$ | Each controller may change its log value by at most 0.02 per step, and stays within the listed bounds |

Note: the table below calls the radius arm's LR the "existing linear schedule"; in the code it is linear from step 0 with no flat phase, $`0.018\,(1 - t/3325)`$ (`train.py:L294-L295`).

## Results

Validation loss after update 3,325, seed 0, identical initial weights and data.

| Run | Validation loss (update 3,325) | Files |
|---|---:|---|
| Learned radius + scheduled LR (`radius`) | 3.27997 | [run](gpu-results/radius/adaptive-radius-deterministic/full/) |
| Fixed radius + learned LR (`lr`) | 3.37859 | [run](gpu-results/lr/adaptive-lr-deterministic/full/) |
| Learned radius + learned LR (`both`) | 3.37608 | [run](gpu-results/both/adaptive-both-deterministic/full/) |

Historical (unmatched) MuonH baseline: 3.27975 at update 3,325 ([historical_baseline.json](historical_baseline.json)). Details: [GPU_RESULTS.md](GPU_RESULTS.md).

## Radius choice

The [Hyperball paper, section 2](https://arxiv.org/html/2606.16899v1#S2), initializes constrained matrix entries with standard deviation 1/√input-width and fixes each matrix's radius to its realized initial Frobenius norm. The Frobenius norm is the square root of the sum of squared entries. Its typical value under this initialization is approximately √output-width; the implementation caches the realized value, rather than forcing that approximation exactly.

The adaptive-LR-only arm follows this prescription. All three new arms start from the same paper-initialized weights, so the new comparisons do not mix different starting radii. Adaptive-radius arms can subsequently change these norms.

The existing baseline used different, layer-specific initialization scales. Its archived validation curve is retained in `historical_baseline.json` (final loss 3.27975 at step 3325). That is a historical reference, not a matched fourth arm. No causal improvement over this baseline can be inferred from the new comparisons without resolving that initialization difference. There is deliberately no baseline option in the runner.

## Question and comparisons

Can learning weight magnitude and learning rotation size independently produce useful training behavior? Radius adaptation tests whether changing weight magnitude helps; LR adaptation tests whether feedback from the next batch can replace the matrix LR schedule. An alternative is that short-term feedback makes the LR decay prematurely or simply follows batch noise.

| Arm | Weight radius | Matrix LR |
|---|---|---|
| `radius` | Learned per matrix | Existing linear schedule, starting at 0.018 |
| `lr` | Fixed at the paper-initialized norm | Learned per matrix, starting at 0.018 |
| `both` | Learned per matrix | Learned per matrix, starting at 0.018 |

`radius` versus `both` isolates replacing the scheduled matrix LR with adaptation. `lr` versus `both` isolates radius adaptation while using adaptive LR. Interaction with a matched fixed/fixed arm remains unresolved because the user requested reuse of historical baseline results.

All new arms hold the model, initial weights, seed, batch order, token budget, Muon direction, momentum (0.95), and auxiliary Adam settings fixed. The original BF16 Newton–Schulz direction uses 12 iterations. Adam for embeddings, the output head, biases and normalization gains keeps its existing schedule: constant for 60% of the horizon, then linear decay over the final 40%. This experiment therefore tests removing scheduling for the hidden matrices, not for the entire model.

## Exact one-step derivatives

Flattening a matrix into a vector only changes the notation. Let:

- `W` be the current matrix and `u = W / ‖W‖` its unit direction.
- `d` be the unit-length Muon proposal, before the subtraction sign.
- `η` be the matrix LR, and `R_new` the output radius.
- `v = u − ηd`, `q = v / ‖v‖`, and `W_next = R_new q`.

The stored derivative is:

```text
J = ∂W_next / ∂log η
  = −R_new × η / ‖v‖ × [d − q〈q,d〉]
```

The bracket is the exact tangent projection arising from differentiating normalization. The actual Muon proposal is not projected before the update. The derivative holds the incoming weights, Muon direction, and radius-controller decision fixed. It does not differentiate through momentum or the full training trajectory.

On the next batch, before Muon overwrites the raw gradient:

```text
h_LR     = 〈gradient_of_mean_loss, previous_J〉
log η    ← log η − α_LR × h_LR
h_radius = 〈gradient_of_mean_loss, W〉
log R    ← log R − α_radius × h_radius
```

The first LR hypergradient is unavailable and logged as null; no LR adaptation happens on the first step. The radius derivative is a direct gradient of current loss with respect to current log radius. The LR derivative is a lag-one hypergradient of the next batch's loss with respect to the previous log LR.

Directions are computed from the original globally summed gradients, preserving the existing Muon arithmetic. Only controller signals are divided by the number of global batch tokens, to express them in units of mean token loss. The trial direction is computed from the current unit weights; the new radius is applied afterward. Consequently a larger output radius does not itself increase the current rotation angle for a fixed proposal.

Actual angles are measured as `2 atan2(‖q−u‖, ‖q+u‖)` in radians. Chord distance is logged separately. Nominal η is not assumed equal to the measured angle.

## Exploratory settings and stopping rules

These are transparent starting values, not tuned recommendations for FineWeb:

| Setting | Value |
|---|---:|
| Initial matrix LR | 0.018 |
| α_radius | 0.1 |
| α_LR | 1.0 |
| Maximum controller change per step | 0.02 in log units, approximately 2% |
| Adaptive LR limits | 0.00001 to 0.1 |
| Adaptive radius limits | 0.1 to 10 times its initial radius |

These limits turn the updates into clipped, bounded gradient descent on the log parameters. Both unclipped hypergradients and actual applied log changes are logged. The scheduled radius-only arm is not subject to the adaptive LR floor.

Only one controller-rate setting was tested. The CPU tests verified nonzero controller activity and no clipping; this is not a controller-rate sweep or full-model calibration. Full training was gated on a bounded pilot using the unchanged 3325-step schedule horizon. If derivatives are nonfinite, the run fails explicitly. Loss jumps, angle changes and controller saturation are recorded, but no theoretical stability boundary is estimated. A successful pilot establishes executability, not an optimization benefit.

Before a full run, the primary practical comparison is final validation loss at equal training tokens, accompanied by complete loss trajectories and controller activity. No minimum meaningful loss improvement or multi-seed confidence interval has yet been established; a single seed remains exploratory.

| Observation | Interpretation |
|---|---|
| Adaptive LR changes and matches or improves scheduled LR loss | Supports further testing in that setting; does not prove long-term optimality |
| LR collapses early and loss worsens | Consistent with short-horizon feedback being harmful; inspect the trajectory before changing the rule |
| Radius changes while loss improves | Supports utility of the extra degree of freedom under the tested settings; does not prove an expressivity limitation |
| Controllers remain inactive or continually hit limits | Inadequate test of the intended adaptation; recalibrate before interpreting quality |
| Differences vary across seeds or remain small | Inconclusive; do not infer equality or superiority |
| Numerical checks fail | Implementation or configuration failure; not evidence against the scientific hypothesis |

## Local checks

Local environment: macOS ARM64, Python 3.12.10, PyTorch 2.13.0, CPU. The repository's requirements list PyTorch 2.10; this package was not verified on that version. The existing local Python environment was reused without installing anything.

- 14 unit tests passed: analytic derivative versus automatic differentiation and finite differences; next-loss lag-one derivative; radial derivative; non-tangent and zero proposals; LR update sign; gradient read-before-mutation; radius constraints; scheduled versus learned settings; exact optimizer-state continuation; invalid gradient rejection; and FineWeb shard/rank slicing.
- A two-process CPU optimizer check tested all three arms for four steps each. Every resulting weight matched serial arithmetic bit-for-bit. Sharded state restoration and synchronized NaN rejection passed.
- Three 24-step synthetic-token CPU model tests ran: one block, width 128, vocabulary 64, sequence length 16, global batch 64 tokens, seed 0. All shared identical initial-weight and data hashes.
- The 24-step `both` test was repeated with two CPU processes to verify training communication. Its final parameters and validation losses were exactly identical to the one-process result.

| CPU smoke arm | Final synthetic validation loss | Final radius / initial radius, across matrices | Final LR, across matrices |
|---|---:|---:|---:|
| Radius | 4.283032 | 1.000062–1.039132 | 0.000750 |
| LR | 4.304958 | approximately 1.000000 | 0.017563–0.018009 |
| Both | 4.297263 | 0.999799–1.038772 | 0.017552–0.018007 |

All losses and updates were finite. Neither active controller clipped in these tests. Maximum relative radius projection error was 0.000215%. The uniform random tokens have no useful predictive structure; these losses check execution and must not be used to rank the optimizers. The GPU experiments below test the learned-schedule hypothesis on real training data.

The initial distributed attempt failed at local socket setup, before the optimizer test ran. Those logs are retained. The successful tests used an explicit IPv4 loopback connection with local networking permitted. No remote machines were contacted for training.

## Reproduce the completed checks

From this experiment directory, with a Python environment containing PyTorch and NumPy:

```sh
python -m unittest discover -p 'test_*.py' -v

for arm in radius lr both; do
  python train.py --arm "$arm" --smoke --steps 24 --seed 0 \
    --out "results/reproduce_$arm"
done

# On macOS; remove GLOO_SOCKET_IFNAME=lo0 on Linux or use its loopback interface.
GLOO_SOCKET_IFNAME=lo0 python -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29641 \
  check_distributed.py

GLOO_SOCKET_IFNAME=lo0 python -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29642 \
  train.py --arm both --smoke --steps 24 --seed 0 \
  --out results/reproduce_both_2rank
```

The exact local interpreter used was `LOCAL_HOME/ML/ml-interviews/.venv/bin/python`. Output directories must be new; the runner refuses to overwrite existing evidence.

## GPU execution

The three arms use the full configuration: 12 blocks, width 768, vocabulary 50304, sequence length 1024, 524288 tokens per training step, and 10485760 validation tokens. Each uses eight H100 GPUs with PyTorch 2.11.0+cu128. A 32-step pilot and a step-16-to-32 checkpoint replay precede continuation to step 3325. No baseline is included.

The first LR and combined pilots were numerically healthy but failed strict checkpoint replay. Requiring deterministic CUDA kernels, fixing the collective algorithm/protocol, and disabling TF32 produced bit-for-bit equal replay in all three new pilots. All reported full runs use this common deterministic configuration. The failed initial pilots remain in the archived diagnostics; they are not combined with the final trajectories.

`gpu_stage.py` captures exact command arrays in each run's `*.command.json`. `GPU_RESULTS.md` contains commands to reproduce the stages. The owner-sharded optimizer uses sequential parameter broadcasts and detailed per-step logging. Timing is not comparable to the tuned speedrun baseline.

## Files and measurements

- `config.json` in each run: settings, version, initial radii, initial-weight hash, code hashes and data identity. Synthetic data have a full hash. The GPU driver additionally records SHA-256 for all 20 dataset shards in `data_manifest.json`; all three arms matched.
- `matrices.rank*.jsonl`: one row per owned matrix per step. Includes radius, radius ratio, η, actual angle, chord, current weight/proposal alignment, current weight/gradient alignment, descent-direction/previous-derivative alignment (`−cos(g, previous_J)`; positive favors increasing LR), raw hypergradients, actual log changes, mean gradient norm, projection error, denominator, clipping flags, bound flags and finite status. Interpret clipping flags only when the corresponding `*_active` flag is true.
- `loss.jsonl`: training and validation loss, consecutive training-loss difference, auxiliary LRs and elapsed wall time. Wall time includes validation and logging.
- `model.pt` and `optimizer.rank*.pt`: final model/auxiliary optimizer and owner-local matrix optimizer states. Keep all rank files with the same world size/order. The runner now supports `--resume` from a complete periodic checkpoint, restores the model and both optimizers, validates configuration/data identity, and advances to the correct data batch. A local 6-to-12-step replay exactly matched uninterrupted training. All three deterministic GPU pilots also passed exact checkpoint replay.
- `results/verification.json`: machine-readable summary of completed checks.
- `historical_baseline.json`: extracted pre-existing validation curve with source hash, explicitly marked as historical.

The checks validate the local derivative, distributed execution and checkpoint replay under the recorded environment. They do not establish equivalence to the historical baseline, removal of all LR schedules, or a general stability guarantee for online hypergradient descent.

## Pilot protocol and acceptance gates

The user authorized three Strange Loop pilot runs and, conditional on satisfactory checks, full training. No baseline rerun is included. `gpu_stage.py` runs each stage, writes durable status, stages cached shards onto local disk, verifies GPU derivatives, and records the actual command. `check_pilot.py` applies the predeclared checks.

Each pilot targets 32 steps with the full 3325-step schedule horizon, seed 0, paper initialization, and the original 524288-token global batch. A separate continuation from its step-16 checkpoint to step 32 verifies GPU restoration. After all pilots passed, each full run resumed its original step-32 checkpoint and continued through step 3325. The restored controller and momentum states are retained.

Pilot acceptance requires complete logs, finite values, relative radius projection error below 0.0001, angles below 0.11 radians, normalization denominators above 0.89, final validation loss no more than 0.5 above initial loss, and last-eight-step mean training loss no more than 0.1 above the first-eight-step mean. Enabled controllers must move, must not hit their hard bounds, and must clip on less than 10% of matrix-steps. CUDA derivative checks and checkpoint continuation must pass. Checkpoint replay requires relative weight error below 0.000001 and validation-loss difference below 0.00001. These are execution/stability checks, not evidence of superior optimization.

Run metrics are recorded offline for Strange Loop figures. Periodic checkpoints keep the latest two complete generations in task-specific scratch directories. Remote job status, environment, exact commands, dataset SHA-256 hashes and pilot acceptance reports are kept under each lease's durable artifact directory.
