# Covariance-preconditioned Muon experiments

These experiments continue modded-nanogpt from update 975 through update 3250, using seed 0 and 72 hidden weight matrices. The restored checkpoint has validation loss 3.6683349609375. Lower validation loss is better.

| Experiment | Covariance refresh | Covariance sample | Last update | Validation loss |
|---|---:|---:|---:|---:|
| Weighted covariance + MuonH | 25 | Full batch | 3250 | 3.283484 |
| Weighted covariance + MuonH | 15 | Full batch | 3250 | 3.284395 |
| Weighted covariance + MuonH | 25 | Random 1/8 | 3250 | 3.283764 |
| Weighted covariance + MuonH | 5 | Random 1/8 | 3250 | 3.286831 |
| Earlier weighted covariance | 25 | Full batch | 3250 | 3.306494 |
| Earlier weighted covariance | 15 | Full batch | 3250 | 3.320777 |
| Earlier weighted covariance | 5 | Full batch | 3250 | 3.36742 |
| Earlier weighted covariance | 1 | Full batch | 3250 | 3.46003 |
| Plain input covariance | 1 | Full batch | 3250 | 3.361751 |
| Weighted covariance, weight-only radius constraint | 1 | Full batch | 1000, stopped | 3.909641 |
| Plain covariance + MuonH | 1 | Full batch | 3150, partial record | 3.334926 |
| Ordinary Muon, historical reference | — | — | 3250 | 3.277480 |

The machine-readable [run index](run-index.csv) retains full precision and completion status for the ten newly archived runs. Historical reference measurements are included in the covariance-cadence folder.

The four weighted MuonH experiments use peak learning rate 0.018. Full-batch refreshes every 25 and 15 updates finished within 0.000912 loss of each other. Sampling one eighth at interval 25 changed final loss by +0.000280 relative to the full-batch interval-25 result. With the same sampled estimator, refreshing every five updates improved early loss and finished +0.003067 above interval 25. These are one-seed comparisons.

![Validation overview](validation-overview.png)

![Sampled refresh comparison](weighted-muonh-sample8-refresh5/refresh-comparison.png)

## Update and covariance rules

For each input activation vector x and weight matrix W, the weighted estimate averages xxᵀ / max(‖Wx‖², floor). The floor is max(10⁻¹², 10⁻⁶ times mean output energy), computed across all eight ranks. Sampled runs estimate that mean on the selected sequences. Plain covariance averages xxᵀ.

The running covariance keeps 95% of its old value at each refresh. Its inverse square root P uses damping equal to 1% of the mean covariance eigenvalue, with an absolute floor of 10⁻¹². Small negative eigenvalues from rounding are clipped to zero before damping. Both the covariance and P refresh on the same schedule.

The weighted MuonH direction is D = polar(M P) P, where M is the Nesterov momentum direction. Each matrix takes a proposal of length lr × r, where r is its norm at the step-975 checkpoint, and the tentative weight is rescaled to r.

~~~text
D     = polar(M P) P
W_try = W − lr × r × D / ‖D‖
W_new = r × W_try / ‖W_try‖
~~~

The earlier covariance experiments normalize polar(M P) before the final multiplication by P and use peak learning rate 0.0275. Their complete proposals can therefore have a different size. The weight-only fixed-radius ablation sets each target radius after update 976. The plain-covariance MuonH experiment also adopts radii after its initial plain-covariance update and uses learning rate 0.0275.

For sampled runs, each rank draws eight distinct sequences from its 64-sequence minibatch. All 1024 tokens from each chosen sequence contribute, giving 65,536 token activations globally. Every layer shares the rank's selected sequences. Gradients use the complete 524,288-token batch. The sample uses a dedicated random generator with seed 91237 + 8 × pre-update step + rank. Shared refresh steps in the sampled 5- and 25-update runs select identical sequences.

The 95% retention is per refresh. Reducing the interval also shortens smoothing memory in training-update units. Its half-life is approximately 338 updates at interval 25, 203 at interval 15, and 68 at interval 5.

## Results and measurements

- [Full-batch MuonH, interval 25](weighted-muonh/), [interval 15](weighted-muonh-15/)
- [Sampled MuonH, interval 25](weighted-muonh-eighth/), [interval 5](weighted-muonh-sample8-refresh5/)
- [Earlier covariance refresh sweep](covariance-cadence/RESULTS.md)
- [Plain covariance and weight-only radius ablation](covariance-ablation/RESULTS.md)
- [Plain covariance MuonH partial observations](full-muonh-plain/)
- [Sampled 5-versus-25 geometry overlays](comparisons/sampled-5-vs-25/)
- [Covariance and activation figures](comparisons/graph-replica/)

Each completed recent MuonH folder contains its exact trainer snapshot, configuration, result, verification record, compressed validation/training logs, replay fingerprints, compact spectrum summaries, held-out feature probes, and per-matrix geometry. Sampled runs include the chosen sequence indices.

The matrix-norms.csv.gz files export the original float32 measurements to text with step and matrix identifiers. Norms combine all entries in a matrix. Actual displacement includes the final weight rescaling. Proposed displacement measures movement before that rescaling. Spectrum summaries retain eigenvalue extrema, quantiles, damping, conditioning, and floor statistics. Plots for sampled runs measure training activations on the selected sequences.

The plain-covariance MuonH archive contains observed validation through update 3150 and matrix geometry through update 2350. A final result and a completed final checkpoint are unavailable in this local record. Its loss is listed at the last observed update.

Model checkpoints and dataset binaries are external inputs. Their hashes and the dataset manifest identify the audited replay input. Raw spectrum tensors are summarized in the compressed per-rank spectrum records. Machine-specific artifact paths in metadata have been replaced with LOCAL_ARTIFACT labels. Trainer files are byte-identical to the executed snapshots.

## Reproduction

The production runtime used eight H100 GPUs on one node, PyTorch 2.11.0+cu128, CUDA 12.8, and Python 3.12. Each trainer accepts an audited step-975 checkpoint containing common.pt, rank0.pt through rank7.pt, and READY. Exact replay requires the checkpoint bytes identified in checkpoint-audit.json.

Run the dataset helper from this directory to download the pinned FineWeb GPT-2 shards to data/. It validates shard headers and sizes against parent-config.json. The input checkpoint is the seed-0, peak-LR-0.0275 prefix from the existing radial-muon experiment. The exact historical prefix source is preserved under covariance-cadence/references/prefix-source.py.

~~~bash
python stage_data.py
export DATA="$PWD/data"
export PARENT_CHECKPOINT="/path/to/audited/step-975"
export RUN_OUTPUT="/path/to/new/run"
export RUN_CHECKPOINTS="/path/to/new/checkpoints"
arm=weighted-muonh-sample8-refresh5
torchrun --standalone --nproc-per-node=8 "$arm/train.py" \
  --resume "$PARENT_CHECKPOINT" --audit "$arm/checkpoint-audit.json" \
  --data "$DATA" --output "$RUN_OUTPUT" --checkpoints "$RUN_CHECKPOINTS" \
  --baseline "$arm/historical-baseline.log" --refresh-every 5 \
  --stop 3250 --max-seconds 3600
~~~

Select weighted-muonh with refresh 25, weighted-muonh-15 with refresh 15, or weighted-muonh-eighth with refresh 25 for the other completed MuonH variants. Their parsers enforce the original run's interval. Output and checkpoint directories must be fresh. The optional --reference-replay argument accepts a published results directory containing replay-rank*.json.

Recent MuonH and covariance-ablation trainers stop when validation loss is at least 0.20 above the run's previous best, or more than 0.40 above historical ordinary Muon at a matched evaluation. They also enforce a time limit and finite geometry. The cadence sweep uses its original two-stage 975→1250→3250 launch convention and recorded configuration.

The publication manifest provides file hashes. Its matrix observation counts are checked against the source tensors. A compact plot of all validation traces can be regenerated with python plot_validation.py.
