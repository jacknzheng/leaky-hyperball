# Muon results at peak learning rates 0.35 and 0.4

All six runs completed 3,250 updates on eight H100 GPUs. One fixed seed (1), no seed repetitions. Each run processed 1,703,936,000 training tokens. Reference LR equals the peak of its run; reference decay is 0.05. The architecture, data order, auxiliary AdamW, validation set, and 30%-flat/70%-cooldown schedule match the previous study.

| Peak LR | Fixed decay | LR-proportional | Radially corrected |
|---:|---:|---:|---:|
| 0.35 | 3.457970 | 3.405584 | 3.443382 |
| 0.4 | 3.477322 | 3.421340 | 3.462010 |

Lower validation loss is better. One seed provides a direct matched comparison but no estimate of seed-to-seed uncertainty. These LRs are literal 0.35 and 0.4, not 0.035 and 0.04.

![Validation curves](LOCAL_HOME/Documents/Codex/2026-11-26/referenced-chatgpt-conversation-this-is-an-3/outputs/muon-high-lr-sweep/validation-curves.png)

![Actual relative updates](LOCAL_HOME/Documents/Codex/2026-11-26/referenced-chatgpt-conversation-this-is-an-3/outputs/muon-high-lr-sweep/relative-weight-updates.png)

Relative update means norm(W_next−W)/norm(W), including learning rate and decay. Norms combine all 72 Muon matrices. Values are reconstructed using recorded pre/post norms and actual turning angles, cross-checked against the update formula. This is not raw gradient norm or Q/W.

| LR | Method | Cooldown weight-norm change | Negative-decay matrix updates | Minimum λ | Maximum λ |
|---:|:---|---:|---:|---:|---:|
| 0.35 | Fixed decay | -56.83% | 0.0000% | 0.050000 | 0.050000 |
| 0.35 | Radially corrected decay | -37.02% | 0.0286% | -0.003592 | 0.051289 |
| 0.35 | LR-proportional decay | 15.36% | 0.0000% | 0.000022 | 0.050000 |
| 0.4 | Fixed decay | -57.47% | 0.0000% | 0.050000 | 0.050000 |
| 0.4 | Radially corrected decay | -37.34% | 0.0248% | -0.003696 | 0.050988 |
| 0.4 | LR-proportional decay | 17.41% | 0.0000% | 0.000022 | 0.050000 |

Full Q is preserved without projection; negative decay is not clipped. Exact-root reference matching is a logged diagnostic, not a fourth training arm.

Recorded trainer compute: 8.911 H100 GPU-hours. Reservation-window equivalent: 14.514 GPU-hours, including provisioning/setup/waits; this is not provider-billed usage. All task-owned leases were released.

Trainer SHA256: 4114f6bff01334cc8c7f5233ea477be08fe401547bc4681a57938ef1eddee169. The existing 73 CPU checks and exact GPU restart smoke are reused because the trainer is unchanged. Post-run checks verify actual configuration, completed steps, per-matrix decay algebra, b and norm ratios, and identical logged flat-LR prefixes within each matched LR group.

Files: results.csv, paired-results.csv, curves.csv, relative-updates.csv, raw run logs under runs/, and the unchanged trainer and launch script.
