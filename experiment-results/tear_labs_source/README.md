# Tear Labs source code (vn-nanogpt-speedrun)

**Source: Tear Labs (tear-labs/vn-nanogpt-speedrun)** — copied from the private repo. This folder holds code only; the run results live in the three `tear_labs_*` folders next to it.

**What this code is:** three attempts at "whitening" (making activations less lopsided across directions) a 124M GPT-2 on FineWeb:

1. **Von Neumann entropy in the loss** (`vn_reg.py`): add −λ·S(ρ) to cross-entropy so that activation directions are used more evenly.
2. **Activation whitening inside Muon** (`track3_train.py`, modes `actwhiten` / `actwhiten_vn`): leave the loss alone and instead precondition the gradient with the activation covariance (and optionally a gradient covariance on the other side: "bilateral K-FAC-Muon").
3. **WhitenNorm** (`whitennorm.py`): put the whitening into the architecture, as a learnable blend of RMSNorm and a lagging-EMA whitening matrix.

The original repo README is kept as [`ORIGINAL_README.md`](ORIGINAL_README.md); the research note is [`whitening-note.pdf`](whitening-note.pdf) (Typst source [`whitening-note.typ`](whitening-note.typ), figure [`whitening-fig.svg`](whitening-fig.svg)).

## Files

| File | Purpose |
|---|---|
| [`track3_train.py`](track3_train.py) | Track 3 harness (PR #323 baseline, 4×H100, 3,250 updates of 524,288 tokens). Modes: `baseline`, `vn`, `actwhiten`, `actwhiten_vn`, `whitennorm`, `shampoo_muon` |
| [`vn_reg.py`](vn_reg.py) | Von Neumann / Rényi-2 entropy loss, λ(t) schedules, per-layer rank telemetry |
| [`train.py`](train.py) | Short-budget single-GPU trainer (1,000 steps × 262,144 tokens) used for the smoke / stage01 / stage2_all / stage3_full VN runs |
| [`model.py`](model.py) | Model for `train.py` (modded-nanoGPT style: U-net skips, x0 mixing, tanh softcap 30) — **not** the Track 3 model |
| [`muon.py`](muon.py) | Single-GPU Muon for `train.py` / `whitennorm.py` (5-step quintic Newton–Schulz) |
| [`whitennorm.py`](whitennorm.py) | WhitenNorm module + its own single-GPU trainer |
| [`data.py`](data.py) | FineWeb-10B shard loader for `train.py` / `whitennorm.py` |
| [`modal_runner.py`](modal_runner.py) | Modal 1×H100 launcher for smoke / stage01 / stage2_all / stage3_full |
| [`modal_track3.py`](modal_track3.py) | Modal 4×H100 launcher for all Track 3 arms |
| [`modal_whitennorm.py`](modal_whitennorm.py) | Modal 1×H100 launcher for the 5 WhitenNorm arms |
| [`tests/test_vn_reg.py`](tests/test_vn_reg.py) | Unit tests for the entropy regularizer |

## How runs map to code

| Run folder | Trainer | Launcher | Budget |
|---|---|---|---|
| [`../tear_labs_vn-entropy-loss/runs/`](../tear_labs_vn-entropy-loss/runs/) `smoke`, `stage01`, `stage2_all`, `stage3_full` | `train.py` + `model.py` + `muon.py` + `vn_reg.py` | `modal_runner.py` | 1×H100, 1,000 steps × 262,144 tok = 262M tokens (smoke: 40 steps) |
| [`../tear_labs_vn-entropy-loss/runs/`](../tear_labs_vn-entropy-loss/runs/) `track3-full`, `track3-smoke` | `track3_train.py` (`--mode vn` / `baseline` / `actwhiten_vn`) | `modal_track3.py` | 4×H100, 3,250 updates × 524,288 tok (smoke: 40) |
| [`../tear_labs_activation-whitening-muon/runs/`](../tear_labs_activation-whitening-muon/runs/) | `track3_train.py` (`--mode actwhiten` / `baseline` / `actwhiten_vn`) | `modal_track3.py` | 4×H100, 3,250 updates (two seeds at 3,175) |
| [`../tear_labs_whitennorm/runs/`](../tear_labs_whitennorm/runs/) | `whitennorm.py` | `modal_whitennorm.py` | 1×H100, 1,000 steps × 262,144 tok |

Each run JSON stores the exact arguments under `"config"` and the final numbers under `"summary"`.

Note: `track3_train.py` also contains a Track 3 `whitennorm` mode and a `shampoo_muon` mode (`--right-grad-power`, gradient Gᵀ G right factor). Neither has a run in this repo.
