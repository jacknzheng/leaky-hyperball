# vn-nanogpt-speedrun

Von Neumann (VN) entropy and activation whitening studied inside Muon on
[modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) **Track 3**
(124M GPT-2, FineWeb-10B, 4×H100), against the Konstantin Mishchenko PR #323 baseline.

Research note: [`whitening-note.pdf`](whitening-note.pdf) (source: `whitening-note.typ`,
figure: `whitening-fig.svg`).

"Whitening Activation Space in Transformers: Loss vs. Metric" — why Von Neumann entropy
**in the loss** loses to Muon, while the same covariance matrix **inside Muon** beats PR #323
by 75–100 steps.

## Findings in one paragraph

All 12 layers collapse together in the first 5–20 steps (effective rank 331 → 3.2 on Muon,
→ 1.0 on AdamW), expand to ≈139 by step 200, then naturally compress back to 11–44 during the
cooldown that produces Zipfian logits and attention sinks. Adding `-λ(t)·S(ρ)` to cross-entropy
(Attempt 1, `vn_reg.py`) rescues AdamW collapse (−0.355 val loss) but *loses late on Muon*
(+0.0029 at step 3,250, even with λ decayed to 0) because it moves the optimum off the naturally
compressed CE basin. Whitening the **metric** instead of the **loss** (Attempt 2, bilateral
K-FAC-Muon: `(-1/4, -1/4)` preconditioning inside Muon, zero objective bias) is the win.
A third attempt moves whitening into the architecture (`whitennorm.py`): RMSNorm + learnable-strength
lagging-EMA activation whitening with exact inference folding and zero-jump basis compensation.

## Layout

| File | Purpose |
| --- | --- |
| `track3_train.py` | Track 3 training harness: baseline, VN auxiliary loss, ActWhiten, bilateral K-FAC-Muon |
| `vn_reg.py` | Von Neumann entropy regularizer + per-layer spectral telemetry (dual covariance trick, D×D density matrix) |
| `whitennorm.py` | WhitenNorm module (RMSNorm + lagging-EMA whitening, `W ← W @ M_old @ M_new⁻¹` basis compensation) |
| `model.py` | GPT-2 124M model (Track 3 shape) |
| `data.py` | FineWeb-10B `kjj0/fineweb10B-gpt2` shard loader |
| `muon.py` | Muon optimizer + Newton–Schulz iteration |
| `train.py` | Local (non-Modal) training entry point (Stages 0–2) |
| `modal_runner.py` | Modal 1×/4×H100 runner for Stages 0–2 + smoke |
| `modal_track3.py` | Modal 4×H100 Track 3 runner (baseline / VN / ActWhiten sweeps) |
| `modal_whitennorm.py` | Modal 1×H100 runner for WhitenNorm |
| `tests/test_vn_reg.py` | Unit tests for the VN regularizer (entropy, gradient, telemetry) |
| `runs/` | Committed per-run JSON results (smoke, stage01, stage2_all, stage3_full, track3, whitennorm) |

## Reproducing

```bash
pip install torch numpy modal pytest
pytest tests/                      # VN regularizer unit tests
python train.py --stage smoke      # local smoke
modal run modal_track3.py          # 4×H100 Track 3 sweep (billable)
```

FineWeb-10B shards are downloaded at runtime by the Modal images; nothing large is stored here.

## Status

Research code, unpublished. Numbers and conclusions in the note are from the committed
`runs/*.json` logs; the `whitennorm` line of work is the newest and least replicated.
