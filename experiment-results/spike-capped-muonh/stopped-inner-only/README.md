# Stopped inner-only run

The seed-zero run applied the capped inverse square root only inside the matrix sign. It was stopped when the requested update was clarified. The training log records 990 completed updates. Validation was evaluated through update 875 and covariance diagnostics were saved through update 976. The queued half-strength outer variant never started.

At the last common evaluation (875 updates), the inner-only validation loss was 3.710331 and tuned Muon on seed zero was 3.686755. The loss difference was +0.023576. The two optimizers use their own initialization and auxiliary AdamW recipes.

[Training log](inner.log) · [Validation measurements](inner/validation.jsonl) · [Executed trainer](train.py)
